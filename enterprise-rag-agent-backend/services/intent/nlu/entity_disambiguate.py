# -*- coding: utf-8 -*-
"""
实体消歧模块（Entity Disambiguation）

【解决的问题】
当 NER 提取到姓名后，Redis Hash 只返回一个 employee_id。
如果公司存在同名员工（如"王伟（研发）"和"王伟（测试）"），
必须进行消歧，避免静默返回错误的员工。

【策略】
1. 先查 Redis（O(1) Bloom + Hash）
2. 命中后检查该姓名在 HR 数据库中是否唯一
3. 不唯一时返回候选集（带部门/职位等上下文），由下游消歧
4. 消歧方式：
   - 上下文关键词匹配（query 中含部门名/职位名 → 直接锁定）
   - 无法锁定 → 返回 ambiguous 标记，由 Planner 决定追问用户

【与现有系统的关系】
- entity_store.check_and_get_employee_id() → 保留，只做"是否是员工"验证
- entity_disambiguate.find_candidates(name) → 新增，返回候选集
- entity_disambiguate.is_ambiguous(name) → 新增，判断是否需要消歧
- NER Mesh 的 _try_confirm_employee → 改为调用本模块
"""
from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Redis 键名
from services.intent.nlu.entity_store import (
    EMPLOYEE_HASH_KEY,
    ENTITY_KEY_PREFIX,
    get_redis_client,
    validate_employee,
)

# 员工详情 Hash 前缀（可选，用于缓存部门等消歧信息）
EMPLOYEE_DETAIL_PREFIX = f"{ENTITY_KEY_PREFIX}:employee:detail"


def _get_hr_db_path() -> str:
    """获取 HR 数据库路径。"""
    try:
        from config import DB_PATH
        return str(DB_PATH)
    except ImportError:
        return "hr_database.db"


def find_candidates_by_name(name: str) -> List[Dict[str, Any]]:
    """
    根据姓名查找候选员工（用于消歧）。

    【优先级】
    1. 先在 Redis 中查找（如果有 employee_detail 缓存）
    2. 回退到 SQLite HR 数据库全量查询

    Args:
        name: 员工姓名（精确匹配）

    Returns:
        候选列表，每项包含：
        - employee_id: str
        - name: str
        - department: Optional[str]
        - title: Optional[str]
        - email: Optional[str]
        - is_active: bool

        [] → 不是员工
        [single] → 唯一，无需消歧
        [multiple] → 需要消歧
    """
    if not name or not name.strip():
        return []

    name = name.strip()
    candidates: List[Dict[str, Any]] = []

    # 策略1：先从 Redis 查基础 ID，再查详情缓存
    try:
        emp_id = validate_employee(name)
        if emp_id:
            detail = _get_employee_detail_from_redis(emp_id)
            if detail:
                candidates.append(detail)
            else:
                candidates.append({
                    "employee_id": emp_id,
                    "name": name,
                    "department": None,
                    "title": None,
                    "email": None,
                    "is_active": True,
                })
    except Exception as e:
        logger.warning(f"[Disambiguate] Redis 查询失败: {e}")

    # 策略2：如果 Redis 只返回一个但可能有同名，查 SQLite 确认
    if len(candidates) <= 1:
        db_candidates = _query_hr_db_by_name(name)
        if db_candidates:
            # 合并 Redis 和 DB 的结果
            existing_ids = {c["employee_id"] for c in candidates}
            for c in db_candidates:
                if c["employee_id"] not in existing_ids:
                    candidates.append(c)

    # 按 employee_id 去重
    seen: Dict[str, Dict[str, Any]] = {}
    for c in candidates:
        eid = c["employee_id"]
        if eid not in seen:
            seen[eid] = c
        else:
            # 合并信息（DB 可能比 Redis 缓存更完整）
            existing = seen[eid]
            for key in ("department", "title", "email", "is_active"):
                if not existing.get(key) and c.get(key):
                    existing[key] = c[key]

    return list(seen.values())


def is_ambiguous(name: str) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    判断姓名是否需要消歧。

    Args:
        name: 员工姓名

    Returns:
        (is_ambiguous, candidates)
        - (False, [single]) → 唯一，无需消歧
        - (True, [multiple]) → 同名，需要消歧
        - (False, []) → 不是员工
    """
    candidates = find_candidates_by_name(name)
    return len(candidates) > 1, candidates


def disambiguate_by_context(
    name: str,
    query: str,
    candidates: List[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    """
    基于上下文（query）做轻量消歧。

    【策略】
    1. 检查 query 中是否包含候选人的部门名/职位名
    2. 如果只有一个候选匹配上下文 → 返回该 candidate 的 employee_id
    3. 如果都不匹配或都匹配 → 返回 None（无法自动消歧）

    Args:
        name: 提取到的姓名
        query: 用户原始查询（用于上下文匹配）
        candidates: 候选列表（来自 find_candidates_by_name）

    Returns:
        (employee_id, disambiguated_by)
        - ("E123", "department_match") → 消歧成功
        - (None, None) → 无法自动消歧
    """
    if not candidates or len(candidates) == 1:
        return candidates[0]["employee_id"] if candidates else None, None

    query_lower = query.lower()
    best_match = None
    best_score = 0

    for c in candidates:
        score = 0
        dept = (c.get("department") or "").lower()
        title = (c.get("title") or "").lower()
        email = (c.get("email") or "").lower()

        if dept and dept in query_lower:
            score += 2
        if title and title in query_lower:
            score += 2
        if email and email.split("@")[0] in query_lower:
            score += 1

        if score > best_score:
            best_score = score
            best_match = c

    if best_match and best_score >= 2:
        return best_match["employee_id"], "context_match"

    return None, None


# ==================== 内部辅助函数 ====================

def _get_employee_detail_from_redis(emp_id: str) -> Optional[Dict[str, Any]]:
    """从 Redis 缓存读取员工详情（用于消歧）。"""
    try:
        client = get_redis_client()
        key = f"{EMPLOYEE_DETAIL_PREFIX}:{emp_id}"
        raw = client.hgetall(key)
        if not raw:
            return None
        return {
            "employee_id": emp_id,
            "name": raw.get("name", ""),
            "department": raw.get("department"),
            "title": raw.get("title"),
            "email": raw.get("email"),
            "is_active": raw.get("is_active", "1") == "1",
        }
    except Exception as e:
        logger.debug(f"[Disambiguate] Redis detail 查询失败: {e}")
        return None


def _query_hr_db_by_name(name: str) -> List[Dict[str, Any]]:
    """从 SQLite HR 数据库查询同名员工（消歧 fallback）。"""
    try:
        db_path = _get_hr_db_path()
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.execute(
                "SELECT id, name, department_id, title, email FROM employees WHERE name = ? AND (is_active = 1 OR is_active IS NULL)",
                (name,),
            )
            rows = cursor.fetchall()
            results = []
            for row in rows:
                results.append({
                    "employee_id": str(row["id"]),
                    "name": row["name"],
                    "department": _get_department_name(conn, row["department_id"]) if row["department_id"] else None,
                    "title": row["title"],
                    "email": row["email"],
                    "is_active": True,
                })
            return results
        finally:
            conn.close()
    except Exception as e:
        logger.warning(f"[Disambiguate] SQLite 查询失败: {e}")
        return []


def _get_department_name(conn: sqlite3.Connection, dept_id: Any) -> Optional[str]:
    """获取部门名称（辅助函数）。"""
    if not dept_id:
        return None
    try:
        cursor = conn.execute(
            "SELECT name FROM departments WHERE id = ?",
            (dept_id,),
        )
        row = cursor.fetchone()
        return row["name"] if row else None
    except Exception:
        return None
