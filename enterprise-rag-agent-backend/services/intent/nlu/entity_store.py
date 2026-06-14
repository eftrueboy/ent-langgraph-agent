# -*- coding: utf-8 -*-
"""
高性能实体存储服务 - 基于 Redis

【解决的问题】
1. 正则/GLiNER 提取到姓名后，需要 O(1) 快速验证是否是公司员工
2. 避免每次都查数据库或跑 LLM 验证
3. 支持高并发、低延迟的实体校验

【实体类型】
- employees: 员工姓名 → 员工ID 映射 (Hash)
- departments: 部门名称 → 部门ID 映射 (Hash)
- leave_types: 假期类型集合 (Set)
- titles: 职位列表 (Set)
- locations: 地点列表 (Set)

【Bloom Filter 优化】
使用 Bloom Filter 快速判断"这个名字可能是员工"，
过滤掉明显不是员工的候选词，避免每次都查 Hash。

【同步机制】
启动时从 HR 数据库一次性加载全量数据到 Redis，
后续增量同步通过事件驱动或定时任务。

Author: 基于LangGraph的企业级Agent助手
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Redis 连接管理
# -------------------------------------------------------------------------

_redis_client: Optional[Any] = None
_redis_lock = threading.Lock()

# Redis Key 前缀
ENTITY_KEY_PREFIX = "entity"
EMPLOYEE_HASH_KEY = f"{ENTITY_KEY_PREFIX}:employees"
DEPARTMENT_HASH_KEY = f"{ENTITY_KEY_PREFIX}:departments"
LEAVE_TYPE_SET_KEY = f"{ENTITY_KEY_PREFIX}:leave_types"
TITLE_SET_KEY = f"{ENTITY_KEY_PREFIX}:titles"
LOCATION_SET_KEY = f"{ENTITY_KEY_PREFIX}:locations"
BLOOM_FILTER_KEY = f"{ENTITY_KEY_PREFIX}:bloom:employees"
ENTITY_META_KEY = f"{ENTITY_KEY_PREFIX}:meta"
# 员工详情 Hash（key = EMP_DETAIL_KEY_PREFIX + employee_id，value = {name, department, title, email}）
EMP_DETAIL_KEY_PREFIX = f"{ENTITY_KEY_PREFIX}:emp_detail:"

# Bloom Filter 参数（预估 10 万员工，0.01% 误判率）
BLOOM_EXPECTED_ENTRIES = 100000
BLOOM_ERROR_RATE = 0.0001


def get_redis_client() -> Any:
    """
    获取 Redis 客户端（单例模式，线程安全）。

    Returns:
        redis.Redis 客户端实例

    Raises:
        RuntimeError: Redis 连接失败
    """
    global _redis_client

    if _redis_client is not None:
        return _redis_client

    with _redis_lock:
        if _redis_client is not None:
            return _redis_client

        try:
            import redis
        except ImportError:
            raise RuntimeError(
                "redis-py 未安装。请运行: pip install redis"
            )

        from config import _default_redis_url
        from config import _get_env, _get_int

        url = _default_redis_url()
        pool = redis.ConnectionPool.from_url(
            url,
            max_connections=20,
            decode_responses=True,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
            retry_on_timeout=True,
        )
        _redis_client = redis.Redis(connection_pool=pool)

        try:
            _redis_client.ping()
            logger.info("[EntityStore] Redis 连接成功: %s", url)
        except Exception as e:
            _redis_client = None
            raise RuntimeError(f"Redis 连接失败: {e}") from e

        return _redis_client


def close_redis_client() -> None:
    """关闭 Redis 连接。"""
    global _redis_client
    with _redis_lock:
        if _redis_client is not None:
            _redis_client.close()
            _redis_client = None
            logger.info("[EntityStore] Redis 连接已关闭")


# -------------------------------------------------------------------------
# 初始化
# -------------------------------------------------------------------------

def init_entity_store(
    employees: Optional[List[Dict[str, Any]]] = None,
    departments: Optional[List[Dict[str, Any]]] = None,
    force: bool = False,
) -> Dict[str, int]:
    """
    初始化实体存储，加载全量数据到 Redis。

    Args:
        employees: 员工列表，每项包含至少 `name` 和 `id` 字段
        departments: 部门列表，每项包含至少 `name` 和 `id` 字段
        force: True 则先清空再写入，False 则增量更新

    Returns:
        各类型实体数量统计
    """
    client = get_redis_client()
    stats = {"employees": 0, "departments": 0, "leave_types": 0}

    pipe = client.pipeline()

    if force:
        keys_to_delete = [
            EMPLOYEE_HASH_KEY,
            DEPARTMENT_HASH_KEY,
            LEAVE_TYPE_SET_KEY,
            TITLE_SET_KEY,
            LOCATION_SET_KEY,
            BLOOM_FILTER_KEY,
        ]
        for key in keys_to_delete:
            pipe.delete(key)
        pipe.execute()
        logger.info("[EntityStore] 已清空现有实体数据")

    if employees:
        _sync_employees_to_redis(client, employees)
        stats["employees"] = len(employees)

    if departments:
        _sync_departments_to_redis(client, departments)
        stats["departments"] = len(departments)

    _init_default_leave_types(client)
    stats["leave_types"] = _get_set_size(client, LEAVE_TYPE_SET_KEY)

    _update_meta(client, stats)
    logger.info("[EntityStore] 初始化完成: %s", stats)

    return stats


def _sync_employees_to_redis(
    client: Any,
    employees: List[Dict[str, Any]],
) -> int:
    """同步员工数据到 Redis Hash + Bloom Filter。"""
    name_to_id: Dict[str, str] = {}
    bloom_members: List[str] = []

    for emp in employees:
        name = emp.get("name", "").strip()
        emp_id = str(emp.get("id", ""))
        if not name or not emp_id:
            continue
        name_to_id[name] = emp_id
        bloom_members.append(name)

        # 处理别名/昵称
        aliases = emp.get("aliases", [])
        if aliases:
            for alias in aliases:
                if alias and isinstance(alias, str):
                    name_to_id[alias.strip()] = emp_id
                    bloom_members.append(alias.strip())

    if not name_to_id:
        return 0

    pipe = client.pipeline()
    pipe.delete(EMPLOYEE_HASH_KEY)
    pipe.hset(EMPLOYEE_HASH_KEY, mapping=name_to_id)

    try:
        import bloom_filter2
        bf = bloom_filter2.BloomFilter(
            max_entries=BLOOM_EXPECTED_ENTRIES,
            error_rate=BLOOM_ERROR_RATE,
        )
        for name in bloom_members:
            bf.add(name)
        pipe.set(BLOOM_FILTER_KEY, bf.tobytes())
        logger.info("[EntityStore] Bloom Filter 已更新，容量: %d", len(bloom_members))
    except ImportError:
        logger.warning(
            "[EntityStore] bloom_filter2 未安装，跳过 Bloom Filter"
        )

    pipe.execute()

    # 写入员工详情 Hash（供实体消歧使用）
    _sync_employee_details(client, employees)

    logger.info("[EntityStore] 员工数据已同步: %d 条", len(name_to_id))
    return len(name_to_id)


def _sync_employee_details(client: Any, employees: List[Dict[str, Any]]) -> None:
    """同步员工详情到 Redis Hash（供实体消歧使用）。"""
    try:
        pipe = client.pipeline()
        for emp in employees:
            emp_id = str(emp.get("id", ""))
            if not emp_id:
                continue
            detail_key = f"{EMP_DETAIL_KEY_PREFIX}{emp_id}"
            detail = {
                "name": emp.get("name", ""),
                "department": emp.get("department") or emp.get("department_id") or "",
                "title": emp.get("title") or "",
                "email": emp.get("email") or "",
                "is_active": "1" if emp.get("is_active", 1) else "0",
            }
            pipe.delete(detail_key)
            pipe.hset(detail_key, mapping=detail)
        pipe.execute()
        logger.info("[EntityStore] 员工详情 Hash 已同步: %d 条", len(employees))
    except Exception as exc:
        logger.warning("[EntityStore] 员工详情同步失败: %s", exc)


def _sync_departments_to_redis(
    client: Any,
    departments: List[Dict[str, Any]],
) -> int:
    """同步部门数据到 Redis Hash。"""
    dept_to_id: Dict[str, str] = {}
    for dept in departments:
        name = dept.get("name", "").strip()
        dept_id = str(dept.get("id", ""))
        if not name or not dept_id:
            continue
        dept_to_id[name] = dept_id

    if dept_to_id:
        pipe = client.pipeline()
        pipe.delete(DEPARTMENT_HASH_KEY)
        pipe.hset(DEPARTMENT_HASH_KEY, mapping=dept_to_id)
        pipe.execute()
        logger.info("[EntityStore] 部门数据已同步: %d 条", len(dept_to_id))

    return len(dept_to_id)


def _init_default_leave_types(client: Any) -> None:
    """初始化默认假期类型集合。"""
    default_types = {
        "年假", "病假", "事假", "婚假", "产假", "陪产假",
        "丧假", "调休", "公假", "工伤假", "哺乳假", "护理假",
    }
    existing = client.smembers(LEAVE_TYPE_SET_KEY)
    if not existing:
        client.sadd(LEAVE_TYPE_SET_KEY, *default_types)
        logger.info("[EntityStore] 默认假期类型已初始化: %d 种", len(default_types))
    else:
        client.sadd(LEAVE_TYPE_SET_KEY, *default_types)


def _update_meta(client: Any, stats: Dict[str, int]) -> None:
    """更新实体存储元数据。"""
    meta = {
        "last_sync": time.time(),
        "last_sync_str": time.strftime("%Y-%m-%d %H:%M:%S"),
        "counts": stats,
    }
    client.hset(ENTITY_META_KEY, mapping={"info": json.dumps(meta, ensure_ascii=False)})


def _get_set_size(client: Any, key: str) -> int:
    """获取 Set 类型的元素数量。"""
    try:
        return client.scard(key)
    except Exception:
        return 0


# -------------------------------------------------------------------------
# 验证 API
# -------------------------------------------------------------------------

def validate_employee(name: str) -> Optional[str]:
    """
    O(1) 验证员工姓名。

    Args:
        name: 待验证的姓名

    Returns:
        员工ID（验证通过）| None（不是公司员工）
    """
    if not name:
        return None

    try:
        client = get_redis_client()
        return client.hget(EMPLOYEE_HASH_KEY, name.strip())
    except Exception as e:
        logger.error("[EntityStore] 验证员工失败: %s", e)
        return None


def validate_employees_batch(names: List[str]) -> Dict[str, Optional[str]]:
    """
    批量 O(1) 验证员工姓名。

    Args:
        names: 待验证的姓名列表

    Returns:
        {姓名: 员工ID 或 None}
    """
    if not names:
        return {}

    try:
        client = get_redis_client()
        pipe = client.pipeline()
        for name in names:
            pipe.hget(EMPLOYEE_HASH_KEY, name.strip())
        results = pipe.execute()
        return {n: r for n, r in zip(names, results) if n}
    except Exception as e:
        logger.error("[EntityStore] 批量验证员工失败: %s", e)
        return {n: None for n in names}


def validate_department(dept_name: str) -> Optional[str]:
    """
    O(1) 验证部门名称。

    Args:
        dept_name: 待验证的部门名称

    Returns:
        部门ID（验证通过）| None（部门不存在）
    """
    if not dept_name:
        return None

    try:
        client = get_redis_client()
        return client.hget(DEPARTMENT_HASH_KEY, dept_name.strip())
    except Exception as e:
        logger.error("[EntityStore] 验证部门失败: %s", e)
        return None


def validate_leave_type(leave_type: str) -> bool:
    """
    O(1) 验证假期类型。

    Args:
        leave_type: 待验证的假期类型

    Returns:
        True（有效）| False（无效）
    """
    if not leave_type:
        return False

    try:
        client = get_redis_client()
        return client.sismember(LEAVE_TYPE_SET_KEY, leave_type.strip())
    except Exception as e:
        logger.error("[EntityStore] 验证假期类型失败: %s", e)
        return False


def is_potential_employee(name: str) -> bool:
    """
    使用 Bloom Filter 快速判断"这个名字可能是员工"。

    注意：Bloom Filter 有 0.01% 误判率（可能把非员工判断为"可能是"），
    但绝不会把真实员工判断为"不可能是"。

    适用场景：前置过滤，避免不必要的 Hash 查询。

    Args:
        name: 待检查的姓名

    Returns:
        True（可能是员工，需进一步验证）| False（肯定不是员工）
    """
    if not name:
        return False

    try:
        client = get_redis_client()
        bf_bytes = client.get(BLOOM_FILTER_KEY)
        if not bf_bytes:
            return True

        import bloom_filter2
        bf = bloom_filter2.BloomFilter.frombytes(bf_bytes)
        return name.strip() in bf
    except ImportError:
        return True
    except Exception as e:
        logger.warning("[EntityStore] Bloom Filter 检查失败: %s", e)
        return True


# -------------------------------------------------------------------------
# 增量同步（从 HR 数据库）
# -------------------------------------------------------------------------

def sync_from_hr_database(
    hr_db_path: Optional[str] = None,
) -> Dict[str, int]:
    """
    从 HR 数据库同步实体数据到 Redis。

    典型 HR 数据库结构：
    - employees: id, name, department_id, ...
    - departments: id, name, ...

    Args:
        hr_db_path: HR 数据库路径，默认使用 config.DB_PATH

    Returns:
        同步统计 {employees, departments}
    """
    import sqlite3

    if hr_db_path is None:
        from config import Config
        hr_db_path = str(Config.DB_PATH)

    stats = {"employees": 0, "departments": 0}

    try:
        conn = sqlite3.connect(hr_db_path)
        conn.row_factory = sqlite3.Row

        employees = _load_employees_from_db(conn)
        departments = _load_departments_from_db(conn)
        conn.close()

        stats = init_entity_store(
            employees=employees,
            departments=departments,
            force=True,
        )

    except Exception as e:
        logger.error("[EntityStore] 从 HR 数据库同步失败: %s", e)
        raise

    return stats


def _load_employees_from_db(conn: Any) -> List[Dict[str, Any]]:
    """从数据库加载员工数据。"""
    try:
        cursor = conn.execute("""
            SELECT id, name, department_id, title, email
            FROM employees
            WHERE is_active = 1 OR is_active IS NULL
        """)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    except Exception:
        try:
            cursor = conn.execute("SELECT id, name FROM employees")
            rows = cursor.fetchall()
            return [{"id": r[0], "name": r[1]} for r in rows]
        except Exception as e:
            logger.warning("[EntityStore] 无法加载员工表: %s", e)
            return []


def _load_departments_from_db(conn: Any) -> List[Dict[str, Any]]:
    """从数据库加载部门数据。"""
    try:
        cursor = conn.execute("SELECT id, name FROM departments")
        rows = cursor.fetchall()
        return [{"id": r[0], "name": r[1]} for r in rows]
    except Exception as e:
        logger.warning("[EntityStore] 无法加载部门表: %s", e)
        return []


# -------------------------------------------------------------------------
# 缓存失效
# -------------------------------------------------------------------------

def invalidate_employee(employee_id: str) -> None:
    """失效指定员工的缓存。"""
    try:
        client = get_redis_client()
        cursor = client.hscan_iter(EMPLOYEE_HASH_KEY, match=f"*{employee_id}*")
        keys_to_delete = [k for k in cursor]
        if keys_to_delete:
            client.hdel(EMPLOYEE_HASH_KEY, *keys_to_delete)
            logger.info("[EntityStore] 已失效员工: %s", keys_to_delete)
    except Exception as e:
        logger.error("[EntityStore] 失效员工缓存失败: %s", e)


def clear_all_entities() -> None:
    """清空所有实体数据（谨慎使用）。"""
    try:
        client = get_redis_client()
        keys = [
            EMPLOYEE_HASH_KEY,
            DEPARTMENT_HASH_KEY,
            LEAVE_TYPE_SET_KEY,
            TITLE_SET_KEY,
            LOCATION_SET_KEY,
            BLOOM_FILTER_KEY,
            ENTITY_META_KEY,
        ]
        pipe = client.pipeline()
        for key in keys:
            pipe.delete(key)
        pipe.execute()
        logger.warning("[EntityStore] 所有实体数据已清空")
    except Exception as e:
        logger.error("[EntityStore] 清空实体数据失败: %s", e)


def get_entity_stats() -> Dict[str, Any]:
    """获取实体存储统计信息。"""
    try:
        client = get_redis_client()
        pipe = client.pipeline()
        pipe.hlen(EMPLOYEE_HASH_KEY)
        pipe.hlen(DEPARTMENT_HASH_KEY)
        pipe.scard(LEAVE_TYPE_SET_KEY)
        pipe.scard(TITLE_SET_KEY)
        pipe.scard(LOCATION_SET_KEY)
        pipe.hget(ENTITY_META_KEY, "info")
        results = pipe.execute()

        meta = {}
        if results[5]:
            meta = json.loads(results[5])

        return {
            "employees": results[0],
            "departments": results[1],
            "leave_types": results[2],
            "titles": results[3],
            "locations": results[4],
            "meta": meta,
        }
    except Exception as e:
        logger.error("[EntityStore] 获取统计信息失败: %s", e)
        return {}


# -------------------------------------------------------------------------
# 便捷函数（供 NER Mesh 直接调用）
# -------------------------------------------------------------------------

def verify_name_is_employee(name: str) -> bool:
    """
    便捷函数：判断提取到的姓名是否是公司员工。

    集成 Bloom Filter 前置过滤 + Hash 精确验证：

    1. Bloom Filter 快速判断（O(1)，可能误判）
       → 误判为"可能是" → 继续 Hash 验证
       → 判断为"不是" → 直接返回 False

    2. Hash 精确验证（O(1)）
       → 命中 → 返回 True
       → 未命中 → 返回 False

    Args:
        name: NER 提取到的姓名

    Returns:
        True（是公司员工）| False（不是公司员工）
    """
    if not name:
        return False

    if not is_potential_employee(name):
        return False

    return validate_employee(name) is not None


def check_and_get_employee_id(name: str) -> Tuple[bool, Optional[str]]:
    """
    判断姓名是否是公司员工，并返回员工ID。

    与 verify_name_is_employee 的区别：
    - verify_name_is_employee: 只返回 bool
    - check_and_get_employee_id: 返回 (bool, employee_id)

    Args:
        name: NER 提取到的姓名

    Returns:
        (is_employee, employee_id)
        - (True, "E001") → 是公司员工，employee_id 为 "E001"
        - (False, None) → 不是公司员工
    """
    if not name:
        return False, None

    if not is_potential_employee(name):
        return False, None

    emp_id = validate_employee(name)
    return emp_id is not None, emp_id
