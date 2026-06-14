# -*- coding: utf-8 -*-
"""
三层 NER Mesh 架构（工业级版本）

┌─────────────────────────────────────────────────────────────┐
│  L1: 正则兜底 (毫秒级, 0 成本)                              │
│      → 处理 80% 简单查询                                     │
└─────────────────────────────────────────────────────────────┘
                        ↓ 失败
┌─────────────────────────────────────────────────────────────┐
│  L2: GLiNER NER (快速)                                     │
│      → 处理中等复杂度                                        │
└─────────────────────────────────────────────────────────────┘
                        ↓ 失败
┌─────────────────────────────────────────────────────────────┐
│  L3: qwen3-4B (低成本)                                    │
│      → 处理困难查询                                          │
└─────────────────────────────────────────────────────────────┘
                        ↓ 失败
┌─────────────────────────────────────────────────────────────┐
│  L4: qwen3-14B-AWQ (精准, 高成本)                          │
│      → 处理复杂边界情况                                      │
└─────────────────────────────────────────────────────────────┘

【工业级特性】
- 配置化：正则策略、超时、阈值均可配置
- 缓存：LRU + TTL 缓存
- 可观测：统计信息、延迟追踪
- 可扩展：层级可插拔
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import Config
from services.intent.nlu.gliner_client import gliner_client
from services.resilience import (
    DegradedCode,
    classify_http_exception,
    get_llm_breaker,
)

# 导入配置模块
from .ner_config import (
    REGEX_STRATEGIES,
    NAME_STOPWORDS,
    NAME_MIN_LEN,
    NAME_MAX_LEN,
    LAYER_CONFIGS,
    CACHE_CONFIG,
    THRESHOLD_CONFIG,
    NER_SYSTEM_PROMPT,
    get_env_bool,
)

# 导入缓存模块
from .ner_cache import get_ner_cache, make_cache_key, get_cache_stats, clear_ner_cache

# 导入实体存储模块（Redis 高性能验证）
from .entity_store import check_and_get_employee_id

logger = logging.getLogger(__name__)


# ==================== Redis 实体验证辅助函数 ====================

def _verify_employee(name: str) -> Tuple[bool, Optional[str]]:
    """
    验证姓名是否是公司员工（O(1) Redis 查询）。

    使用 Bloom Filter 预过滤 + Hash 精确验证。

    Args:
        name: 待验证的姓名

    Returns:
        (is_employee, employee_id)
        - is_employee=True, employee_id=员工ID → 是公司员工
        - is_employee=False, employee_id=None → 不是公司员工
    """
    try:
        return check_and_get_employee_id(name)
    except Exception as e:
        logger.warning(f"[NER Mesh] Redis 验证失败: {e}")
        return False, None


def _try_confirm_employee(
    result: NERMeshResult,
    name: str,
    layer: NERLayer,
    score: float,
    method: str,
    latency_ms: float,
) -> bool:
    """
    尝试将提取到的姓名确认为员工。

    核心逻辑：
    1. 验证姓名是否是公司员工（Redis O(1) 查询）
    2. 如果是 → 直接确认为 final_name，返回 True
    3. 如果不是 → 不确认，返回 False（继续下一层）

    这样可以保证：只要某一层提取到的是公司员工，就立即返回。

    Args:
        result: NERMeshResult 对象（会被修改）
        name: 待验证的姓名
        layer: 来源层级
        score: 置信度
        method: 方法描述
        latency_ms: 延迟

    Returns:
        True → 已确认为公司员工，result.final_name 已设置
        False → 不是公司员工，需继续尝试其他层
    """
    is_employee, employee_id = _verify_employee(name)
    if not is_employee:
        logger.info(f"[NER Mesh] ✗ 员工验证失败: '{name}' 不是公司员工，继续尝试其他层")
        return False

    # 同名消歧
    try:
        from services.intent.nlu.entity_disambiguate import is_ambiguous, disambiguate_by_context
        ambiguous, candidates = is_ambiguous(name)
        if ambiguous and len(candidates) > 1:
            logger.warning(
                f"[NER Mesh] ⚠ 同名消歧: '{name}' 有 {len(candidates)} 个候选: "
                f"{[c.get('department', '?') for c in candidates]}"
            )
            if query:
                disambiguated_id, disambiguated_by = disambiguate_by_context(name, query, candidates)
                if disambiguated_id:
                    employee_id = disambiguated_id
                    logger.info(
                        f"[NER Mesh] ✓ 同名消歧成功: '{name}' → ID={employee_id} "
                        f"(by={disambiguated_by})"
                    )
                else:
                    result.ambiguous_entities.append({
                        "name": name,
                        "candidates": candidates,
                        "query": query,
                    })
                    return False
            else:
                result.ambiguous_entities.append({
                    "name": name,
                    "candidates": candidates,
                    "query": query,
                })
                return False
    except ImportError:
        logger.debug("[NER Mesh] entity_disambiguate 模块未安装，跳过同名消歧")
    except Exception as exc:
        logger.warning(f"[NER Mesh] 消歧过程出错: {exc}")

    result.final_name = name
    result.final_employee_id = employee_id
    result.final_score = score
    result.used_layers.append(layer)
    logger.info(
        f"[NER Mesh] ✓ 员工验证通过: '{name}' (ID={employee_id}, "
        f"layer={layer.value}, score={score:.2f})"
    )
    return True


# ==================== NER 结果数据结构 ====================

class NERLayer(Enum):
    """NER 层级来源"""
    REGEX = "regex"          # L1: 正则兜底
    GLINER = "gliner"       # L2: GLiNER NER
    LLM_4B = "llm_4b"      # L3: qwen3-4B
    LLM_14B = "llm_14b"    # L4: qwen3-14B-AWQ
    CACHE = "cache"          # 来自缓存
    FAILED = "failed"       # 提取失败


@dataclass
class NERResult:
    """NER 提取结果"""
    text: str                    # 提取的实体文本
    label: str                   # 实体类型 (person, etc.)
    score: float = 1.0          # 置信度 (0-1)
    layer: NERLayer = NERLayer.REGEX  # 来源层级
    method: str = ""            # 具体方法描述
    latency_ms: float = 0.0     # 延迟
    employee_id: Optional[str] = None  # 🆕 Redis 验证后的员工ID（已验证）

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "label": self.label,
            "score": round(self.score, 3),
            "layer": self.layer.value,
            "method": self.method,
            "latency_ms": round(self.latency_ms, 2),
            "employee_id": self.employee_id,  # 🆕 包含员工ID
        }


@dataclass
class NERMeshResult:
    """NER Mesh 聚合结果"""
    query: str
    results: List[NERResult] = field(default_factory=list)
    final_name: Optional[str] = None
    final_score: float = 0.0
    used_layers: List[NERLayer] = field(default_factory=list)
    total_latency_ms: float = 0.0
    from_cache: bool = False
    final_employee_id: Optional[str] = None  # 最终确定的员工ID
    # 🆕 同名消歧候选（无法自动消歧时传递给下游追问）
    ambiguous_entities: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "results": [r.to_dict() for r in self.results],
            "final_name": self.final_name,
            "final_score": round(self.final_score, 3),
            "used_layers": [l.value for l in self.used_layers],
            "total_latency_ms": round(self.total_latency_ms, 2),
            "from_cache": self.from_cache,
            "final_employee_id": self.final_employee_id,
            "ambiguous_entities": self.ambiguous_entities,
        }


# ==================== L1: 正则提取（配置化） ====================

def _is_valid_name(text: str) -> bool:
    """验证是否是有效的姓名"""
    if not text or len(text) < NAME_MIN_LEN or len(text) > NAME_MAX_LEN:
        return False
    if not re.match(THRESHOLD_CONFIG.name_charset, text):
        return False
    if text in NAME_STOPWORDS:
        return False
    return True


def _regex_extract_all_names(text: str) -> List[NERResult]:
    """
    L1: 配置化正则提取
    
    使用 ner_config 中的策略配置
    """
    results = []
    t0 = time.perf_counter()
    
    # 按优先级排序
    sorted_strategies = sorted(
        [s for s in REGEX_STRATEGIES if s.enabled],
        key=lambda x: x.priority
    )
    
    for strategy in sorted_strategies:
        # 处理后缀模式
        if strategy.postfixes:
            for suffix in strategy.postfixes:
                for name_len in [NAME_MIN_LEN, NAME_MAX_LEN]:
                    pattern = rf"^([\u4e00-\u9fa5]{{{name_len}}}){re.escape(suffix)}"
                    match = re.match(pattern, text)
                    if match:
                        name = match.group(1)
                        if _is_valid_name(name) and _verify_employee(name)[0]:
                            results.append(NERResult(
                                text=name,
                                label="person",
                                score=strategy.score,
                                layer=NERLayer.REGEX,
                                method=strategy.name,
                                latency_ms=(time.perf_counter() - t0) * 1000,
                            ))
                            return results  # 找到即返回
        
        # 处理正则模式
        for pattern in strategy.patterns:
            match = re.search(pattern, text)
            if match:
                # 尝试获取捕获组，如果没有则使用整个匹配
                try:
                    name = match.group(1)
                except IndexError:
                    name = match.group(0)
                
                if _is_valid_name(name) and _verify_employee(name)[0]:
                    results.append(NERResult(
                        text=name,
                        label="person",
                        score=strategy.score,
                        layer=NERLayer.REGEX,
                        method=strategy.name,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                    ))
                    return results
    
    return results


def _regex_extract_name(text: str) -> Optional[NERResult]:
    """L1: 正则提取单个姓名"""
    results = _regex_extract_all_names(text)
    return results[0] if results else None


# ==================== L2: GLiNER ====================

def _gliner_extract_name(text: str) -> Optional[NERResult]:
    """L2: GLiNER NER 提取"""
    if not LAYER_CONFIGS["L2_GLINER"].enabled:
        return None
    
    t0 = time.perf_counter()
    
    try:
        if not gliner_client.health_check():
            return None
        
        semantic_labels = ["a person's full name or given name"]
        result = gliner_client.extract(
            text, 
            labels=semantic_labels, 
            threshold=THRESHOLD_CONFIG.gliner_threshold
        )
        
        persons = [e for e in result.get("entities", []) if e.get("label") == "person"]
        
        if not persons:
            return None
        
        best = max(persons, key=lambda x: x.get("score", 0))
        text_val = best.get("text", "")
        
        if 2 <= len(text_val) <= 4 and re.match(r"^[\u4e00-\u9fa5]+$", text_val):
            return NERResult(
                text=text_val,
                label="person",
                score=best.get("score", 0.5),
                layer=NERLayer.GLINER,
                method="gliner_semantic",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        
        return None
    except Exception as e:
        logger.warning(f"[NER Mesh] GLiNER failed: {e}")
        return None


# ==================== L3: qwen3-4B ====================

def _call_llm_ner(
    query: str,
    url: str,
    model: str,
    timeout: float = 30.0,
) -> Tuple[Optional[List[str]], Optional[DegradedCode], float]:
    """
    调用 LLM 进行 NER 提取
    
    Returns:
        (names, error_code, latency_ms)
    """
    breaker = get_llm_breaker()
    t0 = time.perf_counter()
    
    # 断路器检查
    blocked = breaker.before_call()
    if blocked is not None:
        return None, DegradedCode.CIRCUIT_OPEN, 0.0
    
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(
                url,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": NER_SYSTEM_PROMPT},
                        {"role": "user", "content": query},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 100,
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            
            if resp.status_code != 200:
                breaker.record_failure()
                return None, DegradedCode.HTTP_ERROR, latency_ms
            
            breaker.record_success()
            raw = resp.json()["choices"][0]["message"]["content"]
            
            # 解析 JSON
            try:
                names = json.loads(raw)
                if isinstance(names, list):
                    return names, None, latency_ms
            except json.JSONDecodeError:
                pass
            
            return None, DegradedCode.PARSE_ERROR, latency_ms
            
    except (httpx.TimeoutException, httpx.RequestError) as e:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        breaker.record_failure()
        deg = classify_http_exception(e)
        return None, deg, latency_ms
    except Exception as e:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        logger.warning(f"[NER Mesh] LLM call failed: {e}")
        return None, DegradedCode.UNKNOWN, latency_ms


def _llm_extract_name_4b(text: str) -> Optional[NERResult]:
    """L3: qwen3-4B NER 提取"""
    if not LAYER_CONFIGS["L3_LLM_4B"].enabled:
        return None
    
    config = LAYER_CONFIGS["L3_LLM_4B"]
    url = f"{Config.PLANNER_URL}/chat/completions"
    
    names, error, latency = _call_llm_ner(
        text, 
        url, 
        Config.PLANNER_MODEL, 
        timeout=config.timeout_ms / 1000
    )
    
    if error or not names:
        logger.info(f"[NER Mesh] LLM-4B failed: {error}")
        return None
    
    for name in names:
        if 2 <= len(name) <= 4 and re.match(r"^[\u4e00-\u9fa5]+$", name):
            return NERResult(
                text=name,
                label="person",
                score=0.85,
                layer=NERLayer.LLM_4B,
                method=f"llm_4b ({latency:.0f}ms)",
                latency_ms=latency,
            )
    
    return None


# ==================== L4: qwen3-14B-AWQ ====================

def _llm_extract_names_14b(text: str) -> List[NERResult]:
    """L4: qwen3-14B-AWQ NER 提取（支持多姓名）"""
    if not LAYER_CONFIGS["L4_LLM_14B"].enabled:
        return []
    
    config = LAYER_CONFIGS["L4_LLM_14B"]
    url = f"{Config.EXECUTOR_URL}/chat/completions"
    
    names, error, latency = _call_llm_ner(
        text, 
        url, 
        Config.EXECUTOR_MODEL, 
        timeout=config.timeout_ms / 1000
    )
    
    if error or not names:
        logger.info(f"[NER Mesh] LLM-14B failed: {error}")
        return []
    
    results = []
    for name in names:
        if 2 <= len(name) <= 4 and re.match(r"^[\u4e00-\u9fa5]+$", name):
            results.append(NERResult(
                text=name,
                label="person",
                score=0.95,
                layer=NERLayer.LLM_14B,
                method=f"llm_14b ({latency:.0f}ms)",
                latency_ms=latency,
            ))
    
    return results


def _llm_extract_name_14b(text: str) -> Optional[NERResult]:
    """L4: qwen3-14B-AWQ NER 提取（单个姓名）"""
    results = _llm_extract_names_14b(text)
    return results[0] if results else None


# ==================== 主入口：NER Mesh ====================

def extract_person_mesh(
    query: str,
    known_names: Optional[List[str]] = None,
    max_layers: int = 4,
    use_cache: bool = True,
) -> NERMeshResult:
    """
    三层 NER Mesh 主入口（工业级版本）

    核心策略：
    1. 每层提取后立即验证是否是公司员工（Redis O(1) 查询）
    2. 只要某一层提取到已验证的员工，就立即返回
    3. 不是公司员工的候选会被拒绝，继续尝试其他层

    Args:
        query: 用户查询
        known_names: 已知员工名单（可选）
        max_layers: 最大调用层级 (1=正则, 2=+GLiNER, 3=+LLM-4B, 4=+LLM-14B)
        use_cache: 是否使用缓存

    Returns:
        NERMeshResult: 包含所有层级结果和最终确定的姓名
    """
    t0 = time.perf_counter()

    # 初始化缓存（提前初始化，确保所有分支都能访问）
    cache = None
    cache_key = None
    if use_cache and CACHE_CONFIG.enabled:
        cache = get_ner_cache()
        cache_key = make_cache_key(query, known_names, layer=f"L{max_layers}")
        cached_result = cache.get(cache_key)

        if cached_result is not None:
            cached_result.total_latency_ms = (time.perf_counter() - t0) * 1000
            cached_result.from_cache = True
            logger.info(f"[NER Mesh] Cache hit for: '{query}'")
            return cached_result

    result = NERMeshResult(query=query)

    logger.info(f"[NER Mesh] Starting extraction for: '{query}' (max_layers={max_layers})")

    # 核心策略：每层提取后立即验证是否是公司员工
    # 只要某一层提取到已验证的员工，就立即返回

    # L1: 正则提取 → 验证员工
    if max_layers >= 1 and LAYER_CONFIGS["L1_REGEX"].enabled:
        regex_results = _regex_extract_all_names(query)
        if regex_results:
            result.results.extend(regex_results)
            # 验证第一个候选是否是公司员工
            if _try_confirm_employee(
                result,
                name=regex_results[0].text,
                layer=NERLayer.REGEX,
                score=regex_results[0].score,
                method=regex_results[0].method,
                latency_ms=regex_results[0].latency_ms,
            ):
                # 已确认为员工，直接返回
                result.total_latency_ms = (time.perf_counter() - t0) * 1000.0
                _cache_result(result, cache, cache_key, use_cache)
                return result
            # 不是员工，继续尝试其他层

    # L2: GLiNER → 验证员工
    if not result.final_name and max_layers >= 2:
        gliner_result = _gliner_extract_name(query)
        if gliner_result:
            result.results.append(gliner_result)
            if _try_confirm_employee(
                result,
                name=gliner_result.text,
                layer=NERLayer.GLINER,
                score=gliner_result.score,
                method=gliner_result.method,
                latency_ms=gliner_result.latency_ms,
            ):
                result.total_latency_ms = (time.perf_counter() - t0) * 1000.0
                _cache_result(result, cache, cache_key, use_cache)
                return result

    # L3: qwen3-4B → 验证员工
    if not result.final_name and max_layers >= 3:
        llm_result = _llm_extract_name_4b(query)
        if llm_result:
            result.results.append(llm_result)
            if _try_confirm_employee(
                result,
                name=llm_result.text,
                layer=NERLayer.LLM_4B,
                score=llm_result.score,
                method=llm_result.method,
                latency_ms=llm_result.latency_ms,
            ):
                result.total_latency_ms = (time.perf_counter() - t0) * 1000.0
                _cache_result(result, cache, cache_key, use_cache)
                return result

    # L4: qwen3-14B-AWQ → 验证员工
    if not result.final_name and max_layers >= 4:
        llm_result = _llm_extract_name_14b(query)
        if llm_result:
            result.results.append(llm_result)
            if _try_confirm_employee(
                result,
                name=llm_result.text,
                layer=NERLayer.LLM_14B,
                score=llm_result.score,
                method=llm_result.method,
                latency_ms=llm_result.latency_ms,
            ):
                result.total_latency_ms = (time.perf_counter() - t0) * 1000.0
                _cache_result(result, cache, cache_key, use_cache)
                return result

    # L5: 已知员工库（内存 List，作为兜底）
    # 仅在 Redis 不可用时使用
    if not result.final_name and known_names:
        for name in sorted(known_names, key=len, reverse=True):
            if name in query:
                is_emp, emp_id = _verify_employee(name)
                if is_emp:
                    result.final_name = name
                    result.final_employee_id = emp_id
                    result.final_score = 0.7
                    result.used_layers.append(NERLayer.REGEX)
                    logger.info(f"[NER Mesh] L5 Known name matched (Redis verified): '{name}' (ID={emp_id})")
                    break
                # 即使内存 List 有，也需要 Redis 验证通过才行
                logger.info(f"[NER Mesh] L5 name '{name}' not in Redis, skipping")

    result.total_latency_ms = (time.perf_counter() - t0) * 1000.0

    # 缓存结果（只有有结果的才缓存）
    _cache_result(result, cache, cache_key, use_cache)

    logger.info(
        f"[NER Mesh] Finished: name='{result.final_name}', "
        f"employee_id={result.final_employee_id}, "
        f"score={result.final_score:.2f}, layers={result.used_layers}, "
        f"latency={result.total_latency_ms:.0f}ms"
    )

    return result


def _cache_result(
    result: NERMeshResult,
    cache: Any,
    cache_key: Optional[str],
    use_cache: bool,
) -> None:
    """缓存 NER 结果"""
    if use_cache and CACHE_CONFIG.enabled and result.final_name and cache and cache_key:
        cache.set(cache_key, result)


# ==================== 便捷函数 ====================

def extract_person_with_fallback(
    query: str,
    known_names: Optional[List[str]] = None,
    use_cache: bool = True,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    提取人名（带完整结果信息）
    
    Returns:
        (name, detail_dict)
    """
    mesh_result = extract_person_mesh(query, known_names, max_layers=4, use_cache=use_cache)
    
    detail = mesh_result.to_dict()
    detail["success"] = mesh_result.final_name is not None
    
    return mesh_result.final_name, detail


# ==================== 管理接口 ====================

def get_ner_stats() -> Dict[str, Any]:
    """获取 NER 统计信息"""
    cache_stats = get_cache_stats() if CACHE_CONFIG.enabled else {}
    
    return {
        "cache": cache_stats,
        "layers": {
            name: {"enabled": cfg.enabled, "timeout_ms": cfg.timeout_ms}
            for name, cfg in LAYER_CONFIGS.items()
        },
        "config": {
            "cache_enabled": CACHE_CONFIG.enabled,
            "gliner_threshold": THRESHOLD_CONFIG.gliner_threshold,
        }
    }


def clear_ner_cache() -> int:
    """清空 NER 缓存"""
    cache = get_ner_cache()
    return cache.clear()
