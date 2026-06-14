# -*- coding: utf-8 -*-
"""
NER Mesh 并行调用模块

提供：
1. 批量处理支持
2. 并行调用优化
3. 超时控制
4. 最佳效果选择 (Best-of-N)
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .ner_mesh import (
    NERLayer,
    NERMeshResult,
    NERResult,
    extract_person_mesh,
    _regex_extract_name,
    _gliner_extract_name,
    _llm_extract_name_4b,
    _llm_extract_name_14b,
)
from .ner_config import LAYER_CONFIGS, CACHE_CONFIG
from .ner_cache import get_ner_cache, make_cache_key

logger = logging.getLogger(__name__)

# 线程池大小
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ner_")


# ==================== 批量处理 ====================

def extract_persons_batch(
    queries: List[str],
    known_names: Optional[List[str]] = None,
    max_layers: int = 4,
    use_cache: bool = True,
) -> List[NERMeshResult]:
    """
    批量提取人名
    
    Args:
        queries: 查询列表
        known_names: 已知员工名单
        max_layers: 最大层级
        use_cache: 是否使用缓存
    
    Returns:
        NERMeshResult 列表
    """
    results = []
    
    for query in queries:
        result = extract_person_mesh(
            query=query,
            known_names=known_names,
            max_layers=max_layers,
            use_cache=use_cache,
        )
        results.append(result)
    
    return results


def extract_persons_batch_parallel(
    queries: List[str],
    known_names: Optional[List[str]] = None,
    max_layers: int = 4,
    use_cache: bool = True,
    max_workers: int = 4,
) -> List[NERMeshResult]:
    """
    并行批量提取人名
    
    使用线程池并行处理多个查询
    
    Args:
        queries: 查询列表
        known_names: 已知员工名单
        max_layers: 最大层级
        use_cache: 是否使用缓存
        max_workers: 最大并行数
    
    Returns:
        NERMeshResult 列表（顺序与输入一致）
    """
    if not queries:
        return []
    
    # 单查询直接处理
    if len(queries) == 1:
        return [extract_person_mesh(
            query=queries[0],
            known_names=known_names,
            max_layers=max_layers,
            use_cache=use_cache,
        )]
    
    futures = []
    for query in queries:
        future = _EXECUTOR.submit(
            extract_person_mesh,
            query=query,
            known_names=known_names,
            max_layers=max_layers,
            use_cache=use_cache,
        )
        futures.append(future)
    
    results = []
    for i, future in enumerate(futures):
        try:
            result = future.result(timeout=30.0)
            results.append(result)
        except FuturesTimeoutError:
            logger.warning(f"[NER Batch] Query {i} timeout")
            results.append(NERMeshResult(query=queries[i]))
        except Exception as e:
            logger.error(f"[NER Batch] Query {i} failed: {e}")
            results.append(NERMeshResult(query=queries[i]))
    
    return results


# ==================== 并行分层调用 ====================

@dataclass
class LayerResult:
    """层级调用结果"""
    layer: NERLayer
    result: Optional[NERResult]
    latency_ms: float
    error: Optional[str] = None


def _call_with_timeout(
    func,
    args: tuple,
    timeout_ms: float,
) -> Tuple[Optional[Any], float, Optional[str]]:
    """
    带超时的函数调用
    
    Returns:
        (result, latency_ms, error)
    """
    import time
    t0 = time.perf_counter()
    
    future = _EXECUTOR.submit(func, *args)
    try:
        result = future.result(timeout=timeout_ms / 1000)
        latency_ms = (time.perf_counter() - t0) * 1000
        return result, latency_ms, None
    except FuturesTimeoutError:
        latency_ms = (time.perf_counter() - t0) * 1000
        return None, latency_ms, "timeout"
    except Exception as e:
        latency_ms = (time.perf_counter() - t0) * 1000
        return None, latency_ms, str(e)


def extract_person_parallel(
    query: str,
    known_names: Optional[List[str]] = None,
    strategy: str = "fast",
) -> NERMeshResult:
    """
    并行人名提取（工业级版本）
    
    Args:
        query: 用户查询
        known_names: 已知员工名单
        strategy: 调用策略
            - "fast": 优先快速方案
            - "accurate": 优先准确方案
            - "parallel": 并行调用所有层
    
    Returns:
        NERMeshResult
    """
    from .ner_mesh import NERMeshResult
    import time
    
    t0 = time.perf_counter()
    
    # 1. 同步正则（始终执行）
    regex_result = _regex_extract_name(query)
    
    if regex_result:
        result = NERMeshResult(
            query=query,
            results=[regex_result],
            final_name=regex_result.text,
            final_score=regex_result.score,
            used_layers=[NERLayer.REGEX],
            total_latency_ms=(time.perf_counter() - t0) * 1000,
        )
        # 更新缓存
        if CACHE_CONFIG.enabled:
            cache = get_ner_cache()
            cache_key = make_cache_key(query, known_names, layer="L1")
            cache.set(cache_key, result)
        return result
    
    # 2. 并行调用 L2 (GLiNER) 和 L3 (LLM-4B)
    if strategy == "parallel":
        # 并行调用
        futures = []
        
        if LAYER_CONFIGS["L2_GLINER"].enabled:
            futures.append(("L2_GLINER", _gliner_extract_name, (query,)))
        
        if LAYER_CONFIGS["L3_LLM_4B"].enabled:
            futures.append(("L3_LLM_4B", _llm_extract_name_4b, (query,)))
        
        if not futures:
            # 无可用层
            return NERMeshResult(
                query=query,
                total_latency_ms=(time.perf_counter() - t0) * 1000,
            )
        
        # 并行执行
        layer_results = []
        for name, func, args in futures:
            layer = NERLayer.GLINER if name == "L2_GLINER" else NERLayer.LLM_4B
            result, latency, error = _call_with_timeout(
                func, args,
                timeout_ms=LAYER_CONFIGS[name].timeout_ms
            )
            layer_results.append(LayerResult(
                layer=layer,
                result=result,
                latency_ms=latency,
                error=error,
            ))
        
        # 选择最佳结果
        best_result = None
        best_score = 0.0
        used_layers = []
        
        for lr in layer_results:
            if lr.result and lr.result.score > best_score:
                best_result = lr.result
                best_score = lr.result.score
            if lr.result or lr.error:
                used_layers.append(lr.layer)
        
        if best_result:
            return NERMeshResult(
                query=query,
                results=[best_result],
                final_name=best_result.text,
                final_score=best_result.score,
                used_layers=used_layers,
                total_latency_ms=(time.perf_counter() - t0) * 1000,
            )
    
    # 3. 快速策略：先 GLiNER，失败后 LLM-4B
    elif strategy == "fast":
        # L2 GLiNER
        gliner_result, gliner_latency, gliner_error = _call_with_timeout(
            _gliner_extract_name, (query,),
            timeout_ms=LAYER_CONFIGS["L2_GLINER"].timeout_ms
        )
        
        if gliner_result:
            return NERMeshResult(
                query=query,
                results=[gliner_result],
                final_name=gliner_result.text,
                final_score=gliner_result.score,
                used_layers=[NERLayer.GLINER],
                total_latency_ms=(time.perf_counter() - t0) * 1000,
            )
        
        # L3 LLM-4B
        llm_result, llm_latency, llm_error = _call_with_timeout(
            _llm_extract_name_4b, (query,),
            timeout_ms=LAYER_CONFIGS["L3_LLM_4B"].timeout_ms
        )
        
        if llm_result:
            return NERMeshResult(
                query=query,
                results=[llm_result],
                final_name=llm_result.text,
                final_score=llm_result.score,
                used_layers=[NERLayer.LLM_4B],
                total_latency_ms=(time.perf_counter() - t0) * 1000,
            )
    
    # 4. 精确策略：直接用 LLM-14B
    elif strategy == "accurate":
        llm_result, latency, error = _call_with_timeout(
            _llm_extract_name_14b, (query,),
            timeout_ms=LAYER_CONFIGS["L4_LLM_14B"].timeout_ms
        )
        
        if llm_result:
            return NERMeshResult(
                query=query,
                results=[llm_result],
                final_name=llm_result.text,
                final_score=llm_result.score,
                used_layers=[NERLayer.LLM_14B],
                total_latency_ms=(time.perf_counter() - t0) * 1000,
            )
    
    # 5. 已知员工库兜底
    if known_names:
        for name in sorted(known_names, key=len, reverse=True):
            if name in query:
                result = NERMeshResult(
                    query=query,
                    results=[NERResult(
                        text=name,
                        label="person",
                        score=0.7,
                        layer=NERLayer.REGEX,
                        method="known_name",
                    )],
                    final_name=name,
                    final_score=0.7,
                    used_layers=[NERLayer.REGEX],
                    total_latency_ms=(time.perf_counter() - t0) * 1000,
                )
                return result
    
    return NERMeshResult(
        query=query,
        total_latency_ms=(time.perf_counter() - t0) * 1000,
    )


# ==================== Best-of-N ====================

def extract_person_best_of_n(
    query: str,
    known_names: Optional[List[str]] = None,
    n: int = 3,
    layer: str = "L4_LLM_14B",
) -> Tuple[Optional[str], NERMeshResult]:
    """
    Best-of-N: 多模型调用，选择最佳结果
    
    Args:
        query: 查询
        known_names: 已知姓名
        n: 调用次数
        layer: 使用的层级 ("L3_LLM_4B" | "L4_LLM_14B")
    
    Returns:
        (best_name, mesh_result)
    """
    from .ner_mesh import NERMeshResult
    import time
    
    t0 = time.perf_counter()
    
    if layer == "L3_LLM_4B":
        extractor = _llm_extract_name_4b
        layer_enum = NERLayer.LLM_4B
    else:
        extractor = _llm_extract_name_14b
        layer_enum = NERLayer.LLM_14B
    
    results = []
    timeout_ms = LAYER_CONFIGS.get(layer, LAYER_CONFIGS["L4_LLM_14B"]).timeout_ms
    
    # 并行调用 N 次
    futures = []
    for _ in range(n):
        future = _EXECUTOR.submit(extractor, query)
        futures.append(future)
    
    # 收集结果
    for future in futures:
        try:
            result = future.result(timeout=timeout_ms / 1000)
            if result:
                results.append(result)
        except FuturesTimeoutError:
            pass
        except Exception as e:
            logger.warning(f"[Best-of-N] Call failed: {e}")
    
    if not results:
        return None, NERMeshResult(
            query=query,
            total_latency_ms=(time.perf_counter() - t0) * 1000,
        )
    
    # 选择最佳结果
    best = max(results, key=lambda x: x.score)
    
    return best.text, NERMeshResult(
        query=query,
        results=results,
        final_name=best.text,
        final_score=best.score,
        used_layers=[layer_enum],
        total_latency_ms=(time.perf_counter() - t0) * 1000,
    )
