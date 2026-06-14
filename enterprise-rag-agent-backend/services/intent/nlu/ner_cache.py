# -*- coding: utf-8 -*-
"""
NER Mesh 缓存模块

提供 LRU 内存缓存，支持：
1. 查询结果缓存
2. TTL 过期
3. 统计信息
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .ner_config import CACHE_CONFIG


@dataclass
class CacheEntry:
    """缓存条目"""
    value: Any
    created_at: float
    hits: int = 0


class NERCache:
    """
    NER 专用 LRU 缓存
    
    特性：
    - LRU 淘汰策略
    - TTL 过期
    - 线程安全
    - 统计信息
    """
    
    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: float = 3600.0,
    ):
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        
        # 统计
        self._stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "expired": 0,
        }
    
    def get(self, key: str) -> Optional[Any]:
        """
        获取缓存值
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值或 None（未命中/过期）
        """
        with self._lock:
            entry = self._cache.get(key)
            
            if entry is None:
                self._stats["misses"] += 1
                return None
            
            # 检查 TTL
            if time.time() - entry.created_at > self._ttl_seconds:
                del self._cache[key]
                self._stats["expired"] += 1
                self._stats["misses"] += 1
                return None
            
            # 命中：移到末尾（LRU）
            self._cache.move_to_end(key)
            entry.hits += 1
            self._stats["hits"] += 1
            
            return entry.value
    
    def set(self, key: str, value: Any) -> None:
        """
        设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
        """
        with self._lock:
            # 如果已存在，更新值
            if key in self._cache:
                self._cache[key] = CacheEntry(
                    value=value,
                    created_at=time.time(),
                )
                self._cache.move_to_end(key)
                return
            
            # 检查容量
            if len(self._cache) >= self._max_size:
                # 淘汰最老的
                self._cache.popitem(last=False)
                self._stats["evictions"] += 1
            
            # 添加新条目
            self._cache[key] = CacheEntry(
                value=value,
                created_at=time.time(),
            )
    
    def invalidate(self, key: str) -> bool:
        """
        删除指定缓存
        
        Args:
            key: 缓存键
            
        Returns:
            是否删除成功
        """
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def clear(self) -> int:
        """
        清空所有缓存
        
        Returns:
            清空的条目数
        """
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        
        Returns:
            统计字典
        """
        with self._lock:
            total = self._stats["hits"] + self._stats["misses"]
            hit_rate = self._stats["hits"] / total if total > 0 else 0.0
            
            return {
                "size": len(self._cache),
                "max_size": self._max_size,
                "ttl_seconds": self._ttl_seconds,
                "hits": self._stats["hits"],
                "misses": self._stats["misses"],
                "evictions": self._stats["evictions"],
                "expired": self._stats["expired"],
                "hit_rate": round(hit_rate, 4),
            }
    
    def cleanup_expired(self) -> int:
        """
        清理过期条目
        
        Returns:
            清理的条目数
        """
        with self._lock:
            now = time.time()
            expired_keys = [
                key for key, entry in self._cache.items()
                if now - entry.created_at > self._ttl_seconds
            ]
            
            for key in expired_keys:
                del self._cache[key]
            
            self._stats["expired"] += len(expired_keys)
            return len(expired_keys)


# ==================== 全局缓存实例 ====================

# 全局缓存（延迟初始化）
_ner_cache: Optional[NERCache] = None
_cache_init_lock = threading.Lock()


def get_ner_cache() -> NERCache:
    """
    获取全局 NER 缓存实例
    
    Returns:
        NERCache 单例
    """
    global _ner_cache
    
    if _ner_cache is None:
        with _cache_init_lock:
            if _ner_cache is None:
                _ner_cache = NERCache(
                    max_size=CACHE_CONFIG.max_size,
                    ttl_seconds=CACHE_CONFIG.ttl_seconds,
                )
    
    return _ner_cache


def clear_ner_cache() -> int:
    """清空全局缓存"""
    cache = get_ner_cache()
    return cache.clear()


def get_cache_stats() -> Dict[str, Any]:
    """获取缓存统计"""
    cache = get_ner_cache()
    return cache.get_stats()


# ==================== 缓存键生成 ====================

def make_cache_key(
    query: str,
    known_names: Optional[list] = None,
    layer: str = "all",
) -> str:
    """
    生成缓存键
    
    Args:
        query: 查询文本
        known_names: 已知姓名列表
        layer: 层级标识
        
    Returns:
        缓存键字符串
    """
    # 规范化查询
    normalized = query.strip().lower()
    
    # 已知姓名排序后加入
    if known_names:
        names_key = ",".join(sorted(known_names))
    else:
        names_key = ""
    
    return f"ner:{layer}:{normalized}:{names_key}"


# ==================== 缓存装饰器 ====================

from functools import wraps
from typing import Callable, TypeVar, ParamSpec

T = TypeVar("T")
P = ParamSpec("P")


def cached(
    layer: str = "all",
    key_func: Optional[Callable[..., str]] = None,
) -> Callable:
    """
    缓存装饰器
    
    用法：
    
    @cached(layer="L1")
    def extract_regex(text: str) -> Optional[NERResult]:
        ...
    """
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            if not CACHE_CONFIG.enabled:
                return func(*args, **kwargs)
            
            cache = get_ner_cache()
            
            # 生成缓存键
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                # 默认键：函数名 + 第一个参数
                cache_key = f"{func.__name__}:{args[0] if args else ''}"
            
            # 尝试获取缓存
            cached_value = cache.get(cache_key)
            if cached_value is not None:
                return cached_value
            
            # 执行函数
            result = func(*args, **kwargs)
            
            # 缓存结果
            if result is not None:
                cache.set(cache_key, result)
            
            return result
        
        return wrapper
    return decorator
