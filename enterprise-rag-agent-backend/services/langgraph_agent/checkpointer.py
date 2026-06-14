"""
LangGraph Checkpoint 持久化

【支持的后端】
1. AsyncRedisSaver - Redis 存储（推荐生产）
2. AsyncSqliteSaver - SQLite 存储（需 aiosqlite，支持 astream/ainvoke）
3. MemorySaver - 内存存储（开发/测试）

注意：LangGraph 的 astream / ainvoke 必须使用支持 async 的 Saver，不可使用同步 SqliteSaver。
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)

try:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    import aiosqlite

    ASYNC_SQLITE_AVAILABLE = True
except ImportError:
    ASYNC_SQLITE_AVAILABLE = False
    AsyncSqliteSaver = None  # type: ignore
    aiosqlite = None  # type: ignore

try:
    from langgraph.checkpoint.redis import AsyncRedisSaver
    import redis.exceptions as redis_exc

    REDIS_SAVER_AVAILABLE = True
    REDIS_EXC = redis_exc
except ImportError:
    REDIS_SAVER_AVAILABLE = False
    AsyncRedisSaver = None  # type: ignore
    REDIS_EXC = None  # type: ignore

DEFAULT_SQLITE_PATH = "checkpoints.db"

_active_checkpointer: Any = None


def set_active_checkpointer(saver: Any) -> None:
    global _active_checkpointer
    _active_checkpointer = saver


async def close_active_checkpointer(*, timeout: float = 5.0) -> None:
    """关闭 Checkpointer，5 秒超时保护避免 Ctrl+C hang。"""
    import asyncio

    global _active_checkpointer
    saver = _active_checkpointer
    _active_checkpointer = None
    if saver is None:
        return
    conn = getattr(saver, "conn", None)
    if conn is not None:
        try:
            await asyncio.wait_for(conn.close(), timeout=timeout)
            logger.info("checkpoint_sqlite_connection_closed")
        except asyncio.TimeoutError:
            logger.warning("checkpoint_close_timed_out", extra={"timeout_s": timeout})
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            logger.warning(
                "checkpoint_close_failed",
                extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
            )


async def create_async_checkpointer(
    backend: str = "redis",
    **kwargs: Any,
):
    """
    异步创建 Checkpointer（供 FastAPI startup / astream 使用）。
    """
    if backend == "redis":
        if not REDIS_SAVER_AVAILABLE:
            logger.error(
                "checkpoint_redis_import_failed",
                extra={
                    "reason": "langgraph.checkpoint.redis not installed or import error",
                    "fallback": "sqlite",
                },
            )
            return await create_async_checkpointer("sqlite", **kwargs)

        redis_url = kwargs.get("redis_url")
        logger.info("checkpoint_using_redis", extra={"redis_url": redis_url})
        try:
            saver = AsyncRedisSaver(redis_url=redis_url)
            logger.info("checkpoint_redis_created")
            return saver
        except (
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            ConnectionError,
            OSError,
        ) as exc:
            exc_type = type(exc).__name__
            exc_args = getattr(exc, "args", ())
            logger.error(
                "checkpoint_redis_connection_failed",
                extra={
                    "redis_url": redis_url,
                    "error_type": exc_type,
                    "error_message": str(exc),
                    "error_args": exc_args,
                    "fallback": "sqlite",
                },
            )
            return await create_async_checkpointer("sqlite", **kwargs)

    if backend == "sqlite":
        if not ASYNC_SQLITE_AVAILABLE:
            logger.warning("checkpoint_sqlite_unavailable_fallback_memory")
            return MemorySaver()

        db_path = kwargs.get("db_path", DEFAULT_SQLITE_PATH)
        logger.info("checkpoint_using_sqlite", extra={"db_path": db_path})
        conn = await aiosqlite.connect(db_path)
        saver = AsyncSqliteSaver(conn)
        logger.info("checkpoint_sqlite_created")
        return saver

    if backend == "memory":
        logger.info("checkpoint_using_memory")
        return MemorySaver()

    logger.warning("checkpoint_unknown_backend_fallback_redis", extra={"backend": backend})
    return await create_async_checkpointer("redis", **kwargs)


async def create_async_checkpointer_from_config():
    """从 config 异步创建 Checkpointer。"""
    from config import Config

    backend = (Config.MEMORY_BACKEND or "memory").lower()
    if backend == "memory":
        return await create_async_checkpointer("memory")
    if backend == "sqlite":
        return await create_async_checkpointer("sqlite", db_path=str(Config.CHECKPOINT_SQLITE_PATH))
    return await create_async_checkpointer("redis", redis_url=Config.REDIS_URL)


def create_checkpointer(backend: str = "redis", **kwargs: Any):
    """
    同步创建 Checkpointer（仅 memory 可靠；sqlite/redis 请用 create_async_checkpointer）。
    """
    if backend == "memory":
        logger.info("checkpoint_using_memory")
        return MemorySaver()

    logger.warning(
        "checkpoint_sync_path_fallback_memory",
        extra={"backend": backend},
    )
    return MemorySaver()


def create_checkpointer_from_config():
    """
    同步入口：返回 MemorySaver 占位，真实 saver 在 FastAPI startup 中替换。

    测试可设 MEMORY_BACKEND=memory 或显式传入 MemorySaver()。
    """
    from config import Config

    backend = (Config.MEMORY_BACKEND or "memory").lower()
    if backend == "memory":
        return create_checkpointer("memory")
    return MemorySaver()
