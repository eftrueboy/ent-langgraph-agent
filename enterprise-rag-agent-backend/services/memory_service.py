"""
会话历史：通过可配置后端（Redis / 内存）读写。

【与 LangGraph checkpoint 分工】（详见 services/session_history.py）
- 本模块 history：跨 POST /ask 的 user/assistant 轮次，意图分类与 RAG 重写的主数据源。
- checkpoint：单次请求内图执行状态；每轮 /ask 入口用 Redis 历史整段替换 state.history。
- pending_intent：工具缺参补全，与对话 history 独立。

【状态机支持】
- set_pending_intent: 在询问用户时设置待补全的意图状态
- get_pending_intent: 检查是否有待补全的意图
- clear_pending_intent: 补全完成后清除状态
"""
import logging
from typing import Optional, Dict, Any, List

from config import Config, ConfigurationError
from services.memory_backends import InMemoryBackend, MemoryBackend, RedisMemoryBackend

logger = logging.getLogger(__name__)


class MemoryBackendNotInitializedError(RuntimeError):
    """运行期访问 memory backend 前未完成启动初始化。"""


_backend: Optional[MemoryBackend] = None
_storage_logged: bool = False


def _backend_kind(backend: MemoryBackend) -> str:
    return "redis" if isinstance(backend, RedisMemoryBackend) else "memory"


def _log_session_storage(requested: str, backend: MemoryBackend) -> None:
    """启动时记录实际会话后端。"""
    global _storage_logged
    if _storage_logged:
        return
    _storage_logged = True
    actual = _backend_kind(backend)
    req = (requested or "memory").lower()
    logger.info("session_storage_selected", extra={"requested": req, "actual": actual})


def _create_backend() -> MemoryBackend:
    backend_type = Config.MEMORY_BACKEND.lower()
    if backend_type == "redis":
        return RedisMemoryBackend(
            redis_url=Config.REDIS_URL,
            key_prefix=Config.REDIS_SESSION_PREFIX,
            ttl_seconds=Config.SESSION_TTL_SECONDS,
        )
    if backend_type == "memory":
        return InMemoryBackend()
    if backend_type == "sqlite":
        raise ConfigurationError("MEMORY_BACKEND=sqlite 不支持 session history backend")
    raise ConfigurationError(f"未知 MEMORY_BACKEND: {backend_type}")


def reset_memory_backend() -> None:
    """测试辅助：清空 backend 单例，让下次 init 重新创建。"""
    global _backend, _storage_logged
    _backend = None
    _storage_logged = False


def init_memory_backend(*, force: bool = False) -> MemoryBackend:
    """应用启动时初始化；测试可通过 force=True 重建后端。"""
    global _backend
    if force:
        reset_memory_backend()
    if _backend is None:
        _backend = _create_backend()
        _log_session_storage(Config.MEMORY_BACKEND, _backend)
    return _backend


def get_memory_backend() -> MemoryBackend:
    backend = _backend
    if backend is None:
        raise MemoryBackendNotInitializedError(
            "memory backend 尚未初始化，请在应用启动阶段先调用 init_memory_backend()"
        )
    return backend


def get_history(session_id: str) -> list:
    return get_memory_backend().get_history(session_id)


def update_history(session_id: str, role: str, content: str) -> None:
    get_memory_backend().update_history(session_id, role, content)


def clear_history(session_id: str) -> None:
    get_memory_backend().clear_history(session_id)


# ========== 状态机支持 ==========

def set_pending_intent(
    session_id: str,
    intent: str,
    params: Dict[str, Any],
    missing_fields: List[str],
    ttl_seconds: int = 300,
    dm_state: Optional[str] = None,
    pending_leave_intent: Optional[str] = None,
) -> None:
    """
    设置待补全的意图状态（低层 API；推荐 graph 节点使用 dialogue_manager.dm_enter）
    """
    get_memory_backend().set_pending_intent(
        session_id, intent, params, missing_fields, ttl_seconds, dm_state=dm_state,
        pending_leave_intent=pending_leave_intent,
    )


def get_pending_intent(session_id: str) -> Optional[Dict[str, Any]]:
    """
    获取待补全的意图状态

    在用户回复时调用，检查是否有待补全的意图。

    Returns:
        状态信息，包含 intent, params, missing_fields
        或 None（无待补全意图）
    """
    return get_memory_backend().get_pending_intent(session_id)


def clear_pending_intent(session_id: str) -> None:
    """
    清除待补全的意图状态

    在意图补全完成或取消时调用。
    """
    get_memory_backend().clear_pending_intent(session_id)
