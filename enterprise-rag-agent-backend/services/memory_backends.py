"""
会话记忆存储后端：内存 / Redis。

【状态机支持】
- pending_intent: 当前等待补全的意图
- pending_params: 已填充的参数
- pending_missing: 还缺少的字段
- 在询问用户时设置状态，回答时检查状态
"""
import json
import logging
import threading
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from constants import MAX_HISTORY_LENGTH

logger = logging.getLogger(__name__)


class MemoryBackend(ABC):
    @abstractmethod
    def get_history(self, session_id: str) -> List[dict]:
        pass

    @abstractmethod
    def update_history(self, session_id: str, role: str, content: str) -> None:
        pass

    @abstractmethod
    def clear_history(self, session_id: str) -> None:
        pass

    @abstractmethod
    def set_pending_intent(
        self,
        session_id: str,
        intent: str,
        params: Dict[str, Any],
        missing_fields: List[str],
        ttl_seconds: int = 300,
        dm_state: Optional[str] = None,
        pending_leave_intent: Optional[str] = None,
    ) -> None:
        """设置待补全的意图状态"""
        pass

    @abstractmethod
    def get_pending_intent(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取待补全的意图状态"""
        pass

    @abstractmethod
    def clear_pending_intent(self, session_id: str) -> None:
        """清除待补全的意图状态"""
        pass


class InMemoryBackend(MemoryBackend):
    def __init__(self):
        self._sessions: dict[str, List[dict]] = {}
        self._pending_intents: dict[str, dict] = {}
        self._lock = threading.RLock()
        logger.warning(
            "inmemory_backend_enabled",
            extra={"backend": "memory", "concurrency": "single_process_best_effort"},
        )

    def get_history(self, session_id: str) -> List[dict]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def update_history(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = []
            self._sessions[session_id].append({"role": role, "content": content})
            if len(self._sessions[session_id]) > MAX_HISTORY_LENGTH:
                self._sessions[session_id] = self._sessions[session_id][-MAX_HISTORY_LENGTH:]

    def clear_history(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._pending_intents.pop(session_id, None)

    def set_pending_intent(
        self,
        session_id: str,
        intent: str,
        params: Dict[str, Any],
        missing_fields: List[str],
        ttl_seconds: int = 300,
        dm_state: Optional[str] = None,
        pending_leave_intent: Optional[str] = None,
    ) -> None:
        """设置待补全的意图状态"""
        import time
        with self._lock:
            self._pending_intents[session_id] = {
                "state": dm_state or "COLLECT_SLOTS",
                "intent": intent,
                "params": params,
                "missing_fields": missing_fields,
                "created_at": time.time(),
                "ttl_seconds": ttl_seconds,
                "pending_leave_intent": pending_leave_intent,
            }
        logger.debug(
            "pending_intent_set",
            extra={
                "backend": "memory",
                "session_id": session_id,
                "intent": intent,
                "state": dm_state or "COLLECT_SLOTS",
                "missing_fields": list(missing_fields),
                "ttl_seconds": ttl_seconds,
            },
        )

    def get_pending_intent(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取待补全的意图状态（InMemory backend 自行执行 TTL 过期判断）。"""
        import time
        with self._lock:
            pending = self._pending_intents.get(session_id)
            if not pending:
                return None

            elapsed = time.time() - pending.get("created_at", 0)
            if elapsed > pending.get("ttl_seconds", 300):
                self._pending_intents.pop(session_id, None)
                logger.info(
                    "pending_intent_expired",
                    extra={
                        "backend": "memory",
                        "session_id": session_id,
                        "ttl_seconds": pending.get("ttl_seconds", 300),
                    },
                )
                return None

            return dict(pending)

    def clear_pending_intent(self, session_id: str) -> None:
        """清除待补全的意图状态"""
        with self._lock:
            self._pending_intents.pop(session_id, None)
        logger.debug(
            "pending_intent_cleared",
            extra={"backend": "memory", "session_id": session_id},
        )


class RedisMemoryBackend(MemoryBackend):
    def __init__(self, redis_url: str, key_prefix: str, ttl_seconds: int):
        import redis
        import socket

        self._prefix = key_prefix
        self._ttl = ttl_seconds

        try:
            safe_url = redis_url.split("@")[-1] if "@" in redis_url else redis_url
            logger.info("redis_connecting", extra={"backend": "redis", "target": safe_url})

            self._client = redis.from_url(redis_url, decode_responses=True)
            self._client.ping()

            logger.info("redis_connected", extra={"backend": "redis", "target": safe_url})

        except redis.exceptions.AuthenticationError as e:
            error_msg = f"Redis 认证失败: {e}"
            logger.error(
                "redis_auth_failed",
                extra={"backend": "redis", "error": error_msg},
            )
            raise ConnectionError(error_msg) from e

        except redis.exceptions.ConnectionError as e:
            host = redis_url.split("@")[-1].split("/")[0] if "@" in redis_url else redis_url
            try:
                ip = socket.gethostbyname(host.split(":")[0])
                error_msg = f"Redis 连接失败: {host} -> {ip} (DNS解析成功但端口不可达)"
            except socket.gaierror:
                error_msg = f"Redis 连接失败: {host} (DNS解析失败，请检查主机名)"

            logger.error(
                "redis_connection_failed",
                extra={
                    "backend": "redis",
                    "target": host,
                    "error_type": type(e).__name__,
                    "error": error_msg,
                },
            )
            raise ConnectionError(error_msg) from e

        except redis.exceptions.TimeoutError as e:
            safe_url = redis_url.split("@")[-1] if "@" in redis_url else redis_url
            error_msg = f"Redis 连接超时: {safe_url}"
            logger.error(
                "redis_timeout",
                extra={
                    "backend": "redis",
                    "target": safe_url,
                    "error_type": type(e).__name__,
                    "error": error_msg,
                },
            )
            raise ConnectionError(error_msg) from e

        except (ValueError, TypeError, OSError, redis.RedisError) as e:
            safe_url = redis_url.split("@")[-1] if "@" in redis_url else redis_url
            error_msg = f"Redis 初始化失败: {safe_url}"
            logger.exception(
                "redis_init_failed",
                extra={
                    "backend": "redis",
                    "target": safe_url,
                    "error_type": type(e).__name__,
                    "error": str(e),
                },
            )
            raise ConnectionError(f"{error_msg}: {type(e).__name__}: {e}") from e

    def _key(self, session_id: str) -> str:
        return f"{self._prefix}{session_id}"

    def _pending_key(self, session_id: str) -> str:
        """状态机存储的 key"""
        return f"{self._prefix}pending:{session_id}"

    def get_history(self, session_id: str) -> List[dict]:
        raw = self._client.get(self._key(session_id))
        if not raw:
            return []
        try:
            data = json.loads(raw)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            logger.warning(
                "history_decode_failed",
                extra={"backend": "redis", "session_id": session_id},
            )
            return []

    def update_history(self, session_id: str, role: str, content: str) -> None:
        history = self.get_history(session_id)
        history.append({"role": role, "content": content})
        if len(history) > MAX_HISTORY_LENGTH:
            history = history[-MAX_HISTORY_LENGTH:]
        self._client.setex(
            self._key(session_id),
            self._ttl,
            json.dumps(history, ensure_ascii=False),
        )

    def clear_history(self, session_id: str) -> None:
        self._client.delete(self._key(session_id))
        self._client.delete(self._pending_key(session_id))

    def set_pending_intent(
        self,
        session_id: str,
        intent: str,
        params: Dict[str, Any],
        missing_fields: List[str],
        ttl_seconds: int = 300,
        dm_state: Optional[str] = None,
        pending_leave_intent: Optional[str] = None,
    ) -> None:
        """设置待补全的意图状态"""
        state: Dict[str, Any] = {
            "state": dm_state or "COLLECT_SLOTS",
            "intent": intent,
            "params": params,
            "missing_fields": missing_fields,
            "created_at": __import__("time").time(),
            "ttl_seconds": ttl_seconds,
        }
        if pending_leave_intent:
            state["pending_leave_intent"] = pending_leave_intent
        self._client.setex(
            self._pending_key(session_id),
            ttl_seconds,
            json.dumps(state, ensure_ascii=False),
        )
        logger.debug(
            "pending_intent_set",
            extra={
                "backend": "redis",
                "session_id": session_id,
                "intent": intent,
                "state": dm_state or "COLLECT_SLOTS",
                "missing_fields": list(missing_fields),
                "ttl_seconds": ttl_seconds,
            },
        )

    def get_pending_intent(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取待补全的意图状态（Redis backend 仅依赖 Redis key TTL 控制过期）。"""
        raw = self._client.get(self._pending_key(session_id))
        if not raw:
            return None
        try:
            state = json.loads(raw)
            return state if isinstance(state, dict) else None
        except json.JSONDecodeError:
            logger.warning(
                "pending_intent_decode_failed",
                extra={"backend": "redis", "session_id": session_id},
            )
            return None

    def clear_pending_intent(self, session_id: str) -> None:
        """清除待补全的意图状态"""
        self._client.delete(self._pending_key(session_id))
        logger.debug(
            "pending_intent_cleared",
            extra={"backend": "redis", "session_id": session_id},
        )
