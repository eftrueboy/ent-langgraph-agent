import os
import warnings
from pathlib import Path
from urllib.parse import quote_plus, urlparse

# -------------------------------------------------------------------------
# dotenv 加载（必须在所有配置读取之前执行）
# -------------------------------------------------------------------------
_BASE_DIR = Path(__file__).parent
_env_file = _BASE_DIR / ".env"
if _env_file.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_file, override=False)
    except ImportError:
        with open(_env_file, encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if not _line or _line.startswith("#"):
                    continue
                if "=" in _line:
                    _k, _v = _line.split("=", 1)
                    _k = _k.strip()
                    _v = _v.strip().strip('"').strip("'")
                    if _k and _k not in os.environ:
                        os.environ[_k] = _v


class ConfigurationError(RuntimeError):
    """关键配置缺失或格式非法。"""


BASE_DIR = Path(__file__).parent
_ALLOWED_ENVS = {"dev", "test", "prod"}
_ALLOWED_MEMORY_BACKENDS = {"memory", "redis", "sqlite"}


def _get_env(name: str, default: str = "") -> str:
    val = os.environ.get(name)
    if val is not None:
        return val.strip()
    return default


def _get_bool(name: str, default: bool) -> bool:
    raw = _get_env(name, "true" if default else "false").lower()
    return raw in ("1", "true", "yes", "on")


def _get_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw = _get_env(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} 非法: {raw}") from exc
    if minimum is not None and value < minimum:
        raise ConfigurationError(f"{name} 非法: {raw}")
    if maximum is not None and value > maximum:
        raise ConfigurationError(f"{name} 非法: {raw}")
    return value


def _get_float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = _get_env(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} 非法: {raw}") from exc
    if minimum is not None and value < minimum:
        raise ConfigurationError(f"{name} 非法: {raw}")
    if maximum is not None and value > maximum:
        raise ConfigurationError(f"{name} 非法: {raw}")
    return value


def _require_env(name: str) -> str:
    value = _get_env(name)
    if not value:
        raise ConfigurationError(f"{name} 未配置")
    return value


def _validate_url(name: str, value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(f"{name} 非法: {value}")
    return value.rstrip("/")


def _warn_if_localhost_in_prod(name: str, url: str) -> None:
    if "127.0.0.1" in url or "localhost" in url.lower():
        warnings.warn(
            f"[PROD-WARN] {name}={url!r} 指向本机地址。"
            " 生产环境请通过环境变量覆盖为实际服务地址。",
            UserWarning,
            stacklevel=3,
        )


def _default_redis_url() -> str:
    explicit = _get_env("REDIS_URL")
    if explicit:
        return explicit
    host = _get_env("REDIS_HOST", "127.0.0.1")
    port_num = _get_int("REDIS_PORT", 6379, minimum=1)
    db_num = _get_int("REDIS_DB", 0, minimum=0)
    password = os.environ.get("REDIS_PASSWORD", "")
    if not host:
        raise ConfigurationError("REDIS_HOST 不能为空")
    if password:
        return f"redis://:{quote_plus(password)}@{host}:{port_num}/{db_num}"
    return f"redis://{host}:{port_num}/{db_num}"


class Config:
    APP_ENV = _get_env("APP_ENV", _get_env("ENV", "dev")).lower()

    # ---- 路径 ----
    DOCUMENT_DIR = BASE_DIR / "data" / "documents"
    INGEST_DOCUMENT_DIR = DOCUMENT_DIR / "enterprise"
    VECTOR_DB_PATH = BASE_DIR / "vector_db"
    DB_PATH = BASE_DIR / "data" / "hr.db"
    CHECKPOINT_SQLITE_PATH = BASE_DIR / "checkpoints.db"

    # ---- 服务器 ----
    SERVER_HOST = _get_env("SERVER_HOST", "0.0.0.0")
    SERVER_PORT = _get_int("SERVER_PORT", 9000, minimum=1, maximum=65535)

    # ---- Embedding ----
    EMBEDDING_MODEL = _get_env("EMBEDDING_MODEL", "BAAI/bge-m3")

    # ---- Executor ----
    EXECUTOR_URL = _validate_url(
        "EXECUTOR_URL", _get_env("EXECUTOR_URL", "http://127.0.0.1:8000/v1")
    )
    EXECUTOR_MODEL = _get_env("EXECUTOR_MODEL", "Qwen3-14B-AWQ")
    EXECUTOR_TEMPERATURE = _get_float("EXECUTOR_TEMPERATURE", 0.3, minimum=0.0, maximum=2.0)

    # ---- Planner ----
    PLANNER_URL = _validate_url(
        "PLANNER_URL", _get_env("PLANNER_URL", "http://127.0.0.1:8001/v1")
    )
    INTENT_LLM_URL = PLANNER_URL
    PLANNER_MODEL = _get_env("PLANNER_MODEL", "Qwen3-4B")

    # ---- GLiNER ----
    GLINER_URL = _validate_url(
        "GLINER_URL", _get_env("GLINER_URL", "http://127.0.0.1:8005")
    )
    GLINER_ENABLED = _get_bool("GLINER_ENABLED", True)

    # ---- 其他服务 ----
    BGE_URL = _validate_url(
        "BGE_URL", _get_env("BGE_URL", "http://127.0.0.1:8002/v1")
    )
    RERANKER_URL = _validate_url(
        "RERANKER_URL", _get_env("RERANKER_URL", "http://127.0.0.1:8003/v1/rerank")
    )
    QUERY_REWRITE_URL = _validate_url(
        "QUERY_REWRITE_URL", _get_env("QUERY_REWRITE_URL", "http://127.0.0.1:8004/v1")
    )
    QUERY_REWRITE_MODEL = _get_env("QUERY_REWRITE_MODEL", "Qwen3-1.7B")
    QUERY_REWRITE_TEMPERATURE = _get_float(
        "QUERY_REWRITE_TEMPERATURE", 0.1, minimum=0.0, maximum=2.0
    )

    # ---- 会话记忆 ----
    MEMORY_BACKEND = _get_env("MEMORY_BACKEND", "memory").lower()
    REDIS_URL = _default_redis_url()
    REDIS_SESSION_PREFIX = _get_env("REDIS_SESSION_PREFIX", "doc_graph:session:")
    SESSION_TTL_SECONDS = _get_int("SESSION_TTL_SECONDS", 7 * 24 * 3600, minimum=1)

    # ---- 熔断参数 ----
    LLM_BREAKER_FAILURE_THRESHOLD = _get_int("LLM_BREAKER_FAILURE_THRESHOLD", 5, minimum=1)
    LLM_BREAKER_RECOVERY_SECONDS = _get_float("LLM_BREAKER_RECOVERY_SECONDS", 60.0, minimum=0.1)
    BGE_BREAKER_FAILURE_THRESHOLD = _get_int("BGE_BREAKER_FAILURE_THRESHOLD", 8, minimum=1)
    BGE_BREAKER_RECOVERY_SECONDS = _get_float("BGE_BREAKER_RECOVERY_SECONDS", 45.0, minimum=0.1)

    # ---- 检索参数 ----
    RETRIEVER_K = _get_int("RETRIEVER_K", 6, minimum=1)
    RETRIEVER_TOP_K_SEARCH = _get_int("RETRIEVER_TOP_K_SEARCH", 20, minimum=1)
    RETRIEVER_TOP_K_RERANK = _get_int("RETRIEVER_TOP_K_RERANK", 5, minimum=1)

    # ---- LLM 超时（秒）----
    EXECUTOR_TIMEOUT = _get_float("EXECUTOR_TIMEOUT", 120.0, minimum=1.0)
    PLANNER_TIMEOUT = _get_float("PLANNER_TIMEOUT", 60.0, minimum=1.0)
    QUERY_REWRITE_TIMEOUT = _get_float("QUERY_REWRITE_TIMEOUT", 15.0, minimum=1.0)

    # ---- 对话上下文 ----
    MAX_QUERY_LENGTH = _get_int("MAX_QUERY_LENGTH", 2000, minimum=1)
    MAX_HISTORY_LENGTH = _get_int("MAX_HISTORY_LENGTH", 10, minimum=1)
    MAX_TOKENS = _get_int("MAX_TOKENS", 4096, minimum=1)

    # ---- 流式输出 ----
    FLUSH_INTERVAL = _get_float("FLUSH_INTERVAL", 0.1, minimum=0.01)
    FLUSH_CHARS = _get_int("FLUSH_CHARS", 30, minimum=1)


_REQUIRED_IN_PROD = {
    "EXECUTOR_URL": Config.EXECUTOR_URL,
    "EXECUTOR_MODEL": Config.EXECUTOR_MODEL,
    "PLANNER_URL": Config.PLANNER_URL,
    "PLANNER_MODEL": Config.PLANNER_MODEL,
    "BGE_URL": Config.BGE_URL,
    "RERANKER_URL": Config.RERANKER_URL,
    "QUERY_REWRITE_URL": Config.QUERY_REWRITE_URL,
}

_LOCALHOST_WARN_URLS = [
    ("EXECUTOR_URL", Config.EXECUTOR_URL),
    ("PLANNER_URL", Config.PLANNER_URL),
    ("BGE_URL", Config.BGE_URL),
    ("RERANKER_URL", Config.RERANKER_URL),
    ("QUERY_REWRITE_URL", Config.QUERY_REWRITE_URL),
    ("GLINER_URL", Config.GLINER_URL),
]


def validate_runtime_config(*, strict: bool | None = None) -> None:
    env = Config.APP_ENV
    if env not in _ALLOWED_ENVS:
        raise ConfigurationError(f"APP_ENV 非法: {env}")

    backend = Config.MEMORY_BACKEND
    if backend not in _ALLOWED_MEMORY_BACKENDS:
        raise ConfigurationError(f"MEMORY_BACKEND 非法: {backend}")

    if strict is None:
        strict = env == "prod"

    # 所有环境：验证 URL 格式合法性
    for name, url in _LOCALHOST_WARN_URLS:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigurationError(f"{name} 非法 URL: {url}")
        if strict:
            _warn_if_localhost_in_prod(name, url)

    if backend == "redis":
        redis_url = _require_env("REDIS_URL") if strict else Config.REDIS_URL
        parsed = urlparse(redis_url)
        if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname:
            raise ConfigurationError(f"REDIS_URL 非法: {redis_url}")

    if strict:
        for name, value in _REQUIRED_IN_PROD.items():
            if not value:
                raise ConfigurationError(f"{name} 未配置")
        if not _get_env("REDIS_URL") and Config.MEMORY_BACKEND == "redis":
            raise ConfigurationError("生产环境使用 redis 后端时必须显式配置 REDIS_URL")
        if not _get_env("REDIS_PASSWORD") and Config.MEMORY_BACKEND == "redis":
            raise ConfigurationError("生产环境使用 redis 后端时必须显式配置 REDIS_PASSWORD")
