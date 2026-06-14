import logging
import warnings

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# 抑制 LangChain 0.2.x Chroma 迁移警告（将在 LangChain 1.0 统一处理）
warnings.filterwarnings(
    "ignore",
    message="The class `Chroma` was deprecated",
    category=DeprecationWarning,
)

from config import Config

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "enterprise_knowledge"
_embedder_singleton = None
_vector_store_singleton = None


def _create_embedder() -> OpenAIEmbeddings:
    """创建远程 BGE Embedding 客户端（禁用系统代理）。"""
    import httpx

    sync_client = httpx.Client(trust_env=False)
    async_client = httpx.AsyncClient(trust_env=False)

    return OpenAIEmbeddings(
        model="bge-m3",
        openai_api_base=Config.BGE_URL,
        openai_api_key="none",
        http_client=sync_client,
        http_async_client=async_client,
        check_embedding_ctx_length=False,
    )


def get_embedder():
    """Embedding 单例，避免重复创建 httpx 客户端。"""
    global _embedder_singleton
    if _embedder_singleton is None:
        _embedder_singleton = _create_embedder()
    return _embedder_singleton


def reset_vector_store_cache() -> None:
    """清空向量库 / Embedding 缓存（重建索引或单测用）。"""
    global _embedder_singleton, _vector_store_singleton
    _embedder_singleton = None
    _vector_store_singleton = None


def drop_vector_collection() -> bool:
    """删除 Chroma collection（全量重建前；无需手动删 vector_db 目录）。"""
    import chromadb

    reset_vector_store_cache()
    try:
        client = chromadb.PersistentClient(path=str(Config.VECTOR_DB_PATH))
        client.delete_collection(_COLLECTION_NAME)
        logger.info(
            "vector_store_collection_dropped",
            extra={"collection": _COLLECTION_NAME},
        )
        return True
    except (chromadb.errors.CollectionNotFoundError, OSError) as exc:
        logger.warning(
            "vector_store_drop_collection_failed",
            extra={"collection": _COLLECTION_NAME, "error": str(exc)[:200]},
        )
        return False


def _load_chroma() -> Chroma:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_community")
        return Chroma(
            persist_directory=str(Config.VECTOR_DB_PATH),
            embedding_function=get_embedder(),
            collection_name=_COLLECTION_NAME,
        )


def create_vector_store(chunks):
    """创建或全量重建向量数据库，并更新单例。"""
    global _vector_store_singleton
    logger.info(
        "vector_store_creating",
        extra={"bge_url": Config.BGE_URL, "chunk_count": len(chunks)},
    )

    embedder = get_embedder()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        persist_directory=str(Config.VECTOR_DB_PATH),
        collection_name=_COLLECTION_NAME,
    )

    _vector_store_singleton = vector_store
    logger.info(
        "vector_store_created",
        extra={"chunk_count": len(chunks)},
    )
    return vector_store


def get_vector_store():
    """加载已存在的向量数据库（模块级单例）。"""
    global _vector_store_singleton
    if _vector_store_singleton is not None:
        return _vector_store_singleton

    logger.debug(
        "vector_store_loading",
        extra={"path": str(Config.VECTOR_DB_PATH)},
    )
    _vector_store_singleton = _load_chroma()
    logger.debug("vector_store_loaded")
    return _vector_store_singleton


def add_documents_to_store(chunks):
    """向现有向量数据库添加文档片段（走单例）。"""
    if not chunks:
        return False

    logger.info(
        "vector_store_adding",
        extra={"chunk_count": len(chunks)},
    )
    try:
        vector_store = get_vector_store()
        vector_store.add_documents(chunks)
        logger.info(
            "vector_store_incremental_success",
            extra={"chunk_count": len(chunks)},
        )
        return True
    except (OSError, ValueError, KeyError) as exc:
        logger.warning(
            "vector_store_incremental_failed",
            extra={"chunk_count": len(chunks), "error": str(exc)[:200]},
        )
        return False
