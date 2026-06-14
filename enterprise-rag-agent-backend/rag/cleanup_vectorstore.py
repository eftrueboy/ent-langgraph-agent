"""
清理向量数据库中特定文档的索引
"""
import logging
import sys

from rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)


def delete_doc_from_vectorstore(doc_name):
    """删除指定文档的所有索引"""
    logger.info("cleanup_vectorstore_start", extra={"doc_name": doc_name})
    vector_store = get_vector_store()

    collection = vector_store._collection
    results = collection.get(where={"source": doc_name})

    if not results or not results.get('ids'):
        logger.info("cleanup_vectorstore_no_match", extra={"doc_name": doc_name})
        return 0

    ids_to_delete = results['ids']
    logger.info(
        "cleanup_vectorstore_matches_found",
        extra={"doc_name": doc_name, "match_count": len(ids_to_delete)},
    )

    collection.delete(ids=ids_to_delete)
    logger.info(
        "cleanup_vectorstore_deleted",
        extra={"doc_name": doc_name, "deleted_count": len(ids_to_delete)},
    )

    return len(ids_to_delete)


if __name__ == "__main__":
    doc_name = sys.argv[1] if len(sys.argv) > 1 else "公司考勤管理制度.docx"
    count = delete_doc_from_vectorstore(doc_name)
    logger.info("cleanup_vectorstore_complete", extra={"doc_name": doc_name, "deleted_count": count})
