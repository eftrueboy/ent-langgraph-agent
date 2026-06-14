"""
查看向量数据库中的所有文档来源
"""
import logging

from rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)


def list_all_sources():
    logger.info("list_sources_start")
    vector_store = get_vector_store()
    collection = vector_store._collection

    results = collection.get()

    if not results or not results.get('metadatas'):
        logger.info("list_sources_empty")
        return

    sources = set()
    for metadata in results['metadatas']:
        source = metadata.get('source', '未知')
        sources.add(source)

    logger.info(
        "list_sources_summary",
        extra={"record_count": len(results['metadatas']), "source_count": len(sources)},
    )
    for source in sorted(sources):
        logger.info("list_sources_item", extra={"source": source})


if __name__ == "__main__":
    list_all_sources()
