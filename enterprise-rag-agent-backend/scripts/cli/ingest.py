from rag.document_loader import load_and_split_documents, get_ingest_root
from rag.vector_store import create_vector_store, drop_vector_collection
from config import Config


def main() -> int:
    print("=== 开始构建企业知识文档智能助手 ===")
    print(f"文档根目录: {Config.DOCUMENT_DIR}")
    print(f"入库范围: {get_ingest_root()} (仅 enterprise/)")

    drop_vector_collection()

    chunks = load_and_split_documents()

    if len(chunks) > 0:
        create_vector_store(chunks)
        print("\n[OK] 知识库构建完成！现在可以开始提问了。")
        return 0

    print(
        f"[FAIL] 未找到可入库文档，请将 PDF/Word/txt 放入 {get_ingest_root()}"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
