"""向已有向量库增量入库单个或多个文档（无需全量重建）。"""
import sys
from pathlib import Path

from config import Config
from rag.document_loader import list_ingest_files, process_single_file
from rag.vector_store import add_documents_to_store


def main() -> int:
    if len(sys.argv) > 1:
        paths = [Path(p) for p in sys.argv[1:]]
    else:
        paths = list_ingest_files()

    all_chunks = []
    for path in paths:
        if not path.exists():
            print(f"[WARN] file not found: {path}")
            continue
        chunks = process_single_file(path)
        all_chunks.extend(chunks)

    if not all_chunks:
        print("[FAIL] no document chunks to ingest")
        print(f"       put policy docs under: {Config.INGEST_DOCUMENT_DIR}")
        return 1

    return 0 if add_documents_to_store(all_chunks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
