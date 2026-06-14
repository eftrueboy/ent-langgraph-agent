import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader, Docx2txtLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Config

logger = logging.getLogger(__name__)

INGEST_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}
SKIP_FILENAMES = frozenset({"readme.md"})


def get_ingest_root() -> Path:
    """参与向量入库的根目录（默认 data/documents/enterprise）。"""
    return Config.INGEST_DOCUMENT_DIR


def list_ingest_files(root: Path | None = None) -> list[Path]:
    """
    枚举将参与 ingest 的文件（递归 enterprise/，不扫描 _dev 等兄弟目录）。
    """
    root = root or get_ingest_root()
    if not root.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in INGEST_EXTENSIONS:
            continue
        if path.name.lower() in SKIP_FILENAMES:
            continue
        files.append(path)
    return files


def get_text_splitter():
    """获取统一的文档切分器"""
    return RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=120,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]
    )


def process_single_file(file_path: Path):
    """处理单个上传的文件并返回 chunks"""
    file_ext = file_path.suffix.lower()
    documents = []

    try:
        if file_ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents = loader.load()
        elif file_ext in [".docx", ".doc"]:
            loader = Docx2txtLoader(str(file_path))
            documents = loader.load()
        elif file_ext in [".txt", ".md"]:
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                documents = loader.load()
            except UnicodeDecodeError:
                logger.debug(
                    "document_loader_encoding_fallback",
                    extra={"file": file_path.name, "from_encoding": "utf-8", "to_encoding": "gbk"},
                )
                loader = TextLoader(str(file_path), encoding="gbk")
                documents = loader.load()
        else:
            logger.warning(
                "document_loader_unsupported_format",
                extra={"file": file_path.name, "extension": file_ext},
            )
            return []

        if not documents:
            logger.debug(
                "document_loader_empty_file",
                extra={"file": file_path.name},
            )
            return []

        text_splitter = get_text_splitter()
        chunks = text_splitter.split_documents(documents)

        try:
            rel = file_path.relative_to(get_ingest_root())
            source_label = str(rel).replace("\\", "/")
        except ValueError:
            source_label = file_path.name
        for chunk in chunks:
            chunk.metadata["source"] = source_label

        logger.debug(
            "document_loader_chunked",
            extra={
                "file": file_path.name,
                "extension": file_ext,
                "pages": len(documents),
                "chunks": len(chunks),
            },
        )
        return chunks

    except (OSError, IOError, ValueError, KeyError) as exc:
        logger.warning(
            "document_loader_process_failed",
            extra={
                "file": file_path.name,
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            },
        )
        return []


def load_and_split_documents():
    """全量加载 enterprise 制度文档目录。"""
    files = list_ingest_files()
    all_chunks = []
    for file in files:
        chunks = process_single_file(file)
        all_chunks.extend(chunks)

    logger.info(
        "document_loader_batch_complete",
        extra={
            "root": str(get_ingest_root()),
            "file_count": len(files),
            "total_chunks": len(all_chunks),
        },
    )
    return all_chunks
