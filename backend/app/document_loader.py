"""RAG 知识库问答系统 - 文档加载"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from app.config import SUPPORTED_EXTENSIONS

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB


def load_document(file_path: str | Path) -> list[Document]:
    """
    根据文件扩展名加载文档

    Args:
        file_path: 文档路径

    Returns:
        文档列表（Document 对象）

    Raises:
        ValueError: 不支持的文件格式
    """
    file_path = Path(file_path)

    # 文件大小检查
    file_size = file_path.stat().st_size
    if file_size > MAX_FILE_SIZE:
        raise ValueError(
            f"文件过大（{file_size / 1024 / 1024:.1f}MB），"
            f"当前限制 {MAX_FILE_SIZE / 1024 / 1024:.0f}MB。大文件请先拆分。"
        )

    ext = file_path.suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(str(file_path))
        documents = loader.load_and_split()  # 逐页加载，避免 OOM
        for doc in documents:
            doc.metadata["source"] = file_path.name
            doc.metadata["type"] = "pdf"

    elif ext in (".txt", ".md"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = file_path.name
            doc.metadata["type"] = ext.lstrip(".")

    else:
        raise ValueError(f"不支持的文件格式: {ext}，支持: {', '.join(SUPPORTED_EXTENSIONS)}")

    return documents


def is_supported_file(filename: str) -> bool:
    """检查文件是否支持"""
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS
