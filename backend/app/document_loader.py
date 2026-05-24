"""RAG 知识库问答系统 - 文档加载"""

from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

from app.config import SUPPORTED_EXTENSIONS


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
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()
        # 为每个文档添加元数据
        for doc in documents:
            doc.metadata["source"] = file_path.name
            doc.metadata["type"] = "pdf"
            doc.metadata["page"] = doc.metadata.get("page", 0)

    elif ext == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = file_path.name
            doc.metadata["type"] = "txt"

    elif ext == ".md":
        loader = UnstructuredMarkdownLoader(str(file_path))
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = file_path.name
            doc.metadata["type"] = "md"

    else:
        raise ValueError(f"不支持的文件格式: {ext}，支持: {', '.join(SUPPORTED_EXTENSIONS)}")

    return documents


def is_supported_file(filename: str) -> bool:
    """检查文件是否支持"""
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS
