"""RAG 知识库问答系统 - 文本切分"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


# 全局 text splitter 实例
_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=["\n\n", "\n", "。", ".", " ", ""],
)


def split_documents(documents: list[Document]) -> list[Document]:
    """
    将文档切分为指定大小的块

    Args:
        documents: 原始文档列表

    Returns:
        切分后的文档块列表
    """
    chunks = _text_splitter.split_documents(documents)

    # 为每个块添加序号元数据
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    return chunks


def get_chunk_stats(chunks: list[Document]) -> dict:
    """获取切分统计信息"""
    return {
        "total_chunks": len(chunks),
        "avg_chunk_size": sum(len(c.page_content) for c in chunks) / max(len(chunks), 1),
    }
