"""RAG 知识库问答系统 - 向量存储（Chroma）"""

import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from app.config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL

COLLECTION_NAME = "rag_knowledge_base"

# 模型缓存路径（首次下载后复用）
HF_CACHE = os.path.join(os.path.dirname(CHROMA_PERSIST_DIR), ".model_cache")


def _get_embeddings():
    """获取本地 BGE 中文 Embedding 模型"""
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        cache_folder=HF_CACHE,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _get_vector_store(embeddings=None):
    if embeddings is None:
        embeddings = _get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def add_documents(documents: list[Document]) -> int:
    vector_store = _get_vector_store()
    vector_store.add_documents(documents)
    return len(documents)


def similarity_search(query: str, k: int = 4) -> list[tuple[str, float, str]]:
    vector_store = _get_vector_store()
    results = vector_store.similarity_search_with_relevance_scores(query, k=k)
    return [
        (doc.page_content, score, doc.metadata.get("source", "unknown"))
        for doc, score in results
    ]


def get_document_count() -> int:
    try:
        vector_store = _get_vector_store()
        return vector_store._collection.count()
    except Exception:
        return 0


def clear_all() -> None:
    import shutil
    vector_store = _get_vector_store()
    try:
        vector_store.delete_collection()
    except Exception:
        pass
    if CHROMA_PERSIST_DIR.exists():
        shutil.rmtree(str(CHROMA_PERSIST_DIR))
        CHROMA_PERSIST_DIR.mkdir(exist_ok=True)
