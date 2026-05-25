"""RAG 知识库问答系统 - 向量存储（ChromaDB，多会话隔离）"""

import os
import shutil

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from app.config import CHROMA_PERSIST_DIR

HF_CACHE = os.path.join(os.path.dirname(CHROMA_PERSIST_DIR), ".model_cache")
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

_embeddings_instance = None


def _get_embeddings():
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            cache_folder=HF_CACHE,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings_instance


def _get_vector_store(collection_name: str):
    return Chroma(
        collection_name=collection_name,
        embedding_function=_get_embeddings(),
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def add_documents(collection_name: str, documents: list[Document]) -> int:
    vs = _get_vector_store(collection_name)
    vs.add_documents(documents)
    from app.keyword_search import mark_dirty
    mark_dirty(collection_name)
    return len(documents)


def similarity_search(collection_name: str, query: str, k: int = 4) -> list[tuple[str, float, str]]:
    vs = _get_vector_store(collection_name)
    results = vs.similarity_search_with_relevance_scores(query, k=k)
    return [
        (doc.page_content, score, doc.metadata.get("source", "unknown"))
        for doc, score in results
    ]


def get_document_count(collection_name: str) -> int:
    try:
        vs = _get_vector_store(collection_name)
        return vs._collection.count()
    except Exception:
        return 0


def delete_documents_by_filter(collection_name: str, metadata_filter: dict):
    """按元数据过滤删除文档块"""
    try:
        vs = _get_vector_store(collection_name)
        vs._collection.delete(where=metadata_filter)
        from app.keyword_search import mark_dirty
        mark_dirty(collection_name)
    except Exception:
        pass


def delete_collection(collection_name: str):
    """删除整个 collection"""
    try:
        vs = _get_vector_store(collection_name)
        vs.delete_collection()
        from app.keyword_search import mark_dirty
        # 清除 BM25 缓存
        from app.keyword_search import _bm25_indices, _bm25_corpus, _dirty
        _bm25_indices.pop(collection_name, None)
        _bm25_corpus.pop(collection_name, None)
        _dirty.discard(collection_name)
    except Exception:
        pass


def get_all_chunks(collection_name: str) -> list[tuple[str, float, str]]:
    """获取 collection 中所有文档块，用于构建 BM25 索引。"""
    try:
        vs = _get_vector_store(collection_name)
        data = vs._collection.get(include=["documents", "metadatas"])
        results = []
        if data["ids"]:
            for i, doc_id in enumerate(data["ids"]):
                content = data["documents"][i] if data["documents"] else ""
                source = (data["metadatas"][i] or {}).get("source", "unknown") if data["metadatas"] else "unknown"
                results.append((content, 0.0, source))
        return results
    except Exception:
        return []
