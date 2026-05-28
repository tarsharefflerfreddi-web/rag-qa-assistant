"""BM25 关键词检索 + RRF 混合融合"""

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from app.vector_store import similarity_search, get_all_chunks

# ── 每 collection 一个 BM25 索引（内存） ──
_bm25_indices: dict[str, BM25Okapi] = {}
_bm25_corpus: dict[str, list[tuple[str, float, str]]] = {}
_dirty: set[str] = set()  # 需要重建的 collection


# ── 分词 ──

_CJK_RE = re.compile(r"([一-鿿㐀-䶿豈-﫿])")

_TOKENIZE_RE = re.compile(r"[A-Za-z0-9._\-+]+|[一-鿿㐀-䶿豈-﫿]|[^\s]")


def _tokenize(text: str) -> list[str]:
    """中英文混合分词：CJK 字符单独成 token，英文按词边界切分。"""
    return _TOKENIZE_RE.findall(text.lower())


# ── BM25 索引管理 ──

def _build_bm25(collection_name: str):
    """从 ChromaDB 读取所有文档块，构建 BM25 索引。"""
    chunks = get_all_chunks(collection_name)
    if not chunks:
        _bm25_indices.pop(collection_name, None)
        _bm25_corpus.pop(collection_name, None)
        _dirty.discard(collection_name)
        return

    corpus = [(content, score, source) for content, score, source in chunks]
    tokenized = [_tokenize(c[0]) for c in corpus]
    _bm25_indices[collection_name] = BM25Okapi(tokenized)
    _bm25_corpus[collection_name] = corpus
    _dirty.discard(collection_name)


def mark_dirty(collection_name: str):
    """标记 collection 的 BM25 索引需要重建。"""
    _dirty.add(collection_name)


def force_rebuild(collection_name: str):
    """强制立即重建 BM25 索引（全量重索引时调用）。"""
    _dirty.add(collection_name)
    _build_bm25(collection_name)


def _ensure_index(collection_name: str):
    """确保 BM25 索引存在且未过期。"""
    if collection_name in _dirty or collection_name not in _bm25_indices:
        _build_bm25(collection_name)


# ── 关键词检索 ──

def keyword_search(collection_name: str, query: str, k: int = 4) -> list[tuple[str, float, str]]:
    """BM25 关键词检索，返回格式与 similarity_search 一致。"""
    _ensure_index(collection_name)

    bm25 = _bm25_indices.get(collection_name)
    corpus = _bm25_corpus.get(collection_name)
    if not bm25 or not corpus:
        return []

    tokens = _tokenize(query)
    scores = bm25.get_scores(tokens)
    indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    results: list[tuple[str, float, str]] = []
    for idx, raw_score in indexed[:k]:
        content, _, source = corpus[idx]
        # BM25 分数归一化到 0-1（近似）
        norm_score = min(raw_score / max(1.0, max(scores)), 1.0)
        results.append((content, round(norm_score, 3), source))
    return results


# ── RRF 融合 ──

def _rrf_fusion(
    vec_results: list[tuple[str, float, str]],
    kw_results: list[tuple[str, float, str]],
    k_rrf: int = 60,
) -> list[tuple[str, float, str]]:
    """Reciprocal Rank Fusion：合并向量检索和关键词检索的结果。"""
    rrf_scores: dict[int, float] = {}  # key = hash(content + source), value = RRF score
    chunk_map: dict[int, tuple[str, float, str]] = {}

    def _add(ranked_list: Sequence[tuple[str, float, str]]):
        for rank, (content, score, source) in enumerate(ranked_list, 1):
            key = hash(content[:100] + source)
            rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (k_rrf + rank)
            if key not in chunk_map:
                chunk_map[key] = (content, score, source)

    _add(vec_results)
    _add(kw_results)

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [
        (*chunk_map[key][:2], chunk_map[key][2])
        for key, _ in merged
    ]


# ── 混合检索（对外统一入口） ──

def hybrid_search(collection_name: str, query: str, k: int = 4) -> list[tuple[str, float, str]]:
    """混合检索：向量 + BM25 → RRF 融合。"""
    vec_results = similarity_search(collection_name, query, k=k)
    kw_results = keyword_search(collection_name, query, k=k)

    if not kw_results:
        return vec_results
    if not vec_results:
        return kw_results

    merged = _rrf_fusion(vec_results, kw_results)
    return merged[:k]
