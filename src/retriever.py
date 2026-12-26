import re
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

_MODEL_CACHE: dict[str, SentenceTransformer] = {}
_BM25_CACHE: dict[tuple[str, str, int], tuple[list[str], BM25Okapi]] = {}

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _get_model(model_name: str) -> SentenceTransformer:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def _get_bm25_index(
    collection: Any,
    chroma_path: str,
    collection_name: str,
    total_docs: int,
) -> tuple[list[str], BM25Okapi]:
    cache_key = (chroma_path, collection_name, total_docs)
    cached = _BM25_CACHE.get(cache_key)
    if cached is not None:
        return cached

    raw = collection.get(include=["documents"])
    ids = raw["ids"]
    docs = raw["documents"]
    tokenized_corpus = [_tokenize(doc or "") for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)

    _BM25_CACHE[cache_key] = (ids, bm25)
    return ids, bm25


def query_based_retrieval(
    query: str,
    top_k: int = 3,
    model_name: str = "BAAI/bge-base-en-v1.5",
    chroma_path: str = "./chromadb",
    collection_name: str = "Documents",
    rrf_k: int = 60,
    candidate_multiplier: int = 3,
) -> list[dict]:
    chroma = chromadb.PersistentClient(path=chroma_path)
    collection = chroma.get_or_create_collection(name=collection_name)

    total_docs = collection.count()
    if total_docs == 0:
        print("No PDFs Loaded in the memory")
        return []

    candidate_k = min(total_docs, max(top_k * candidate_multiplier, 15))

    # 1. Dense leg (ChromaDB + BGE)
    model = _get_model(model_name)
    query_embedding = model.encode(
        BGE_QUERY_PREFIX + query,
        normalize_embeddings=True,
    ).tolist()

    dense_result = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    dense_ids = dense_result["ids"][0]
    dense_docs = dense_result["documents"][0]
    dense_metas = dense_result["metadatas"][0]
    dense_dists = dense_result["distances"][0]

    records: dict[str, dict[str, Any]] = {}
    rrf_scores: dict[str, float] = {}
    dense_distance_map: dict[str, float] = {}

    for rank, (doc_id, doc, meta, dist) in enumerate(
        zip(dense_ids, dense_docs, dense_metas, dense_dists), start=1
    ):
        meta = meta or {}
        records[doc_id] = {
            "text": doc,
            "source": meta.get("source"),
            "page": meta.get("page"),
            "distance": dist,
            "id": doc_id,
        }
        dense_distance_map[doc_id] = dist
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    # 2. Sparse leg (BM25)
    corpus_ids, bm25 = _get_bm25_index(
        collection=collection,
        chroma_path=chroma_path,
        collection_name=collection_name,
        total_docs=total_docs,
    )
    query_tokens = _tokenize(query)
    if query_tokens:
        bm25_scores = bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(corpus_ids)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:candidate_k]

        # Fetch metadata/text only for BM25 hits not already seen in dense results
        missing_ids = [corpus_ids[i] for i in ranked_indices if corpus_ids[i] not in records]
        if missing_ids:
            missing_raw = collection.get(ids=missing_ids, include=["documents", "metadatas"])
            for doc_id, doc, meta in zip(
                missing_raw["ids"],
                missing_raw["documents"],
                missing_raw["metadatas"],
            ):
                meta = meta or {}
                records[doc_id] = {
                    "text": doc,
                    "source": meta.get("source"),
                    "page": meta.get("page"),
                    "distance": None,
                    "id": doc_id,
                }

        for rank, idx in enumerate(ranked_indices, start=1):
            doc_id = corpus_ids[idx]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    # 3. Fuse and rank
    ranked_ids = sorted(
        rrf_scores.keys(),
        key=lambda doc_id: rrf_scores[doc_id],
        reverse=True,
    )[:top_k]

    hits: list[dict] = []
    for doc_id in ranked_ids:
        item = dict(records[doc_id])
        item["rrf_score"] = round(rrf_scores[doc_id], 6)
        if item["distance"] is None:
            # Fallback pseudo-distance so downstream code expecting a float never breaks
            item["distance"] = round(1.0 / (1.0 + rrf_scores[doc_id]), 6)
        hits.append(item)

    return hits