"""Task 2 - Store in Qdrant (HNSW + payload filters), search(), manual eval, bonus threshold.

Start Qdrant first:
    docker run -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant

Usage:
    python src/store_search.py index
    python src/store_search.py search "how to reset password" --top-k 3
    python src/store_search.py search "refund policy" --doc-type pdf --threshold 0.35
    python src/store_search.py eval          # 10 queries -> Y/N table in data/relevance_table.md
"""
import argparse, json, uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from embed_corpus import DATA, MODEL_NAME, load_chunks

COLLECTION = "semantic_docs"
client = QdrantClient(url="http://localhost:6333")
_model = None

# >>> Replace with 10 queries that match YOUR documents <<<
TEST_QUERIES = [
    "query 1", "query 2", "query 3", "query 4", "query 5",
    "query 6", "query 7", "query 8", "query 9", "query 10",
]
FILTER_TEST = ("your query here", "pdf")  # (query, doc_type) for the filter test


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME.split("/")[-1])
    return _model


def embed_query(q):
    return get_model().encode(q, normalize_embeddings=True).tolist()


# ---------- indexing ----------
def index():
    chunks = load_chunks()
    vectors = np.load(DATA / "embeddings.npy")
    ids = json.loads((DATA / "embedding_ids.json").read_text())
    assert len(chunks) == len(vectors) == len(ids), "chunks / vectors mismatch"

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=vectors.shape[1],
                                           distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),   # HNSW index
    )
    # payload indexes make filtered search fast
    client.create_payload_index(COLLECTION, "doc_type", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION, "source", models.PayloadSchemaType.KEYWORD)

    points = []
    for c, v in zip(chunks, vectors):
        payload = {k: c.get(k) for k in ("source", "page", "doc_type", "text", "chunk_index")}
        payload["chunk_id"] = c["id"]
        # stable point id => re-indexing upserts instead of duplicating
        points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["id"])),
                                         vector=v.tolist(), payload=payload))
    for i in range(0, len(points), 256):
        client.upsert(COLLECTION, points=points[i:i + 256])

    n = client.count(COLLECTION, exact=True).count
    print(f"stored {n} points (chunks={len(chunks)}) -> {'OK' if n == len(chunks) else 'MISMATCH'}")


# ---------- search ----------
def search(query, top_k=5, filters=None, score_threshold=None, show=True):
    """filters: dict like {"doc_type": "pdf", "source": "handbook.pdf"}
    score_threshold (bonus): results with cosine score below it are dropped."""
    qfilter = None
    if filters:
        qfilter = models.Filter(must=[
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in filters.items()])
    res = client.query_points(
        COLLECTION, query=embed_query(query), limit=top_k, query_filter=qfilter,
        score_threshold=score_threshold,
        search_params=models.SearchParams(hnsw_ef=128),
        with_payload=True).points

    if show:
        print(f"\nQuery: {query!r} | filters={filters} | threshold={score_threshold}")
        if not res:
            print("  (no results above threshold)")
        for rank, p in enumerate(res, 1):
            pl = p.payload
            snippet = " ".join(pl["text"].split())[:200]
            print(f"  {rank}. {pl['source']} | page {pl['page']} | score {p.score:.3f}\n"
                  f"     {snippet}...")
    return res


# ---------- manual relevance eval ----------
def evaluate():
    rows = []
    for q in TEST_QUERIES:
        res = search(q, top_k=3)
        ans = input("Is the right document in the top 3? (y/n): ").strip().lower()
        rows.append((q, "Y" if ans.startswith("y") else "N",
                     res[0].score if res else 0.0))
    q, dt = FILTER_TEST
    print("\n--- doc_type filter test ---")
    search(q, top_k=3, filters={"doc_type": dt})

    lines = ["| Query | Best result relevant (Y/N) |", "|---|---|"]
    lines += [f"| {q} | {a} |" for q, a, _ in rows]
    worst = sorted([r for r in rows if r[1] == "N"] or rows, key=lambda r: r[2])[:3]
    lines += ["", "## 3 worst queries & improvement ideas"]
    lines += [f"- {q} (top score {s:.2f}): <your idea: hybrid BM25, query rewriting, "
              f"smaller chunks, better model, reranker...>" for q, _, s in worst]
    out = "\n".join(lines)
    (DATA / "relevance_table.md").write_text(out, encoding="utf-8")
    print("\n" + out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    sub.add_parser("eval")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--top-k", type=int, default=5)
    s.add_argument("--doc-type")
    s.add_argument("--threshold", type=float)
    a = ap.parse_args()

    if a.cmd == "index":
        index()
    elif a.cmd == "eval":
        evaluate()
    else:
        search(a.query, a.top_k, {"doc_type": a.doc_type} if a.doc_type else None, a.threshold)
