"""Task 1 - Embed the corpus (batches of 64, progress bar, disk cache, retries, verification).

Input : data/chunks.jsonl  (one JSON per line: id, text, source, page, doc_type, ...)
Output: data/embeddings.npy, data/embedding_ids.json, data/failed_batches.jsonl, data/embed_report.json

Provider: EMBED_PROVIDER=local  (sentence-transformers, free)   <- default
          EMBED_PROVIDER=openai (text-embedding-3-small, needs OPENAI_API_KEY)
"""
import hashlib, json, os, sqlite3, time
from pathlib import Path

import numpy as np
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DATA = Path("data")
CHUNKS_FILE = DATA / "chunks.jsonl"
CACHE_DB = DATA / "embedding_cache.sqlite"
FAILED_LOG = DATA / "failed_batches.jsonl"
BATCH_SIZE = 64
MAX_RETRIES = 3

PROVIDER = os.getenv("EMBED_PROVIDER", "local")
if PROVIDER == "openai":
    MODEL_NAME, PRICE_PER_1M_TOKENS = "text-embedding-3-small", 0.02
else:
    MODEL_NAME, PRICE_PER_1M_TOKENS = "sentence-transformers/all-MiniLM-L6-v2", 0.0

_model = None
_client = None


def load_chunks(path=CHUNKS_FILE):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cache_key(text):
    # key depends on model + text, so changed text or model => recompute
    return hashlib.sha256(f"{MODEL_NAME}||{text}".encode("utf-8")).hexdigest()


# ---------- cache (sqlite) ----------
def open_cache():
    DATA.mkdir(exist_ok=True)
    con = sqlite3.connect(CACHE_DB)
    con.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v BLOB)")
    return con


def cache_get(con, keys):
    out = {}
    for i in range(0, len(keys), 500):
        part = keys[i:i + 500]
        q = ",".join("?" * len(part))
        for k, v in con.execute(f"SELECT k, v FROM cache WHERE k IN ({q})", part):
            out[k] = np.frombuffer(v, dtype=np.float32)
    return out


def cache_put(con, items):
    con.executemany("INSERT OR REPLACE INTO cache VALUES (?, ?)",
                    [(k, v.astype(np.float32).tobytes()) for k, v in items])
    con.commit()


# ---------- embedding backends ----------
def embed_batch(texts):
    """Returns (np.ndarray [n, dim] L2-normalised, tokens_used)."""
    global _model, _client
    if PROVIDER == "openai":
        from openai import OpenAI
        _client = _client or OpenAI()
        r = _client.embeddings.create(model=MODEL_NAME, input=texts)
        vecs = np.array([d.embedding for d in r.data], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs, r.usage.total_tokens
    from sentence_transformers import SentenceTransformer
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME.split("/")[-1])
    vecs = _model.encode(texts, batch_size=len(texts), normalize_embeddings=True,
                         show_progress_bar=False)
    tokens = sum(len(t.split()) for t in texts)  # rough, local = free
    return np.asarray(vecs, dtype=np.float32), tokens


def embed_with_retry(texts, batch_no):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return embed_batch(texts)
        except Exception as e:
            wait = 2 ** attempt
            print(f"\n[batch {batch_no}] attempt {attempt}/{MAX_RETRIES} failed: {e!r}")
            if attempt == MAX_RETRIES:
                with open(FAILED_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"batch": batch_no, "error": repr(e),
                                        "n_texts": len(texts),
                                        "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
                return None, 0
            time.sleep(wait)


# ---------- main ----------
def embed_corpus():
    chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    keys = [cache_key(t) for t in texts]
    con = open_cache()

    cached = cache_get(con, keys)
    hits = sum(1 for k in keys if k in cached)
    todo = [i for i, k in enumerate(keys) if k not in cached]

    t0 = time.time()
    total_tokens = 0
    batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    for b_no, idxs in enumerate(tqdm(batches, desc="Embedding batches", unit="batch")):
        vecs, tokens = embed_with_retry([texts[i] for i in idxs], b_no)
        if vecs is None:
            continue  # logged in failed_batches.jsonl; rerun will pick it up (not cached)
        total_tokens += tokens
        items = [(keys[i], v) for i, v in zip(idxs, vecs)]
        cache_put(con, items)
        for k, v in items:
            cached[k] = v
    elapsed = time.time() - t0
    cost = total_tokens / 1_000_000 * PRICE_PER_1M_TOKENS

    # ---- verification ----
    missing = [i for i, k in enumerate(keys) if k not in cached]
    if missing:
        raise SystemExit(f"FAILED: {len(missing)} chunks have no vector (see {FAILED_LOG}). "
                         "Rerun to retry only those.")
    matrix = np.stack([cached[k] for k in keys])
    assert matrix.shape[0] == len(chunks), "vector count != chunk count"
    np.save(DATA / "embeddings.npy", matrix)
    (DATA / "embedding_ids.json").write_text(json.dumps([c["id"] for c in chunks]))

    report = {"chunks": len(chunks), "dim": int(matrix.shape[1]), "model": MODEL_NAME,
              "embedded_now": len(todo), "cache_hits": hits,
              "seconds": round(elapsed, 1), "tokens": total_tokens, "cost_usd": round(cost, 6)}
    (DATA / "embed_report.json").write_text(json.dumps(report, indent=2))

    print(f"{len(chunks)} chunks embedded in {elapsed:.0f} s | cache hits on rerun: {hits}")
    print(f"model={MODEL_NAME} dim={matrix.shape[1]} tokens={total_tokens} cost=${cost:.4f}")
    print(f"verification OK: {matrix.shape[0]} vectors == {len(chunks)} chunks")


if __name__ == "__main__":
    embed_corpus()
