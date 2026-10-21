import hashlib
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from journal_rag.config import chunks_path, load_config

BGE_QUERY = "Represent this sentence for searching relevant passages: "

# Per-model rules: text to put in front of questions and documents. MiniLM doesnt need any prefix, but BGE does.
# The query prefix is used when embedding questions, the doc prefix is used when embedding documents.
# KB:TODO (§5.3) nomic is not here yet: needs "search_document: " / "search_query: ", trust_remote_code=True, likely an extra package.
# KB:GOTCHA a new model also needs a one-time download (HF_HUB_OFFLINE off) and, for MiniLM-class models, ~200-token chunks (256-token limit).
PREFIXES = {
    "BAAI/bge-small-en-v1.5": {"query": BGE_QUERY, "doc": ""},
    "BAAI/bge-base-en-v1.5": {"query": BGE_QUERY, "doc": ""},
    "sentence-transformers/all-MiniLM-L6-v2": {"query": "", "doc": ""},
}

# Loads the model onto the GPU on Mac. Returns the model object and the number of max tokens. 
def load_model(cfg):
    name = cfg["embed_model"]
    assert name in PREFIXES, f"add {name} to PREFIXES first"
    # KB:GOTCHA device is hard-coded to Apple's MPS (spec target hardware). On MPS errors set PYTORCH_ENABLE_MPS_FALLBACK=1 (§9).
    model = SentenceTransformer(name, device="mps")
    print(f"loaded {name}, max_seq_length = {model.max_seq_length}")
    return model

# Any change in the notes database will force a re-embedding, because the cache key depends on the model name and the texts.
# KB:SPEC (§5.3) cache file = embeddings_<model>_<hash of model name + all embed_text>.npy
def cache_key(model_name, texts):
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:12]

# Prepend the model-specific prefix to each document text, then embed them in batches. Returns a 2D array of vectors.
def embed_documents(model, model_name, texts, batch_size=32): # 32 chunks at a time, to avoid running out of GPU memory.
    prefix = PREFIXES[model_name]["doc"]
    vecs = model.encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return vecs.astype(np.float32)

# Embed the query text, with the model-specific prefix. Returns a 1D vector.
def embed_query(model, text, model_name):
    prefix = PREFIXES[model_name]["query"]
    return model.encode([prefix + text], normalize_embeddings=True)[0].astype(np.float32)

# Load the chunks, load the model, and embed the chunks if they are not already cached. 
# Returns the chunks DataFrame and the 2D array of vectors.
def load_or_build(cfg, model=None):
    chunks = pd.read_parquet(chunks_path(cfg))
    texts = chunks["embed_text"].tolist()
    name = cfg["embed_model"]
    slug = name.split("/")[-1]
    path = cfg["cache_dir"] / f"embeddings_{slug}_{cache_key(name, texts)}.npy"

    if path.exists():
        vecs = np.load(path)
        print(f"cache hit: {path.name}")
    else:
        print(f"cache miss, embedding {len(texts)} chunks...")
        cfg["cache_dir"].mkdir(parents=True, exist_ok=True)
        model = model or load_model(cfg)
        assert chunks["n_tokens"].max() <= model.max_seq_length, "chunk longer than model limit"
        t0 = time.perf_counter()
        vecs = embed_documents(model, name, texts)
        print(f"embedded in {time.perf_counter() - t0:.0f}s")
        np.save(path, vecs)

    assert vecs.shape[0] == len(chunks), "vectors and chunks out of sync"
    return chunks, vecs


# Load the model, chunks and vectors in one go. Used by every entry point that has to embed questions.
# KB:GOTCHA main() below calls load_or_build without a model on purpose, so a cache hit never loads the model.
def load_index(cfg):
    model = load_model(cfg)
    chunks, vecs = load_or_build(cfg, model)
    return model, chunks, vecs


# Stats about the vectors, including shape, dtype, size in MB, and min/max norms. 
# The shape should be # of chunks x embedding dimension.
# The norms should be 1.0 because we normalized the vectors.
def main():
    cfg = load_config()
    chunks, vecs = load_or_build(cfg)
    print(f"vectors: shape {vecs.shape}, dtype {vecs.dtype}, {vecs.nbytes / 1e6:.1f} MB")
    norms = np.linalg.norm(vecs, axis=1)
    print(f"norm min/max: {norms.min():.3f} / {norms.max():.3f}  (should both be 1.000)")


if __name__ == "__main__":
    main()