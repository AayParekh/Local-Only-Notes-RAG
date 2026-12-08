"""rerank.py - cross-encoder re-ranking of the fused candidates (spec §5.5).

search.search() calls rerank() between fusion and the top_k cut when `rerank_on` is true. The bi-encoder
(dense) and BM25 pick `k_candidates` chunks cheaply; the cross-encoder reads question and chunk together,
scores each pair, and the best `k_final` of them are what generation sends.

First use needs a one-time download of the model (HF_HUB_OFFLINE off), about the size of bge-base or larger.
The model runs on the same MPS device as the embedder, so close heavy apps before `--answers`.
"""
from journal_rag.config import RERANK_MODEL

MAX_LENGTH = 512   # spec: truncate (question, chunk) pairs to 512 tokens
BATCH = 16         # small batches keep memory down next to the 6 GB answer model

_model = None
# KB:GOTCHA scores are cached by (question, chunk row) so evaluate's two searches per question rerank once;
# like search's BM25 cache this is valid only while one `chunks` DataFrame is in use (one process = one run).
_scores = {}


def load_reranker():
    global _model
    if _model is None:
        # imported here so nothing heavy loads when rerank_on is false
        from sentence_transformers import CrossEncoder
        # KB:GOTCHA device is hard-coded to MPS like embed.py; on MPS errors set PYTORCH_ENABLE_MPS_FALLBACK=1.
        _model = CrossEncoder(RERANK_MODEL, device="mps", max_length=MAX_LENGTH)
        print(f"loaded {RERANK_MODEL}, max_length = {MAX_LENGTH}")
    return _model


# KB:DECISION (§5.5) pairs use embed_text (title + text), the same string the embedder and BM25 saw. Untested against
# text alone; the title usually names the topic, which a short chunk may not.
def rerank(question, ranked, chunks, cfg):
    """Re-order fused (chunk row, score) pairs by cross-encoder score, best first. Only the first
    `k_candidates` are scored; the returned scores are cross-encoder scores, not cosine or RRF."""
    cand = [i for i, _ in ranked[:cfg["k_candidates"]]]
    todo = [i for i in cand if (question, i) not in _scores]
    if todo:
        pairs = [(question, chunks.at[i, "embed_text"]) for i in todo]
        scores = load_reranker().predict(pairs, batch_size=BATCH, show_progress_bar=False)
        for i, s in zip(todo, scores):
            _scores[(question, i)] = float(s)
    return sorted(((i, _scores[(question, i)]) for i in cand), key=lambda x: -x[1])
