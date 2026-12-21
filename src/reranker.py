"""Reorder the hybrid shortlist by scoring each distinct query and passage pair."""
import math

from sentence_transformers import CrossEncoder
from .hybrid import select_excerpt

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def load_reranker(device=None):
    return CrossEncoder(RERANK_MODEL, revision=RERANK_REVISION, device=device,
                        max_length=512)


def rerank(query, candidates, model, limit=5, batch_size=8):
    """Use the highest scoring passage per blog. Break ties by RRF order."""
    if not query.strip() or limit < 1 or batch_size < 1:
        raise ValueError("Provide a query and positive limit and batch size")
    if not candidates:
        return []
    passages = {}
    for row in candidates:
        if not row["evidence"]:
            raise ValueError("Missing passage evidence")
        for hit in row["evidence"].values():
            passages[hit["chunk_id"]] = hit
    # Score actual passage text, not the short excerpt shown to the user.
    pairs = [(query, hit["text"]) for hit in passages.values()]
    predictions = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    scores = {cid: float(score) for cid, score in zip(passages, predictions, strict=True)}
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid relevance score")
    ranked = []
    for position, row in enumerate(candidates, 1):
        best = max(row["evidence"].values(), key=lambda h: scores[h["chunk_id"]])
        ranked.append(dict(row, hybrid_rank=position, score=scores[best["chunk_id"]],
                           excerpt=select_excerpt(query, {"best": best})))
    return sorted(ranked, key=lambda item: -item["score"])[:limit]
