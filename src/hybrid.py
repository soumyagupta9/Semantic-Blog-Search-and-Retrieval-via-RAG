"""Retrieve passages and combine blog rankings with reciprocal rank fusion."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import faiss
from sentence_transformers import SentenceTransformer


def one_per_blog(hits):
    best = {}
    for hit in hits:
        best.setdefault(hit["url"], hit)
    return list(best.values())


def fuse(semantic, keyword, k=60):
    if k < 0:
        raise ValueError("k must be nonnegative")
    combined = {}
    for name, hits in (("semantic", semantic), ("keyword", keyword)):
        for rank, hit in enumerate(one_per_blog(hits), 1):
            row = combined.setdefault(hit["url"], dict(
                url=hit["url"], title=hit["title"], rrf=0.0,
                semantic=None, keyword=None, evidence={}))
            row[name] = rank
            row["rrf"] += 1 / (k + rank)
            row["evidence"][name] = hit
    return sorted(combined.values(), key=lambda r: (-r["rrf"], r["url"]))


_STOP = set("a an the and of or to is in on how what why for by can do i does with are".split())


def select_excerpt(query, evidence):
    """Return a contiguous source span. Prefer windows covering more query words."""
    terms = set(re.findall(r"\w+", query.casefold())) - _STOP
    best = None
    seen = set()
    for hit in evidence.values():
        cid = hit["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        text = hit["text"]
        words = list(re.finditer(r"\S+", text))
        for i, word in enumerate(words):
            # Prefer sentence boundaries but also handle unpunctuated passages.
            start = word.start()
            boundary = (word.group()[0].isupper() if i == 0 else
                        words[i-1].group().endswith((".", "?", "!")))
            for j in range(i, min(i + 55, len(words))):
                end = words[j].end()
                if end - start > 380:
                    break
                complete = words[j].group().endswith((".", "?", "!"))
                if not complete and j + 1 < min(i + 55, len(words)) and words[j+1].end() - start <= 380:
                    continue
                span = text[start:end]
                matches = terms.intersection(re.findall(r"\w+", span.casefold()))
                score = (len(matches), boundary and complete, boundary, min(30, j-i+1), -i)
                if best is None or score > best[0]:
                    best = score, dict(text=span, chunk_id=cid, start=start, end=end)
    if best:
        return best[1]
    hit = next(iter(evidence.values()))
    span = hit["text"][:380]
    return dict(text=span, chunk_id=hit["chunk_id"], start=0, end=len(span))


def verify_files(paths):
    report = json.loads(paths["index_metadata.json"].read_bytes())
    if (not report["complete"] or report["model"] != "sentence-transformers/all-MiniLM-L6-v2"
            or not report["normalized"] or report["dimensions"] != 384):
        raise ValueError("Expected complete MiniLM indexes from notebook 02")
    for name in ("blogs.db", "faiss.index", "bm25.db"):
        expected = report["db_sha256"] if name == "blogs.db" else report["files"][name]
        digest = hashlib.sha256()
        with paths[name].open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Wrong version of {name}. Attach the matching saved outputs.")
    return report


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


class HybridSearch:
    def __init__(self, paths):
        self.paths = paths
        report = verify_files(paths)
        self.index = faiss.read_index(str(paths["faiss.index"]))
        if self.index.ntotal != report["vectors"] or self.index.d != 384:
            raise ValueError("Unexpected FAISS index size")
        self.model = SentenceTransformer(report["model"], revision=report["revision"],
                                         device="cpu")

    def search(self, query, pool=50, limit=20, k=60):
        terms = list(dict.fromkeys(re.findall(r"\w+", query.lower())))
        if not terms or not 1 <= pool <= 400 or limit < 1:
            raise ValueError("Enter a query with words, pool 1-400 and a positive limit")
        if len(self.model.tokenizer.encode(query)) > self.model.max_seq_length:
            raise ValueError("Shorten the query to fit MiniLM")
        vec = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        _, ids = self.index.search(vec, min(pool, self.index.ntotal))
        dense = ids[0].tolist()
        # Quote each term so search text is never interpreted as FTS syntax.
        expression = " OR ".join(f'"{term}"' for term in terms)
        with closing(readonly(self.paths["bm25.db"])) as lex:
            sparse = [r[0] for r in lex.execute(
                "SELECT rowid FROM passages WHERE passages MATCH ? "
                "ORDER BY bm25(passages), rowid LIMIT ?", (expression, pool))]
        keys = sorted(set(dense + sparse))
        placeholders = ",".join("?" for _ in keys)
        with closing(readonly(self.paths["blogs.db"])) as db:
            db.row_factory = sqlite3.Row
            lookup = {r["chunk_id"]: dict(r) for r in db.execute(
                "SELECT chunk_id, url, title, text FROM chunks JOIN documents "
                f"USING(document_id) WHERE chunk_id IN ({placeholders})", keys)}
        if len(lookup) != len(keys):
            raise ValueError("Passage IDs missing from blogs.db")
        semantic = one_per_blog(lookup[i] for i in dense)
        keyword = one_per_blog(lookup[i] for i in sparse)
        hybrid = fuse(semantic, keyword, k)[:limit]
        for row in hybrid:
            row["excerpt"] = select_excerpt(query, row["evidence"])
        return dict(semantic=semantic, keyword=keyword, hybrid=hybrid)
