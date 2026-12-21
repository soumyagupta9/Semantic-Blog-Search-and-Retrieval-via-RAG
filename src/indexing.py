"""Build matched FAISS and SQLite FTS5 indexes from the preparation database."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import faiss
import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIM = 384


def source_info(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        info = dict(db.execute("SELECT key,value FROM metadata"))
        if (info["model"], info["revision"], info["limit"]) != (MODEL, REVISION, "256"):
            raise ValueError("Use the MiniLM database from notebook 01")
        count, largest = db.execute("SELECT count(*),max(token_count) FROM chunks").fetchone()
        if not count or largest > 256 or db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Invalid passage database")
        return info, count


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def build_indexes(source, folder, model, batch_size=64, limit=None):
    info, total = source_info(source)
    n = total if limit is None else min(total, limit)
    if n < 1 or batch_size < 1:
        raise ValueError("Choose a positive count")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # A manifest is written last and marks a complete build.
    manifest = folder / "index_metadata.json"
    sparse = folder / "bm25.db"
    dense = folder / "faiss.index"
    temp = folder / "bm25.building.tmp"
    temp.write_bytes(b"")
    start = time.monotonic()
    idx = faiss.IndexIDMap2(faiss.IndexFlatIP(DIM))
    with closing(sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro", uri=True)) as db, \
            closing(sqlite3.connect(temp)) as lex:
        db.execute("PRAGMA trusted_schema=OFF")
        lex.execute("CREATE VIRTUAL TABLE passages USING fts5(title, body)")
        cur = db.execute("""SELECT chunk_id, embedding_title, text, chunks.token_count
                          FROM chunks JOIN documents USING(document_id)
                          ORDER BY chunk_id LIMIT ?""", (n,))
        while rows := cur.fetchmany(1024):
            texts = [title + "\n" + text for _, title, text, _ in rows]
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            # Count without truncation to catch tokenizer changes before encoding.
            lengths = model.tokenizer(texts, truncation=False, padding=False,
                                      return_length=True)["length"]
            if list(lengths) != [r[3] for r in rows]:
                raise ValueError("Tokenizer mismatch. Check notebook 01 and the model revision.")
            vectors = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=False)
            vectors = np.ascontiguousarray(vectors, dtype="float32")
            if vectors.shape != (len(rows), DIM) or not np.allclose(
                    np.linalg.norm(vectors, axis=1), 1, atol=0.001):
                raise ValueError("Invalid embedding shape or normalization")
            idx.add_with_ids(vectors, ids)
            with lex:
                lex.executemany("INSERT INTO passages(rowid,title,body) VALUES(?,?,?)",
                                [r[:3] for r in rows])
            if idx.ntotal % 10240 == 0 or idx.ntotal == n:
                print(f"{idx.ntotal:,} / {n:,} passages", flush=True)
        if idx.ntotal != n:
            raise ValueError("Incomplete vector index")
        lex.execute("INSERT INTO passages(passages) VALUES('integrity-check')")
        lex.commit()
    faiss.write_index(idx, str(folder / "faiss.building.tmp"))
    del idx
    manifest.unlink(missing_ok=True)
    temp.replace(sparse)
    (folder / "faiss.building.tmp").replace(dense)
    check_indexes(source, folder, n)
    report = dict(model=MODEL, revision=REVISION, dimensions=DIM, normalized=True,
                  dense="IndexIDMap2(IndexFlatIP)", lexical="FTS5 bm25",
                  vectors=n, complete=n == total, source=info, db_sha256=digest(source),
                  files={p.name: digest(p) for p in [dense, sparse]},
                  seconds=round(time.monotonic() - start, 1))
    manifest.write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def check_indexes(source, folder, n):
    idx = faiss.read_index(str(folder / "faiss.index"))
    with closing(sqlite3.connect(Path(source).resolve().as_uri()+"?mode=ro", uri=True)) as db, \
            closing(sqlite3.connect((folder/"bm25.db").resolve().as_uri()+"?mode=ro", uri=True)) as lex:
        expected = np.fromiter((r[0] for r in db.execute(
            "SELECT chunk_id FROM chunks ORDER BY chunk_id LIMIT ?", (n,))), dtype=np.int64)
        actual = np.fromiter((r[0] for r in lex.execute(
            "SELECT rowid FROM passages ORDER BY rowid")), dtype=np.int64)
        if len(expected) != n or not np.array_equal(actual, expected) or not np.array_equal(
                faiss.vector_to_array(idx.id_map), expected):
            raise ValueError("Index IDs differ from source")
        score, _ = idx.search(idx.reconstruct(int(expected[0]))[None, :], 1)
        if not np.isclose(score[0, 0], 1.0, atol=0.001):
            raise ValueError("Vector self-search failed")
        print("Verified matching IDs and vector self-search")


def preview_search(folder, model, query, k=5):
    """Show passage IDs only. BM25 sorts ascending and cosine sorts descending."""
    idx = faiss.read_index(str(folder / "faiss.index"))
    vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    _, ids = idx.search(vec, min(k, idx.ntotal))
    terms = " OR ".join('"' + word.replace('"', '""') + '"' for word in query.split())
    with closing(sqlite3.connect((folder / "bm25.db").resolve().as_uri()+"?mode=ro", uri=True)) as db:
        hits = db.execute("""SELECT rowid FROM passages WHERE passages MATCH ?
                           ORDER BY bm25(passages) LIMIT ?""", (terms, k))
        return {"semantic": ids[0].tolist(), "keyword": [r[0] for r in hits]}

