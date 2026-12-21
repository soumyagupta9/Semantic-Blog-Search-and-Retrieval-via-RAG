"""Inspect the source and build a searchable passage store."""
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from .chunker import passages, tokenizer, MODEL, REVISION, TARGET, LIMIT, OVERLAP


def inspect_source(path):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = json.loads(raw)
    del raw
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array of blog records")
    valid = 0
    unique = {}
    hashes = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        url, text = row.get("url"), row.get("content")
        if not isinstance(url, str) or not isinstance(text, str):
            continue
        url = url.strip()
        if not url or not text.strip():
            continue
        valid += 1
        hashes.add(hashlib.sha256(text.encode()).digest())
        unique.setdefault(url, row)
    if not unique:
        raise ValueError("No usable blog records")
    lengths = sorted(len(r["content"].split()) for r in unique.values())
    stats = dict(sha256=digest, records=len(rows), valid=valid, urls=len(unique),
                 duplicate_urls=valid-len(unique), distinct_bodies=len(hashes),
                 median_words=lengths[len(lengths)//2], max_words=max(lengths),
                 with_newlines=sum("\n" in r["content"] for r in unique.values()))
    return list(unique.values()), stats


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE documents (
    document_id TEXT PRIMARY KEY, url TEXT UNIQUE NOT NULL, title TEXT,
    embedding_title TEXT, content TEXT NOT NULL, content_hash TEXT,
    token_count INTEGER NOT NULL);
CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY, document_id TEXT REFERENCES documents(document_id),
    chunk_index INTEGER, start_char INTEGER, end_char INTEGER, text TEXT NOT NULL,
    token_count INTEGER CHECK(token_count BETWEEN 1 AND 256),
    UNIQUE(document_id, chunk_index));
"""


def build(rows, stats, target, tok=None):
    started = time.monotonic()
    if not rows or len(rows) != stats["urls"]:
        raise ValueError("Records do not match the source report")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix != ".db":
        raise ValueError("Choose a .db output")
    temp = target.with_suffix(".building.tmp")
    # A failed run leaves the previous completed database intact.
    temp.write_bytes(b"")
    tok = tok or tokenizer()
    counts = Counter()
    with closing(sqlite3.connect(temp)) as db, db:
        db.executescript(SCHEMA)
        config = dict(stats, model=MODEL, revision=REVISION, target=TARGET,
                      overlap=OVERLAP, limit=LIMIT, schema_version=1)
        db.executemany("INSERT INTO metadata VALUES (?,?)",
                       [(k, str(v)) for k, v in config.items()])
        for number, row in enumerate(rows, 1):
            body = row["content"]
            offsets = tok.encode(body, add_special_tokens=False).offsets
            last = 0
            for c in passages(row, tok, offsets):
                if c["chunk_index"] == 0:
                    db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                        (c["document_id"], c["url"], c["title"], c["embedding_title"],
                         body, hashlib.sha256(body.encode()).hexdigest(), len(offsets)))
                if not c["start_char"] <= last < c["end_char"]:
                    raise ValueError("Gap or repeated passage")
                last = c["end_char"]
                db.execute("INSERT INTO chunks VALUES (NULL,?,?,?,?,?,?)",
                    (c["document_id"], c["chunk_index"], c["start_char"],
                     last, c["text"], c["token_count"]))
                counts[c["token_count"]] += 1
            if last != len(body):
                raise ValueError("Incomplete article")
            if number % 500 == 0:
                db.commit()
                print(number, "blogs processed", flush=True)
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Missing document reference")
        if db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] != len(rows):
            raise ValueError("Document count mismatch")
    temp.replace(target)
    n = sum(counts.values())
    return dict(documents=len(rows), chunks=n, min_tokens=min(counts),
                mean_tokens=round(sum(k*v for k,v in counts.items()) / n, 1),
                max_tokens=max(counts), seconds=round(time.monotonic()-started, 1))
