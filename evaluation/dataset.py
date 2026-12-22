"""Resolve source-based questions against the exact database from notebook 01."""
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3


def fingerprint(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def construct(db_path, seeds):
    items = []
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri()+"?mode=ro&immutable=1",
                                 uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        meta = dict(db.execute("SELECT key, value FROM metadata"))
        if meta["sha256"] != "3af6011b166b2108976989e91033761ec44802eb98cd6ec257cf1996d1031951":
            raise ValueError("Attach the original notebook 01 database")
        for seed in seeds:
            cid = seed["target_chunk_id"]
            item = dict(seed, is_out_of_domain=cid is None, target_doc_id=None,
                        title=None, url=None, ground_truth_context=None,
                        start_char=None, end_char=None, review_status="pending")
            if cid is not None:
                row = db.execute("""
                    SELECT document_id, url, title, content, text, start_char, end_char
                    FROM chunks JOIN documents USING(document_id) WHERE chunk_id=?
                """, (cid,)).fetchone()
                if row is None or row["document_id"] != seed["source_hash"]:
                    raise ValueError(f"Incorrect source for passage {cid}")
                if fingerprint(row["url"].strip()) != row["document_id"]:
                    raise ValueError(f"Unexpected URL for passage {cid}")
                passage = row["text"]
                if row["content"][row["start_char"]:row["end_char"]] != passage:
                    raise ValueError(f"Broken passage offsets for {cid}")
                sentences = re.split(r"(?<=[.!?])\s+", passage)
                evidence = next((s for s in sentences if fingerprint(s)==seed["evidence_hash"]), None)
                if not evidence or not item["ground_truth_answer"]:
                    raise ValueError(f"Evidence missing for {cid}")
                start = row["start_char"] + passage.index(evidence)
                end = start + len(evidence)
                if row["content"][start:end] != evidence:
                    raise ValueError("Evidence must match the original article")
                item.update(target_doc_id=row["document_id"], title=row["title"],
                            url=row["url"], ground_truth_context=evidence,
                            start_char=start, end_char=end)
            elif item["ground_truth_answer"] is not None or not item["probe_term"]:
                raise ValueError("Outside-scope probes must be unlabeled")
            items.append(item)
    validate_items(items)
    return items


def validate_items(items):
    if len(items) != 60:
        raise ValueError("Expected 60 questions")
    for key in ("query_id", "query"):
        values = {" ".join(r[key].casefold().split()) for r in items}
        if len(values) != len(items) or "" in values:
            raise ValueError(f"Blank or duplicate {key}")
    distribution = Counter((r["split"], r["is_out_of_domain"]) for r in items)
    if distribution != {("dev", False):10, ("dev", True):2,
                        ("test", False):44, ("test", True):4}:
        raise ValueError("Unexpected split counts")
    if len({r["target_doc_id"] for r in items if not r["is_out_of_domain"]}) != 54:
        raise ValueError("Repeated or missing target document")


def export_draft(items, output):
    """Keep retrieval inputs separate from labels. Never overwrite reviewer edits."""
    validate_items(items)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    def save(name, data):
        (folder/name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    save("queries.json", [{k:r[k] for k in ("query_id", "query", "split")} for r in items])
    save("reference_draft.json", items)
    path = folder / "review.csv"
    if not path.exists():
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["query_id", "split", "query", "answer", "evidence",
                             "url", "check_id", "decision", "notes"])
            for row in items:
                values = [row[key] or "" for key in ("query_id", "split", "query",
                          "ground_truth_answer", "ground_truth_context", "url")]
                check = fingerprint(json.dumps(row, sort_keys=True))
                writer.writerow([("'" + v if v.lstrip().startswith(("=", "+", "-", "@")) else v)
                                 for v in values] + [check, "pending", ""])
    return path
