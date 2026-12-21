from contextlib import closing
from pathlib import Path
import json
import sqlite3
import tempfile
import unittest

from src.database import build, inspect_source


class DatabaseTests(unittest.TestCase):
    def test_database(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "blogs.json"
            text = "Sentence about learning.\n\n" * 300
            row = dict(url=" a ", content=text)
            path.write_text(json.dumps([row, row, {}, dict(url="b", content=text)]))
            rows, stats = inspect_source(path)
            self.assertEqual(stats["urls"], 2)
            self.assertEqual(stats["distinct_bodies"], 1)
            db = path.with_suffix(".db")
            summary = build(rows, stats, db)
            self.assertGreater(summary["chunks"], 2)
            with closing(sqlite3.connect(db)) as conn:
                restored = ""
                for i, j, part in conn.execute(
                        "SELECT start_char,end_char,text FROM chunks JOIN documents "
                        "USING(document_id) WHERE url='a' ORDER BY chunk_index"):
                    self.assertEqual(part, text[i:j])
                    restored += part[len(restored)-i:]
                self.assertEqual(restored, text)
