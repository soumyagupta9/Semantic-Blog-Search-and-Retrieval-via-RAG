import unittest
from src.hybrid import fuse, one_per_blog, select_excerpt


def hit(url, number=1):
    return dict(url=url, title=url, chunk_id=number)


class RankingTests(unittest.TestCase):
    def test_one_vote(self):
        rows = [hit("a"), hit("a", 2), hit("b")]
        self.assertEqual(one_per_blog(rows), [hit("a"), hit("b")])
        results = fuse(rows, [])
        self.assertEqual(results[1]["semantic"], 2)
        self.assertAlmostEqual(results[0]["rrf"], 1/61)

    def test_consensus(self):
        winner = fuse([hit("a"), hit("b")], [hit("c"), hit("b", 2)])[0]
        self.assertEqual(winner["url"], "b")
        self.assertAlmostEqual(winner["rrf"], 2/62)
        self.assertEqual(winner["evidence"]["keyword"]["chunk_id"], 2)

    def test_missing_and_ties(self):
        self.assertEqual(fuse([], []), [])
        self.assertIsNone(fuse([], [hit("a")])[0]["semantic"])
        self.assertEqual(fuse([hit("b")], [hit("a")])[0]["url"], "a")


class ExcerptTests(unittest.TestCase):
    def test_source_and_position(self):
        a = dict(chunk_id=1, text="General discussion.")
        b = dict(chunk_id=2, text="Introduction. " * 80 + "Dropout prevents overfitting.")
        result = select_excerpt("dropout overfitting", {"semantic": a, "keyword": b})
        self.assertEqual(result["chunk_id"], 2)
        self.assertIn("Dropout prevents overfitting.", result["text"])
        self.assertEqual(result["text"], b["text"][result["start"]:result["end"]])
        self.assertLessEqual(len(result["text"]), 380)

    def test_semantic_only_and_long_word(self):
        for text in ("Related ideas without matching words.", "x" * 900):
            item = dict(chunk_id=42, text=text)
            result = select_excerpt("neural networks", {"semantic": item})
            self.assertTrue(result["text"])
            self.assertIn(result["text"], text)
            self.assertLessEqual(len(result["text"]), 380)

    def test_partial_opening(self):
        item = dict(chunk_id=7, text=", or noise. Dropout can prevent overfitting.")
        result = select_excerpt("prevent overfitting", {"semantic": item})
        self.assertEqual(result["text"], "Dropout can prevent overfitting.")
