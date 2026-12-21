import unittest
from unittest.mock import Mock
from src.reranker import rerank


class RerankerTests(unittest.TestCase):
    def setUp(self):
        hit = dict(chunk_id=1, text="Regularization")
        self.rows = [dict(url="a", evidence=dict(semantic=hit, keyword=hit)),
                     dict(url="b", evidence=dict(semantic=dict(chunk_id=2, text="Training"),
                                                 keyword=dict(chunk_id=3, text="Early stopping")))]
        self.model = Mock()

    def test_score_once_and_select_evidence(self):
        self.model.predict.return_value = [1, 0, 2]
        best = rerank("prevent overfitting", self.rows, self.model, limit=1)[0]
        self.assertEqual(best["hybrid_rank"], 2)
        self.assertEqual(best["excerpt"]["chunk_id"], 3)
        self.assertEqual(len(self.model.predict.call_args.args[0]), 3)
        self.assertNotIn("score", self.rows[0])

    def test_tie(self):
        self.model.predict.return_value = [1, 1, 1]
        self.assertEqual(rerank("q", self.rows, self.model)[0]["url"], "a")

    def test_empty(self):
        self.assertEqual(rerank("q", [], self.model), [])
        self.model.predict.assert_not_called()

    def test_bad_scores(self):
        self.model.predict.return_value = [float("nan"), 1, 2]
        with self.assertRaises(ValueError):
            rerank("q", self.rows, self.model)
