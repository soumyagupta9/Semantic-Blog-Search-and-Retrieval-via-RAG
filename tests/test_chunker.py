import unittest

from src.chunker import boundary, generate, tokenizer


class ChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()

    def split(self, body, title="Blog"):
        row = dict(url="https://example.org", content=body, title=title)
        chunks = list(generate([{}, row, row], self.tok))
        end = 0
        for i, c in enumerate(chunks):
            self.assertEqual(c["chunk_index"], i)
            self.assertLessEqual(c["start_char"], end)
            self.assertGreater(c["end_char"], end)
            self.assertEqual(c["text"], body[c["start_char"]:c["end_char"]])
            actual = len(self.tok.encode(c["embedding_title"] + "\n" + c["text"]))
            self.assertEqual(actual, c["token_count"])
            self.assertLessEqual(actual, 256)
            end = c["end_char"]
        self.assertEqual(end, len(body))
        return chunks

    def test_overlap(self):
        chunks = self.split("hello " * 500)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[1]["start_char"], 180 * 6)

    def test_boundaries(self):
        self.assertEqual(boundary([[8], [9], [10]], 5, 10), 8)
        self.assertEqual(boundary([[], [9], [10]], 5, 10), 9)
        self.assertEqual(boundary([[], [], [9]], 5, 10), 9)
        self.assertEqual(boundary([[], [], []], 5, 10), 10)
        para = "hello " * 170 + "\n\n"
        self.assertEqual(self.split(para + "word " * 120)[0]["text"], para)

    def test_long_title(self):
        self.split("Test sentence. " * 400, "long title " * 500)

    def test_no_spaces(self):
        self.split("a=b+c;" * 200)

    def test_short(self):
        self.assertEqual(len(self.split("A short blog.")), 1)
