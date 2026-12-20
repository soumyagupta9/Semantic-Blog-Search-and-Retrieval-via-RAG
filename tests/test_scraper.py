import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import scraper


class ScraperTests(unittest.TestCase):
    @patch("src.scraper.time.sleep")
    @patch("src.scraper.google_search_serper")
    def test_pages_and_filtering(self, search, sleep):
        search.return_value = ["https://a.org/blog", "https://www.youtube.com/video"]
        self.assertEqual(scraper.google_search("AI", 2), ["https://a.org/blog"])
        self.assertEqual([c.kwargs["page"] for c in search.call_args_list], [1, 2])

    @patch("src.scraper.requests.get")
    def test_article(self, get):
        response = get.return_value
        response.url = "https://example.org"
        text = "Here is a short guide to building a useful search engine. " * 40
        response.content = f"<title>Search</title><article>{text}<nav>Skip</nav></article>".encode()
        self.assertEqual(scraper.extract_blog_content(response.url), (text.strip(), "Search"))
        response.content = b"<p>Too short</p>"
        self.assertEqual(scraper.extract_blog_content(response.url), (None, None))
        self.assertFalse(scraper.is_english("Este documento explica los pasos para buscar libros en la biblioteca."))

    @patch("src.scraper.time.sleep")
    @patch("src.scraper.extract_blog_content", return_value=("body", "title"))
    @patch("src.scraper.google_search", return_value=["https://example.org"])
    def test_resume(self, search, extract, sleep):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new.json"
            self.assertEqual(scraper.scrape_queries(["search"], output=path), 1)
            self.assertEqual(scraper.scrape_queries(["search"], output=path), 0)
            self.assertEqual(scraper.read_rows(path), [dict(query="search", title="title",
                             url="https://example.org", content="body", rank=1)])
            extract.assert_called_once()
            path.write_text("broken")
            with self.assertRaises(ValueError):
                scraper.scrape_queries(["search"], output=path)
            self.assertEqual(path.read_text(), "broken")

    def test_protected_outputs(self):
        for path in ("data/sample.json", "scraped_blogs_final.json"):
            with self.assertRaises(ValueError):
                scraper.scrape_queries([], output=path)

    @patch("src.serper_api.load_dotenv")
    @patch.dict("os.environ", SERPER_API="test")
    @patch("src.serper_api.requests.post")
    def test_client(self, post, dotenv):
        post.return_value.json.return_value = {"organic": [{"link": "https://example.org"}]}
        self.assertEqual(scraper.google_search_serper("search", 2), ["https://example.org"])
        self.assertEqual(post.call_args.kwargs["json"], {"q": "search", "page": 2})
