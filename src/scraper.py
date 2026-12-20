"""Collect English blog articles from Serper results."""
import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException
from nltk.tokenize import TreebankWordTokenizer

if __package__:
    from .serper_api import google_search_serper
else:
    from serper_api import google_search_serper

DetectorFactory.seed = 0
OUTPUT_PATH = "scraped_blogs_5.json"
BLOCKED = {"facebook", "quora", "instagram", "google", "pinterest", "linkedin", "youtube"}


def is_excluded(url):
    try:
        parts = urlsplit(url)
        labels = (parts.hostname or "").split(".")
        return (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username is not None or bool(BLOCKED.intersection(labels)))
    except ValueError:
        return True


def is_english(text):
    try:
        return detect(text) == "en"
    except LangDetectException:
        return False


def extract_blog_content(url):
    try:
        page = requests.get(url, timeout=12, headers={"User-Agent": "BlogSearch/1.0"})
        page.raise_for_status()
    except requests.RequestException as error:
        print("Article skipped:", error)
        return None, None
    if is_excluded(page.url):
        return None, None
    html = BeautifulSoup(page.content, "html.parser")
    title = html.title.get_text(" ", strip=True) if html.title else ""
    for noise in html.select("script, style, nav, footer, noscript"):
        noise.decompose()
    body = html.find("article") or html.find("main") or html.body or html
    text = " ".join(body.stripped_strings)
    if len(TreebankWordTokenizer().tokenize(text)) < 300 or not is_english(text):
        return None, None
    return text, title


def google_search(query, num_pages=5):
    links = {}
    for page in range(1, num_pages + 1):
        try:
            results = google_search_serper(f"{query} blog", page=page)
        except (requests.RequestException, ValueError) as error:
            print("Search stopped for this query:", error)
            break
        for link in results:
            if not is_excluded(link):
                links.setdefault(link, None)
        time.sleep(1)
    return list(links)


def read_rows(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"Expected a list of records in {path}")
    return rows


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    pending.replace(path)


def scrape_queries(queries, num_pages=5, output=None):
    path = Path(output or OUTPUT_PATH)
    if path.name.casefold() in {"scraped_blogs_final.json", "sample.json"}:
        raise ValueError("Choose a separate output file for new articles")
    rows = read_rows(path) if path.exists() else []
    seen = {row.get("url") for row in rows}
    initial = len(rows)
    for query in dict.fromkeys(queries):
        rank = sum(row.get("query") == query for row in rows)
        for url in google_search(query, num_pages):
            if url in seen:
                continue
            text, title = extract_blog_content(url)
            time.sleep(1)
            if text:
                rank += 1
                rows.append(dict(query=query, title=title, url=url, content=text, rank=rank))
                seen.add(url)
                save(path, rows)
        print(query, "-", rank, "saved articles")
    return len(rows) - initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="*")
    parser.add_argument("--from-json", type=Path, help="Reuse query fields from a dataset")
    parser.add_argument("--pages", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path(OUTPUT_PATH))
    args = parser.parse_args()
    if args.pages < 1:
        parser.error("--pages must be positive")
    if args.from_json:
        if args.output.resolve() == args.from_json.resolve():
            parser.error("Input and output must be different")
        args.queries.extend(r["query"] for r in read_rows(args.from_json) if r.get("query"))
    queries = args.queries or ["evaluating search results", "vector search for beginners"]
    print("New articles:", scrape_queries(queries, args.pages, args.output))


if __name__ == "__main__":
    main()
