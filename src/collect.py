"""Collect full-text public feeds into the search engine's JSON format."""
import json
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

FEEDS = [
    "https://go.dev/blog/feed.atom",
    "https://blog.rust-lang.org/feed.xml",
    "https://pytorch.org/blog/feed/",
    *[f"https://aws.amazon.com/blogs/{topic}/feed/" for topic in
      ("machine-learning", "database", "devops", "compute", "big-data", "networking-and-content-delivery")],
]
OUTPUT = Path("data/blogs.json")
AGENT = "BlogStudy"


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = False

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def articles(xml, feed):
    root = ET.fromstring(xml)
    for item in root.findall(".//item") or root.findall("{*}entry"):
        link = item.find("{*}link")
        if link is None:
            continue
        url = urljoin(feed, link.get("href") or link.text or "")
        title = (item.findtext("{*}title") or "").strip()
        html = item.findtext("{*}encoded") or item.findtext("{*}content") or ""
        parser = PlainText()
        parser.feed(html)
        parser.close()
        content = " ".join(" ".join(parser.parts).split())
        if not title or url == feed or urlsplit(url).scheme not in ("https", "http"):
            continue
        if len(content.split()) >= 300:
            yield dict(title=title, url=url, content=content, source=feed,
                       published=item.findtext("{*}published") or item.findtext("pubDate"))


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": AGENT + "/1.0"}), timeout=25) as res:
        return res.read()


def collect():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(OUTPUT.read_text(encoding="utf8")) if OUTPUT.exists() else []
    urls = {r["url"] for r in rows}
    bodies = {r["content"] for r in rows}
    policies = {}
    for feed in FEEDS:
        robots = urljoin(feed, "/robots.txt")
        try:
            if robots not in policies:
                policy = RobotFileParser()
                policy.parse(fetch(robots).decode(errors="replace").splitlines())
                policies[robots] = policy
            policy = policies[robots]
            if not policy.can_fetch(AGENT, feed):
                print("Skipped by robots.txt", feed)
                continue
            time.sleep(max(2, policy.crawl_delay(AGENT) or 0))
            batch = list(articles(fetch(feed), feed))
        except (OSError, ValueError, ET.ParseError) as exc:
            print("Skipped", feed, exc)
            continue
        before = len(rows)
        for row in batch:
            if row["url"] in urls or row["content"] in bodies:
                continue
            rows.append(row)
            urls.add(row["url"])
            bodies.add(row["content"])
        if len(rows) > before:
            tmp = OUTPUT.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
            tmp.replace(OUTPUT)
        print(feed, "added", len(rows) - before, "total", len(rows), flush=True)


if __name__ == "__main__":
    collect()
