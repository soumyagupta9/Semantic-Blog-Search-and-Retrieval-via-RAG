# Semantic Blog Search and Retrieval via RAG

Phase 1 collects and cleans technical blog posts for a search engine.
The historical collection contains 8,925 records from 8,242 unique URLs.
See [dataset notes](data/README.md) for provenance and the data format.

## Try it with Python 3.11 on Windows

    py -3.11 -m src.preprocess
    py -3.11 -m src.collect
    py -3.11 -m src.preprocess data/blogs.json

The first command runs offline on four sample records. The second reads
RSS and Atom feeds from Go, Rust, PyTorch and AWS using the standard library.
It checks robots.txt, spaces requests, skips short articles and saves progress
after each feed. Subsequent runs skip known URLs and identical article bodies.
The last command normalizes whitespace and keeps the first usable record per
trimmed URL. Cleaned files use the suffix .clean.json.

## Optional Serper scraper

Install dependencies with `py -3.11 -m pip install -r requirements.txt`.
Copy .env.example to .env and set SERPER_API. Review the query list and
publisher access policies before running `py -3.11 src/scraper.py`. The
legacy script makes many requests, may consume paid API credits, downloads
NLTK resources and writes scraped_blogs_5.json. Start with a small query list.

## Credits

The original Serper scraper and sample metadata are adapted from
[Anirudha Thakur’s Blogger Engine](https://github.com/anirudha125/Blogger-Engine/tree/d5101c63957679d02f184cb83436d43bd9a71259).
The upstream MIT license is included. Publisher content remains subject
to its respective terms. Retrieval and generation are planned for later commits.
