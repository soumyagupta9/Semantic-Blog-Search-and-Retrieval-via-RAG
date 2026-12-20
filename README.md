# Semantic Blog Search and Retrieval via RAG

This project collects technical blog posts and cleans them for search.
The [full dataset](data/README.md) contains 8,925 posts from 8,242 unique URLs.

## Try the sample

Run this command from the project folder with Python 3.11 on Windows.
It works offline and needs no extra packages.

    py -3.11 -m src.preprocess

The script removes extra spaces and keeps the first usable post for each URL.
It saves the result in `data/sample.clean.json`.

## Collect recent posts

    py -3.11 -m src.collect
    py -3.11 -m src.preprocess data/blogs.json

The first command reads public feeds from Go, Rust, PyTorch and AWS.
It saves posts in `data/blogs.json` and skips URLs and text it has already saved.
The second command writes the cleaned posts to `data/blogs.clean.json`.

## Find posts with Serper (optional)

This option uses a Serper API key and may cost money.

1. Run `py -3.11 -m pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and set `SERPER_API` to your key.
3. Choose a few queries in `src/scraper.py` and check each site's scraping rules.
4. Run `py -3.11 src/scraper.py`. The script downloads NLTK data and saves posts in `scraped_blogs_5.json`.
