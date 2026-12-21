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

## Prepare passages on Kaggle

Import [the data preparation notebook](notebooks/01_data_preparation.ipynb)
into a private Kaggle notebook. Attach the original JSON as a private input.
Use CPU and enable Internet for the MiniLM tokenizer. Run all cells and save
a private version with outputs. The resulting `blogs.db` contains the full
articles and overlapping passages. Keep it private.

The notebook checks the original file checksum. It needs the full dataset.
To try the splitter locally, install the requirements and run
`py -3.11 -m unittest discover -s tests`. The first run downloads the tokenizer.

## Find posts with Serper (optional)

This option uses a Serper API key and may cost money.

1. Run `py -3.11 -m pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and set `SERPER_API` to your key.
3. Check the sites' scraping rules and try one results page.

    py -3.11 src/scraper.py "machine learning" --pages 1

The scraper saves English articles with at least 300 tokens to
`scraped_blogs_5.json`. It skips URLs already in the output file.
With no arguments it searches two example topics, six pages each.

To reuse the queries from your dataset, run the command below. Each
distinct query can use one API request per page, so check your budget first.

    py -3.11 src/scraper.py --from-json data/scraped_blogs_final.json --pages 1

Run offline tests with `py -3.11 -m unittest discover -s tests`.
