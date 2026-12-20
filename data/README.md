# Blog data

## Sample

`sample.json` contains four blog titles and links with short summaries.
Each entry also includes the search query and rank.

To use your own data, save a JSON list. Each entry needs a `url` and
`content`. For example,

```json
[
  {
    "url": "https://example.com/blog/search",
    "content": "A search engine helps readers find relevant posts."
  }
]
```

## Full dataset

The original file contains 8,925 records, 8,242 unique URLs and 8,240
distinct article texts. The public feeds change over time, so collecting
posts today will give you different results.

The full file is stored separately on Google Drive. If you have access,
download `scraped_blogs_final.json` from the **Semantic Blog Search and Retrieval via RAG**
folder, save it in `data/`, and run this command from the project folder.

    py -3.11 -m src.preprocess data/scraped_blogs_final.json

The cleaned file is saved as `data/scraped_blogs_final.clean.json`.

To check your download, compare its SHA-256 checksum with the original.

`3af6011b166b2108976989e91033761ec44802eb98cd6ec257cf1996d1031951`
