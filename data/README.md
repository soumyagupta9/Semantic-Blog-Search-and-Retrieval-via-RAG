# Dataset

sample.json contains four reference titles and URLs with short illustrative
summaries replacing the original article bodies. Each record has a query,
title, URL, content and rank. Search preparation requires url and content.

The separately supplied historical JSON contains 8,925 usable records,
8,242 distinct trimmed URLs and 8,240 distinct article bodies. The current
feed collector gathers recent posts and cannot recreate this snapshot.

The owner keeps the 208,481,931-byte file in Google Drive under
**My Drive / Semantic Blog Search and Retrieval via RAG / scraped_blogs_final.json**.
If you have access, download it to data/scraped_blogs_final.json and run
`py -3.11 -m src.preprocess data/scraped_blogs_final.json`. Otherwise use
the sample or collect current feeds. The raw dataset is excluded from Git.

SHA-256
`3af6011b166b2108976989e91033761ec44802eb98cd6ec257cf1996d1031951`
