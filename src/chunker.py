"""Split blog text into overlapping passages for all-MiniLM-L6-v2."""
from bisect import bisect_right
import hashlib
import json
import re

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LIMIT = 256
TARGET = 220
OVERLAP = 40


def tokenizer():
    path = hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    tok = Tokenizer.from_file(path)
    tok.no_truncation()
    tok.no_padding()
    return tok


def boundary(levels, low, high):
    """Prefer a paragraph break, then a sentence, word or token edge."""
    if not levels:
        return high
    ends = levels[0]
    i = bisect_right(ends, high)
    if i and ends[i - 1] >= low:
        return ends[i - 1]
    return boundary(levels[1:], low, high)


def passages(row, tok, offsets=None):
    url = row["url"].strip()
    body = row["content"]
    title = " ".join((row.get("title") or "").split())
    document = hashlib.sha256(url.encode()).hexdigest()
    # Preserve the source title in metadata, shorten only the embedding prefix.
    prefix = title
    title_tokens = tok.encode(title, add_special_tokens=False)
    if len(title_tokens) > 64:
        prefix = title[:title_tokens.offsets[63][1]]
    while len(tok.encode(prefix)) > 66:
        prefix = prefix[:len(prefix) // 2]
    budget = min(TARGET, LIMIT - len(tok.encode(prefix)))
    if offsets is None:
        offsets = tok.encode(body, add_special_tokens=False).offsets
    starts = [a for a, _ in offsets]
    levels = [[m.end() for m in re.finditer(pattern, body)] for pattern in
              (r"\n[ \t\r]*\n\s*", r"""[.!?]["')\]]*\s+""", r"\s+")]
    if not starts:
        raise ValueError(f'No indexable text at {url}')
    start = previous = index = 0
    while start < len(body):
        first = max(0, bisect_right(starts, start) - 1)
        stop = first + budget
        end = len(body)
        if stop < len(starts):
            low = max(previous + 1, starts[first + budget * 2 // 3])
            end = boundary(levels, low, starts[stop])
        # Retokenizing a cut word can change its tokens. Check the actual input.
        while True:
            text = body[start:end]
            count = len(tok.encode(prefix + "\n" + text))
            if count <= LIMIT:
                break
            end = start + (end - start) * 9 // 10
        if end <= previous and start < previous:
            start = previous
            continue
        if end <= previous:
            raise ValueError(f"Tokenizer could not advance at {url} offset {start}")
        yield dict(document_id=document, chunk_id=f"{document}-{index}",
                   chunk_index=index, url=url, title=title, embedding_title=prefix,
                   start_char=start, end_char=end, token_count=count, text=text)
        if end == len(body):
            break
        last = bisect_right(starts, end - 1)
        start = starts[last - OVERLAP] if last - OVERLAP > first else end
        previous = end
        index += 1


def generate(rows, tok):
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        url, body = row.get("url"), row.get("content")
        if not isinstance(url, str) or not isinstance(body, str):
            continue
        url = url.strip()
        if not url or not body.strip() or url in seen:
            continue
        seen.add(url)
        yield from passages(row, tok)
