"""Validate records and keep the first usable article per trimmed URL."""
import json
import sys
from pathlib import Path


def clean(rows):
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if not all(isinstance(row.get(k), str) for k in ("url", "content")):
            continue
        url = row["url"].strip()
        content = " ".join(row["content"].split())
        if url and content and url not in seen:
            seen.add(url)
            yield dict(row, url=url, content=content)


if __name__ == "__main__":
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample.json")
    rows = json.loads(source.read_bytes())
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array")
    output = source.with_suffix(".clean.json")
    temp = output.with_suffix(".tmp")
    count = 0
    with temp.open("w", encoding="utf8") as handle:
        handle.write("[")
        for article in clean(rows):
            if count:
                handle.write(",")
            json.dump(article, handle, ensure_ascii=False)
            count += 1
        handle.write("]")
    temp.replace(output)
    print(len(rows), "records,", count, "unique usable URLs saved to", output)
