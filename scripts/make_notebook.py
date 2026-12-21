"""Build a standalone notebook from the same source used by the local tests."""
from pathlib import Path
import nbformat as nb

root = Path(__file__).resolve().parents[1]
book = nb.v4.new_notebook(metadata={"kernelspec": {
    "name": "python3", "language": "python", "display_name": "Python 3"}})


def add(text, code=False):
    cell = nb.v4.new_code_cell if code else nb.v4.new_markdown_cell
    book.cells.append(cell(text.strip(), id=f"prep-{len(book.cells):02}"))


add("""# Semantic Blog Search and Retrieval via RAG
## Prepare blog passages

Keep this notebook and its outputs private. Attach the private JSON as an input.
Use CPU and enable Internet for the public MiniLM tokenizer. The articles stay in
the notebook runtime. This notebook produces **blogs.db** for the indexing notebook.

The code below is bundled from the project modules so you can run it without a
GitHub token or a second upload. Run the cells in order.""")
add("""from pathlib import Path
import os
import sqlite3

input_dir = Path(os.getenv("BLOG_INPUT_DIR", "/kaggle/input"))
work = Path(os.getenv("BLOG_WORK_DIR", "/kaggle/working"))
files = list(input_dir.rglob("scraped_blogs_final.json"))
if len(files) != 1:
    raise ValueError(f"Expected one scraped_blogs_final.json. Found {len(files)}. Check attached inputs.")
source = files[0]
print("Input size in bytes", source.stat().st_size)""", True)
add("""## 1. Set the passage rules

MiniLM accepts 256 tokens including the title and special tokens. Aim for 220
content tokens, with about 40 repeated across consecutive passages. Look for a
paragraph ending in the last third of the window, then a sentence, then a space.
Fall back to a token boundary if none fit. Count again after cutting to catch
words that tokenize differently on their own. Offsets refer to the original text.""")
add((root/"src/chunker.py").read_text(encoding="utf8"), True)
add("""## 2. Define the data checks and storage

Keep the first usable record for each URL. Preserve line breaks because they
help identify paragraphs. Count repeated bodies separately since several sites
can publish the same text. SQLite links each passage to one source article.
The integer chunk ID will also identify its vector in FAISS.""")
db = (root/"src/database.py").read_text(encoding="utf8")
add("\n".join(s for s in db.splitlines() if not s.startswith("from .chunker import")), True)
add("""## 3. Check the input before spending time on it

The checksum identifies the exact file used in this project. Compare the URL
count with the number of distinct bodies. Check how many articles still have
line breaks before relying on paragraph splitting.""")
add("""rows, report = inspect_source(source)
print(report)
expected = "3af6011b166b2108976989e91033761ec44802eb98cd6ec257cf1996d1031951"
if report["sha256"] != expected:
    raise ValueError("Different dataset. Verify the source before changing the expected checksum.")""", True)
add("""## 4. Test one article

Check passage positions and lengths without displaying private text. Only the
tokenizer is downloaded. Embeddings come later.""")
add("""tok = tokenizer()
preview = list(generate(rows[:1], tok))
assert preview and preview[-1]["end_char"] == len(rows[0]["content"])
for c in preview[:5]:
    print(c["chunk_index"], c["start_char"], c["end_char"], c["token_count"])""", True)
add("""## 5. Build the private database

This is the longest step. Progress appears every 500 blogs. The build checks
for gaps and saves the finished database only after all documents pass.""")
add("""target = work / "blogs.db"
summary = build(rows, report, target, tok)
print(summary)""", True)
add("""## 6. Verify the saved file

Check the stored rows, model input limit and database integrity. Save a private
notebook version with outputs. Attach blogs.db to the indexing notebook using
this notebook's saved output. Keep the database private because it includes full articles.""")
add("""with closing(sqlite3.connect(target)) as connection:
    assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
    count, docs, largest = connection.execute(
        "SELECT COUNT(*), COUNT(DISTINCT document_id), MAX(token_count) FROM chunks"
    ).fetchone()
    assert count == summary["chunks"] and docs == report["urls"] and largest <= LIMIT
    print("Document tokens (min, mean, max)", connection.execute(
        "SELECT MIN(token_count), ROUND(AVG(token_count),1), MAX(token_count) FROM documents"
    ).fetchone())
print("Verified", target.name, docs, "blogs", count, "passages", target.stat().st_size, "bytes")""", True)
nb.validate(book)
out = root/"notebooks/01_data_preparation.ipynb"
out.parent.mkdir(exist_ok=True)
nb.write(book, out)
