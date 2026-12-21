"""Regenerate the self-contained Kaggle indexing notebook."""
import nbformat as nb
from pathlib import Path

root = Path(__file__).resolve().parents[1]
book = nb.v4.new_notebook(metadata={"kernelspec": {
    "name": "python3", "language": "python", "display_name": "Python 3"}})


def add(text, code=False):
    cell = nb.v4.new_code_cell if code else nb.v4.new_markdown_cell
    book.cells.append(cell(text.strip(), id=f"index-{len(book.cells):02}"))


add("""# Semantic Blog Search and Retrieval via RAG
## Build the search indexes

Attach **blogs.db** from notebook 01 as a private Kaggle input. Keep this notebook
and its outputs private. Select a GPU and enable Internet to download the model
and install missing packages. Only the model and package names are needed for
downloads. The keyword index contains article text.

Run in order. The full build expects 255,181 passages. Saving a version with
outputs makes three files available to the retrieval notebook.""")
add("""import importlib.util
import subprocess
import sys
import os
from pathlib import Path

missing = [package for module, package in [
    ("faiss", "faiss-cpu>=1.8,<2"),
    ("sentence_transformers", "sentence-transformers>=3,<6")
] if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Embedding device", device)
if device == "cuda":
    print(torch.cuda.get_device_name(0))""", True)
add("""## Load the indexing functions

This cell bundles src/indexing.py so the notebook works without cloning the
repository. MiniLM uses the GPU to encode text. FAISS on CPU stores normalized
vectors, so inner product gives cosine similarity. SQLite FTS5 stores a
disk-based index for BM25. Both use the original integer passage ID.""")
add((root/"src/indexing.py").read_text(encoding="utf8"), True)
add("""## Verify the input

Use the saved output of notebook 01 or upload the downloaded database as a
private dataset. Attach only one copy. Check the number of passages and make
sure SQLite supports full-text search before starting GPU work.""")
add("""inputs = list(Path(os.environ.get("BLOG_INPUT_DIR", "/kaggle/input")).rglob("blogs.db"))
if len(inputs) != 1:
    raise ValueError(f"Expected exactly one blogs.db, found {len(inputs)}")
source = inputs[0]
info, total = source_info(source)
print(info["urls"], "blogs", total, "passages")
if info["sha256"] != "3af6011b166b2108976989e91033761ec44802eb98cd6ec257cf1996d1031951" or total != 255181:
    raise ValueError("Unexpected corpus. Check the notebook 01 output.")
with closing(sqlite3.connect(":memory:")) as probe:
    probe.execute("CREATE VIRTUAL TABLE test USING fts5(text)")""", True)
add("""## Load MiniLM

Use the same model revision as the tokenizer in notebook 01. Set PREVIEW to
True for a quick 64-passage test. A full run requires a GPU here to avoid
accidentally spending hours on CPU. Reduce BATCH_SIZE to 32 if GPU memory runs out.""")
add("""from sentence_transformers import SentenceTransformer

PREVIEW = False
BATCH_SIZE = 64
if device != "cuda" and not PREVIEW:
    raise RuntimeError("Select a GPU in Kaggle settings or enable PREVIEW.")
model = SentenceTransformer(MODEL, revision=REVISION, device=device)
if model.max_seq_length != LIMIT_FOR_MODEL or model.get_sentence_embedding_dimension() != DIM:
    raise ValueError("Unexpected MiniLM model configuration")
folder = Path(os.environ.get("BLOG_WORK_DIR", "/kaggle/working")) / ("preview" if PREVIEW else "indexes")""".replace("LIMIT_FOR_MODEL","256"), True)
add("""## Create and verify both indexes

We read 1,024 passages at a time, then encode smaller batches. Each title and
passage must produce the same token count as in notebook 01. We reopen the
files, compare all IDs and check a vector against itself. A preview is only
for testing. Run the full build before using these files for retrieval.""")
add("""report = build_indexes(source, folder, model, BATCH_SIZE, 64 if PREVIEW else None)
print("Complete corpus", report["complete"])
print("Vectors", report["vectors"], "Seconds", report["seconds"])
for path in sorted(folder.iterdir()):
    print(path.name, path.stat().st_size, "bytes")""", True)
add("""## Try one query

These lists show passage IDs from two independent searches. Empty keyword
results are possible for a small preview. This is a functional check. Relevance
will be measured separately. Save the complete indexes as private outputs and
keep the matching blogs.db for looking up text and links.""")
add("""print(preview_search(folder, model, "machine learning"))""", True)
nb.validate(book)
nb.write(book, root/"notebooks/02_indexing.ipynb")
