from pathlib import Path
import nbformat as nb

root = Path(__file__).resolve().parents[1]
previous = nb.read(root/"notebooks/03_hybrid_search_results.ipynb", 4)
book = nb.v4.new_notebook(metadata={"kernelspec": {
    "name": "python3", "language": "python", "display_name": "Python 3"}})


def add(text, code=False):
    cell = nb.v4.new_code_cell if code else nb.v4.new_markdown_cell
    book.cells.append(cell(text.strip(), id=f"rerank-{len(book.cells):02}"))


add("""# Rerank the hybrid results
Use the same private files as notebook 03. Attach blogs.db, faiss.index,
bm25.db and index_metadata.json. Enable Internet for model downloads.
CPU works for a few questions. GPU is optional. Keep outputs private.

The first model finds candidates. The second model reads the question
and each supporting passage together. It only sees the shortlist, so it
cannot recover a missing article.""")
add(previous.cells[1].source, True)
add((root/"src/hybrid.py").read_text(encoding="utf8"), True)
add(previous.cells[5].source, True)
add("""## Score passages
Score each distinct passage once. Keep the best passage per URL and use its
text for the excerpt. If scores tie, keep the original hybrid order. Scores
are useful for sorting within a query and are not probabilities.""")
source = (root/"src/reranker.py").read_text(encoding="utf8")
add(source.replace("from .hybrid import select_excerpt", ""), True)
add("""import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
ranker = load_reranker(device)
print("Reranker device", device)""", True)
add("""## Compare the rankings
Change the question and run the last cell. Positive movement means a blog moved up.
Check whether the excerpt answers the question. Movement alone does not prove better relevance.""")
add("""from time import perf_counter
from html import escape
from IPython.display import HTML, display

query = "How to prevent overfitting in neural networks?"
before = engine.search(query)["hybrid"]
start = perf_counter()
after = rerank(query, before, ranker, limit=20)
print("Blogs scored", len(after), "Reranking seconds", round(perf_counter()-start, 2))
print("Original top five")
for i, blog in enumerate(before[:5], 1):
    print(i, blog["title"][:90])
print("After reranking")
for i, blog in enumerate(after[:5], 1):
    old = blog["hybrid_rank"]
    title = escape(blog["title"] or blog["url"])
    url = escape(blog["url"], quote=True)
    if url.lower().startswith(("https://", "http://")):
        title = f'<a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>'
    snippet = blog["excerpt"]
    display(HTML(f'<h4>{i}. {title}</h4><p>{escape(snippet["text"])}</p>'
                 f'<small>Previous rank {old} · Movement {old-i:+d} · '
                 f'Score {blog["score"]:.4f} · Passage {snippet["chunk_id"]}</small><hr>'))""", True)
nb.validate(book)
nb.write(book, root/"notebooks/04_cross_encoder_reranking.ipynb")
