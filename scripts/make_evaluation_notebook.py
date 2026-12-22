"""Create a standalone Kaggle notebook from the reviewed question templates."""
import nbformat as nb
from pathlib import Path

root = Path(__file__).resolve().parents[1]
book = nb.v4.new_notebook(metadata={"kernelspec": {
    "name": "python3", "language": "python", "display_name": "Python 3"}})


def add(text, code=False):
    cell = nb.v4.new_code_cell if code else nb.v4.new_markdown_cell
    book.cells.append(cell(text.strip(), id=f"evaluation-{len(book.cells):02}"))


add("""# Build a retrieval evaluation dataset
Attach **blogs.db** and the private **seeds.json**. Use CPU. Internet can stay off.
Keep your inputs and generated files private. This public copy retains only aggregate outputs from the original Kaggle run. The inline answer key was moved to a private input.

We start with 54 questions tied to specific evidence and 6 tentative outside-scope
questions. The purpose is to create a reviewable draft. No retriever, reranker
or external language model is used during this run.""")
add("""## 1. Find the source and define verification
The original URL identifies a blog. The chunk ID locates the passage. Character
offsets must recover the same text from the article. We also match the exact
supporting sentence by its fingerprint. A fingerprint detects changes to text.
It cannot tell whether a sentence answers a question.""")
add((root/"evaluation/dataset.py").read_text(encoding="utf8"), True)
add("""import os
base = Path(os.environ.get("BLOG_INPUT_DIR", "/kaggle/input"))
matches = list(base.rglob("blogs.db"))
if len(matches) != 1:
    raise ValueError(f"Attach one blogs.db from notebook 01. Found {len(matches)}")
source = matches[0]
output = Path(os.environ.get("BLOG_WORK_DIR", "/kaggle/working")) / "evaluation"
print("Found", source.name)""", True)
add("""## 2. Load the questions
We inspected sentences from different blogs, picked facts and wrote questions
and short reference answers in our own words. These fixed, AI-drafted examples
make repeat runs consistent. They are not user search logs. Each target is
one known source. Other blogs may also answer the question.

Keep related questions in the same split. The development set is for practice
and tuning. The test set is reserved for the final comparison. The six probes
lack exact topic matches in the keyword index. A human must still check scope.""")
add("""seed_paths = list(base.rglob("seeds.json"))
if len(seed_paths) != 1:
    raise ValueError("Attach the private seeds.json file from the evaluation set")
seeds = json.loads(seed_paths[0].read_bytes())""", True)
add("""## 3. Verify the source links and check the mix
If a check fails, confirm the database version before changing any IDs.
A successful run confirms the quoted evidence exists. It does not certify
the reference answers or produce relevance grades.""")
add("""items = construct(source, seeds)
print("Questions", len(items))
print("Distinct verified source blogs", len({x["target_doc_id"] for x in items if x["target_doc_id"]}))
print("Categories", dict(Counter(x["category"] for x in items)))
for split in ("dev", "test"):
    group = [r for r in items if r["split"] == split]
    print(split, len(group), "questions including", sum(r["is_out_of_domain"] for r in group), "outside-scope probes")""", True)
add("""## 4. Review privately
The exported review sheet contains questions, suggested answers and source
text. Inspect it privately. The public notebook omits the example answers.""")
add("""## 5. Save a private draft
Download review.csv. Leave the IDs unchanged and mark each decision as
approve, revise or reject. Explain any problems in notes. Use a separate
copy for edits. Rerunning does not replace an existing review sheet.

Only queries.json should be sent to the search systems. Keep reference_draft.json
for scoring source hits after review. Notebook 06 measures how highly each method ranks
one known source. Other useful articles can exist.""")
add("""sheet = export_draft(items, output)
print("Review status: pending")
for file in sorted(output.iterdir()):
    print(file.name, file.stat().st_size, "bytes")""", True)
nb.validate(book)
nb.write(book, root/"notebooks/05_evaluation_dataset.ipynb")
