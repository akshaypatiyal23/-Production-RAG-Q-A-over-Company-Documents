# %% [markdown]
# # Experiments: chunking and search
#
# This script compares:
#   1. Structure-aware chunking against fixed-size chunking
#   2. Semantic-only, keyword-only and hybrid search, measured by recall@5
#
# It is written with "# %%" cell markers, so you can open it as a notebook:
#   pip install jupytext
#   jupytext --to notebook experiments/experiments.py

# %%
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fs_tools
from chunking import chunk_fixed, chunk_structured
from config import DOCS_DIR, INDEX_DIR, ROLES
from rag_pipeline import load_manifest
from search import IndexBundle, search

questions = json.loads((ROOT / "evals" / "eval_questions.json").read_text(encoding="utf-8"))["questions"]
answerable = [q for q in questions if q["type"] == "answerable"]
manifest = load_manifest()

# %% [markdown]
# ## 1. Chunking: structure-aware vs fixed-size
#
# Two measurements:
# * **Table intact**: does every table stay in one chunk?
# * **Answer in one chunk**: for each answerable question, is there a single chunk from the
#   right document that contains all the expected keywords? If not, the model never sees the answer.

# %%
def table_blocks(text):
    """Find every markdown table (consecutive lines starting with '|') in a document."""
    tables, current = [], []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            current.append(line.strip())
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def evaluate_chunking(name, split):
    tables_total = tables_intact = chunk_count = char_total = 0
    answer_in_chunk = 0
    for entry in manifest.values():
        path = DOCS_DIR / entry["file"]
        text = fs_tools.read_file(str(path))["content"]
        chunks = split(text, entry["title"])
        texts = [c[1] if isinstance(c, tuple) else c for c in chunks]
        chunk_count += len(texts)
        char_total += sum(len(t) for t in texts)
        for table in table_blocks(text):
            tables_total += 1
            if any(all(row in t for row in table) for t in texts):
                tables_intact += 1

    for q in answerable:
        doc_entry = manifest.get(next((f for f, e in manifest.items() if e["doc_id"] == q["expected_docs"][0]), ""), None)
        if doc_entry is None:
            continue
        text = fs_tools.read_file(str(DOCS_DIR / doc_entry["file"]))["content"]
        chunks = split(text, doc_entry["title"])
        texts = [c[1] if isinstance(c, tuple) else c for c in chunks]
        if any(all(k.lower() in t.lower() for k in q["expected_keywords"]) for t in texts):
            answer_in_chunk += 1

    return {
        "strategy": name,
        "chunks": chunk_count,
        "avg_chars": round(char_total / chunk_count),
        "tables_intact": f"{tables_intact}/{tables_total}",
        "answer_in_one_chunk": f"{answer_in_chunk}/{len(answerable)}",
    }


results_chunking = [
    evaluate_chunking("structure-aware", lambda text, title: chunk_structured(text, title)),
    # Our sample documents are short, so a 400-character window rarely splits anything.
    # The 120-character window is included to show what happens when splitting really occurs.
    evaluate_chunking("fixed 400 chars", lambda text, title: chunk_fixed(text, 400)),
    evaluate_chunking("fixed 120 chars", lambda text, title: chunk_fixed(text, 120)),
]
for row in results_chunking:
    print(row)

# %% [markdown]
# ## 2. Search: semantic vs keyword vs hybrid (recall@5)
#
# recall@5 = share of expected documents that appear in the top 5 results, for answerable questions.
# Every search uses the question's own role, so the access filter is always active.

# %%
index = IndexBundle(INDEX_DIR)


def recall_at_5(mode):
    total = 0.0
    for q in answerable:
        hits = search(q["question"], q["role"], index, mode=mode, k=5)
        found = {h["doc_id"] for h in hits}
        total += len(found & set(q["expected_docs"])) / len(q["expected_docs"])
    return round(total / len(answerable), 3)


results_search = {mode: recall_at_5(mode) for mode in ("semantic", "keyword", "hybrid")}
print(results_search)

# %% [markdown]
# The questions above reuse the documents' own words, which is easy for keyword search.
# Real users paraphrase, so this second set uses different wording for the same answers.

# %%
PARAPHRASES = [
    {"role": "intern", "question": "How much can I spend on food during a business trip?", "expected": ["hr_travel_policy"]},
    {"role": "employee", "question": "How many days off do staff earn each month?", "expected": ["hr_leave_policy"]},
    {"role": "intern", "question": "How soon do newcomers get settled in?", "expected": ["hr_onboarding_guide"]},
    {"role": "employee", "question": "What happens when a production outage starts?", "expected": ["eng_incident_response"]},
    {"role": "employee", "question": "Who signs off on working from home?", "expected": ["hr_remote_work"]},
    {"role": "employee", "question": "When may we push code to the live servers?", "expected": ["eng_deploy_runbook"]},
]


def paraphrase_recall(mode):
    total = 0.0
    for p in PARAPHRASES:
        hits = search(p["question"], p["role"], index, mode=mode, k=5)
        found = {h["doc_id"] for h in hits}
        total += len(found & set(p["expected"])) / len(p["expected"])
    return round(total / len(PARAPHRASES), 3)


results_paraphrase = {mode: paraphrase_recall(mode) for mode in ("semantic", "keyword", "hybrid")}
print("paraphrased questions:", results_paraphrase)

# %% [markdown]
# ## 3. Notes for the write-up
#
# Read the numbers above and answer these in your own words:
# * Which chunking strategy keeps tables and answers together, and why does that matter for citations?
# * Which search mode is best here, and does the offline hash embedder change that conclusion?
#   (Re-run with `EMBEDDING_BACKEND=openai` and compare.)
# * Which answerable questions were missed, and what would fix each one?

# %%
out = ROOT / "experiments" / "results.md"
lines = ["# Experiment results", "", "## Chunking", "",
         "| Strategy | Chunks | Avg chars | Tables intact | Answer in one chunk |",
         "|---|---|---|---|---|"]
for r in results_chunking:
    lines.append(f"| {r['strategy']} | {r['chunks']} | {r['avg_chars']} | {r['tables_intact']} | {r['answer_in_one_chunk']} |")
lines += ["", "## Search (recall@5)", "", "| Mode | Original questions | Paraphrased questions |", "|---|---|---|"]
for mode in results_search:
    lines.append(f"| {mode} | {results_search[mode]} | {results_paraphrase[mode]} |")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("saved", out)
