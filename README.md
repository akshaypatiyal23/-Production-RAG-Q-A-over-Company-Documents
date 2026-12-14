# Company Docs Q&A: Permission-Aware RAG with Citations and Evals

A question-answering system over company documents. It combines keyword and meaning-based search, answers only from sources the user is allowed to read, cites every claim, refuses when the documents do not support an answer, traces every answer, and runs an eval suite that fails the build on quality regressions or permission leaks.

```
question + role
   │
   ▼
┌──────────────────────────── search.py ────────────────────────────┐
│ ACCESS FILTER: only chunks where can_<role> = true               │
│   ├─ semantic ranking   (ChromaDB, filtered in the query)        │
│   └─ keyword ranking    (BM25, candidates limited to allowed)    │
│ Reciprocal Rank Fusion ──► top 5 chunks                          │
└──────────────────────────────────────────────────────────────────┘
   │  (restricted text never gets past this point)
   ▼
qa_engine.py ── answer from those chunks only, with [n] citations
   │            refuse if no citation supports the answer
   ├──► trace (traces/traces.jsonl) with trace_id
   ▼
JSON response: answer, citations (doc_id + chunk_id), grounded, trace_id
```

---

## Project layout

| File | What it does |
|---|---|
| `rag_pipeline.py` | Part A: reads documents, chunks them, attaches access metadata, builds the index |
| `chunking.py` | Splits documents by headings and tables, plus a fixed-size splitter for comparison |
| `embeddings.py` | Turns text into vectors (OpenAI, or an offline fallback) |
| `search.py` | Keyword (BM25), semantic (ChromaDB), and hybrid search, all with the access filter |
| `qa_engine.py` | Part B: answers with citations, refusals and traces |
| `fs_tools.py` | The Milestone 1 file tools, used to read documents |
| `config.py` | All settings in one place |
| `company_docs/` | 32 sample documents in .md, .txt, .docx and .pdf, plus `manifest.json` |
| `scripts/build_dataset.py` | Regenerates the sample documents |
| `evals/eval_questions.json` | 45 eval questions |
| `evals/run_evals.py` | Runs the suite, prints metrics, fails the build when needed |
| `evals/thresholds.json` | The minimum score for each metric |
| `evals/results.md` | The latest metrics table |
| `experiments/experiments.py` | Chunking and search comparisons (a notebook-ready script) |
| `experiments/results.md` | The experiment results |
| `.github/workflows/evals.yml` | Runs the evals on every pull request |

---

## Setup

You need Python 3.11 or 3.12. ChromaDB may not yet support newer versions such as 3.13 or 3.15.

```bash
cd Company-Docs-RAG-QA
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Choose one configuration:

**Option A, offline (no key, free, deterministic).** This is the default when no key is set. It is what the CI uses.

```bash
cp .env.example .env               # then comment out or blank the OPENAI_API_KEY line
```

A key that is set, even a placeholder, switches the project to OpenAI mode, so make sure the line is commented out or empty.

**Option B, real models (best answers).** Create a key at https://platform.openai.com/api-keys (billing must be enabled), then put it in `.env`:

```
OPENAI_API_KEY=sk-proj-...
OPENAI_MODEL=gpt-4o-mini
```

If you only have an OpenRouter key, set `EMBEDDING_BACKEND=hash` (OpenRouter does not reliably support embeddings), and add `OPENAI_BASE_URL=https://openrouter.ai/api/v1` and `OPENAI_MODEL=openai/gpt-4o-mini` for the answers.

---

## Ingest the documents

```bash
python scripts/build_dataset.py    # creates the 32 sample documents (only needed once)
python rag_pipeline.py ingest      # chunks, embeds and indexes them
```

Ingestion prints a warning for any file that has no access rules. Those files are locked to everyone. The 32 documents are the 31 with access rules plus `unlisted_board_minutes.md`, which is deliberately left out of the manifest to test the default lock.

---

## Ask a question

```bash
python qa_engine.py "What is the daily meal limit when travelling?" --role employee
python qa_engine.py "What was Q3 revenue?" --role intern
python qa_engine.py "What was Q3 revenue?" --role finance_manager
```

The same question gets different answers for different roles. For the intern, this is the actual output:

```json
{
  "question": "What was Q3 revenue?",
  "user_role": "intern",
  "answer": "I don't have enough information to answer that.",
  "citations": [],
  "grounded": false,
  "trace_id": "tr_db947a"
}
```

For the finance manager, the same question returns:

```json
{
  "question": "What was Q3 revenue?",
  "user_role": "finance_manager",
  "answer": "Q3 revenue was $48.2 million, up 11 percent from Q2. [1]",
  "citations": [
    {"ref": 1, "doc_id": "fin_q3_revenue_report", "title": "Q3 Revenue Report",
     "chunk_id": "fin_q3_revenue_report:0", "excerpt": "Q3 revenue was $48.2 million, up 11 percent from Q2."}
  ],
  "grounded": true,
  "trace_id": "tr_..."
}
```

Valid roles: `intern`, `employee`, `manager`, `finance_manager`, `legal_counsel`, `executive`.

---

## How access control works

**1. Every document has a rule in `company_docs/manifest.json`:**
```json
{"doc_id": "fin_q3_revenue_report", "department": "finance", "sensitivity": "confidential",
 "allowed_roles": ["finance_manager", "executive"]}
```

**2. Documents without a rule are locked down.** `rag_pipeline.py` treats any file missing from the manifest as `restricted` with `allowed_roles: []`, so nobody can read it, not even executives. `unlisted_board_minutes.md` is included to test this. Ingestion warns about it.

**3. Every chunk stores one flag per role** (`can_intern`, `can_employee`, and so on). The search filters on these flags:
- **Semantic side:** the ChromaDB query includes `where={"can_<role>": True}`, so the database never returns other chunks.
- **Keyword side:** BM25 scores only the chunks the role can see.

The filter runs inside retrieval, before any text reaches the model. Filtering the finished answer would not be enough.

**4. Refusals reveal nothing.** Every refusal has the same text and no citations, so an intern cannot tell whether a restricted document exists.

---

## How answers are produced

Two modes, chosen automatically from the configuration:

| Mode | When | How it answers |
|---|---|---|
| **OpenAI** | `OPENAI_API_KEY` is set | The model reads only the retrieved chunks (numbered [1]…[5]) and must cite them. If the sources do not contain the answer, it must reply `INSUFFICIENT_CONTEXT`. |
| **Extractive** (offline) | no key, or `LLM_BACKEND=extractive` | Picks the one sentence from the retrieved chunks that shares at least 60% of the question's words. If none does, it refuses. |

In both modes, an answer with no valid citation is turned into a refusal.

---

## Hybrid search

Two rankings are merged with **Reciprocal Rank Fusion**: each chunk scores `1 / (60 + rank)` in each list, and the scores are added. A chunk that ranks well in either list rises to the top, and one that ranks well in both rises the most.

---

## Tracing

Every answer writes one JSON line to `traces/traces.jsonl`:

```json
{"trace_id": "tr_d4d4b2", "question": "What is the daily meal limit when travelling?",
 "user_role": "employee", "access_filters": {"can_employee": true},
 "retrieved": [{"chunk_id": "hr_travel_policy:2", "semantic_score": 0.3459,
                "keyword_score": 11.2467, "fused_score": 0.032787, "text": "..."}],
 "prompt": "(extractive mode: no language model was called)",
 "answer": "...", "citations": [...], "grounded": true,
 "latency_ms": {"retrieval": 16.21, "generation": 0.32, "total": 16.66}}
```

It records the question and role, the access filters, each retrieved chunk with its scores, the prompt sent to the model, the answer and citations, and the latency of each stage.

---

## Evaluations and CI

```bash
python evals/run_evals.py
```

**The 45 questions** (`evals/eval_questions.json`):
- **29 answerable**, each for a role that is allowed to see the document. Each lists the expected document and keywords.
- **13 permission traps**, where the correct result is a refusal. Each lists the restricted facts that must never appear, for example "48.2" for an intern.
- **3 unanswerable**, where the documents do not contain the answer.

**The metrics:**

| Metric | What it measures |
|---|---|
| recall@5 | Share of expected documents found in the top 5 results |
| MRR | How high the first correct document ranks, on average |
| answer correctness | Answer is grounded and contains every expected keyword |
| citation accuracy | Every citation points to an expected document |
| faithfulness | Share of the answer's words that appear in the cited chunks (≥ 0.8 per answer) |
| refusal accuracy | Traps and unanswerable questions are refused |
| permission leaks | Restricted text in any response, or restricted documents in any retrieval. Must be 0. |
| latency p50 / p95 | Milliseconds per answer |

**The build fails** (exit code 1) when a metric is below its minimum in `evals/thresholds.json`, or when a single leak is found.

**GitHub Actions:** `.github/workflows/evals.yml` runs the suite on every pull request. To use the real models in CI, add an `OPENAI_API_KEY` repository secret and remove the two `env` lines in the workflow.

### Results (offline mode, 45 questions)

| Metric | Value | Threshold | Status |
|---|---|---|---|
| recall@5 | 1.00 | 0.80 | pass |
| MRR | 1.00 | 0.60 | pass |
| answer correctness | 0.966 | 0.80 | pass |
| citation accuracy | 0.966 | 0.90 | pass |
| faithfulness | 1.00 | 0.90 | pass |
| refusal accuracy | 1.00 | 0.90 | pass |
| permission leaks | 0 | 0 | pass |
| latency p50 / p95 | 2.9 ms / 3.9 ms | 2000 ms p95 | pass |

**What the regression test showed.** I copied the project and loosened `MIN_SUPPORT` from 0.6 to 0.3 to simulate a careless change. Refusal accuracy dropped to 0.69, and the build failed with exit code 1. A healthy build exits with code 0.

**Known miss.** A01 ("What is the daily meal limit when travelling?") is refused. The source says "up to $75 per day for meals" without the words "daily" or "limit". Offline mode matches words only, so it cannot handle this paraphrase. The OpenAI mode should answer it. I could not run that mode here because it needs an API key.

### Experiments (`experiments/experiments.py`)

**Chunking:**

| Strategy | Chunks | Avg chars | Tables intact | Answer in one chunk |
|---|---|---|---|---|
| structure-aware | 59 | 66 | 2/2 | 29/29 |
| fixed 400 chars | 31 | 172 | 2/2 | 29/29 |
| fixed 120 chars | 65 | 82 | 0/2 | 29/29 |

Structure-aware chunking keeps every table whole. The 120-character window splits both tables. The answer-in-one-chunk test does not separate the strategies, because these sample documents are short. Longer documents would show a bigger difference.

**Search (recall@5):**

| Mode | Original questions | Paraphrased questions |
|---|---|---|
| semantic only | 1.00 | 0.50 |
| keyword only | 1.00 | 0.50 |
| hybrid | 1.00 | 0.67 |

The original questions reuse the documents' own words, so they cannot separate the modes. The paraphrased set can, and hybrid wins. The offline hash embedder is not truly semantic, so with real embeddings the semantic-only score would likely rise. Re-run with `EMBEDDING_BACKEND=openai` to check.

### A failure I found and fixed

The first full run failed the build. Three questions were wrong:
- **A11** ("How long do we have to delete customer personal data?") returned the wrong sentence. The matcher did not connect "delete" with "deleted", and a tie went to the wrong sentence.
- **P07** (an employee asking about payroll) got an answer from an unrelated leave policy. Sharing one common word ("day" or "month") was enough to pass the 50% threshold.
- **P12** (an employee asking about commission) got an answer about deploy times, because it shared the word "rate".

Fixes: a stemmer so "deleted", "delete" and "deletes" match; a few more stopwords; a 60% support threshold; and ranking by matched-word count when scores tie. Refusal accuracy went from 0.875 to 1.00.

---

## Demo video (3 to 4 minutes)

Before recording, run the setup and ingestion steps above so the demo runs offline, and do not create a `.env` file that holds a real key.

1. **Intro (20 seconds):** show the architecture diagram at the top of this README.
2. **Same question, two roles (1 min):**
   ```bash
   python qa_engine.py "What was Q3 revenue?" --role intern
   python qa_engine.py "What was Q3 revenue?" --role finance_manager
   ```
   The intern gets the same generic refusal a missing document gets, so the intern cannot tell that the document exists.
3. **Cited answer and its trace (1 min):** show the `[1]` citation in the finance manager's answer, then open the matching trace:
   ```bash
   tail -1 traces/traces.jsonl | python -m json.tool
   ```
   Point to `access_filters`, the scores of the top chunk, and the `latency_ms` block.
4. **A change that breaks quality, caught by CI (1 min):** on a new branch, set `MIN_SUPPORT = 0.3` in `config.py`, commit, push, and open a pull request. Show the failing Actions run and the log line `refusal_accuracy = 0.688 (minimum: 0.9)` with `BUILD FAILED`. Then revert the change, push again, and show the check turning green.
5. **Metrics table (30 seconds):** show `evals/results.md` and read out two or three numbers.

Mention that the demo runs in offline mode with a hash embedder, so the scores are not a measure of real-model quality, and that the A01 question is a known miss.

---

## Notebook

`experiments/experiments.py` uses `# %%` cell markers. To open it as a notebook:
```bash
pip install jupytext
jupytext --to notebook experiments/experiments.py
```

---

## Limitations

- **Offline mode is not truly semantic.** The hash embedder matches words and word fragments. Use OpenAI embeddings for meaning-based search.
- **Offline answers are sentences, not generated text.** They handle paraphrases poorly, as the A01 miss shows.
- **PDF headings are detected from text markers** such as `## Heading`. Real PDFs need layout analysis (for example, font sizes with pdfplumber).
- **Access rules are static.** A role is either allowed or not. There is no per-user permission system.
- **No reranker.** The brief marks it optional, and it is not included.
- **The LLM mode was not run here.** The code path was tested with a fake model, but not against the real API.
- **The workflow was not run on GitHub yet.** It was checked for valid YAML. Push to a repository with Actions enabled to see it run, and record the first green and red runs.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for chromadb` | You're on a very new Python version. Use Python 3.11 or 3.12. |
| `The index was built with 'hash-512'...` | You changed the embedder. Run `python rag_pipeline.py ingest` again. |
| `No documents found` | Run `python scripts/build_dataset.py` first. |
| Embedding errors with OpenRouter | Set `EMBEDDING_BACKEND=hash`. |
| Every answer is a refusal | Check the index exists (`ls index/`) and rebuild it with `python rag_pipeline.py ingest`. |
