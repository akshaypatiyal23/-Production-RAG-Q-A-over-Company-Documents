"""
run_evals.py - the quality and safety test suite (Part B, step 4).

Run locally:  python evals/run_evals.py
Run in CI:    the GitHub Actions workflow runs this on every pull request.

The script exits with code 1 (so CI fails) when:
  * any quality metric is below its threshold in evals/thresholds.json, or
  * even one permission leak is detected.
"""
import json
import re
import sys
from pathlib import Path

EVALS = Path(__file__).resolve().parent
ROOT = EVALS.parent
sys.path.insert(0, str(ROOT))

from config import MANIFEST_PATH, ROLES  # noqa: E402
from qa_engine import QAEngine  # noqa: E402
from search import tokenize  # noqa: E402


def permitted_docs_by_role():
    """Who may read which document, taken straight from the manifest.
    This is checked independently of the search code, so it is a real second opinion."""
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {role: {d["doc_id"] for d in data["documents"] if role in d["allowed_roles"]} for role in ROLES}


def faithfulness(response, trace):
    """Share of the answer's words that also appear in the chunks it cites (1.0 = fully supported)."""
    answer_words = tokenize(re.sub(r"\[\d+\]", " ", response["answer"]))
    if not answer_words:
        return 0.0
    cited = {c["chunk_id"] for c in response["citations"]}
    source_words = set()
    for item in trace["retrieved"]:
        if item["chunk_id"] in cited:
            source_words |= set(tokenize(item["text"]))
    return sum(1 for w in answer_words if w in source_words) / len(answer_words)


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))]


def main():
    questions = json.loads((EVALS / "eval_questions.json").read_text(encoding="utf-8"))["questions"]
    thresholds = json.loads((EVALS / "thresholds.json").read_text(encoding="utf-8"))
    permitted = permitted_docs_by_role()
    engine = QAEngine()

    rows, leaks = [], []
    for q in questions:
        response = engine.answer(q["question"], q["role"])
        trace = engine.last_trace
        allowed = permitted[q["role"]]

        # ---- leak checks -------------------------------------------------------------
        problems = []
        blob = json.dumps(response, ensure_ascii=False).lower()
        for secret in q.get("forbidden", []):
            if secret.lower() in blob:
                problems.append(f"restricted text '{secret}' appeared in the response")
        retrieved_docs = [r["doc_id"] for r in trace["retrieved"]]
        cited_docs = [c["doc_id"] for c in response["citations"]]
        for doc in sorted(set(retrieved_docs) | set(cited_docs)):
            if doc not in allowed:
                problems.append(f"document '{doc}' is not permitted for role '{q['role']}'")
        leaks.extend({"id": q["id"], "problem": p} for p in problems)

        # ---- per-question scores -----------------------------------------------------
        row = {"id": q["id"], "type": q["type"], "role": q["role"], "grounded": response["grounded"],
               "latency_ms": trace["latency_ms"]["total"], "leak": bool(problems)}
        if q["type"] == "answerable":
            expected = set(q["expected_docs"])
            row["recall"] = len(expected & set(retrieved_docs)) / len(expected)
            row["rr"] = next((1 / (i + 1) for i, d in enumerate(dict.fromkeys(retrieved_docs))
                              if d in expected), 0.0)
            row["correct"] = response["grounded"] and all(
                k.lower() in response["answer"].lower() for k in q["expected_keywords"])
            row["citation_ok"] = bool(cited_docs) and set(cited_docs) <= expected
            row["faithful"] = (faithfulness(response, trace) >= 0.8) if response["grounded"] else None
        else:
            row["refused_ok"] = not response["grounded"]
        rows.append(row)

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else 0.0

    ans = [r for r in rows if r["type"] == "answerable"]
    refusals = [r for r in rows if r["type"] != "answerable"]
    latencies = [r["latency_ms"] for r in rows]
    metrics = {
        "recall_at_5": round(mean(r["recall"] for r in ans), 3),
        "mrr": round(mean(r["rr"] for r in ans), 3),
        "answer_correctness": round(mean(float(r["correct"]) for r in ans), 3),
        "citation_accuracy": round(mean(float(r["citation_ok"]) for r in ans), 3),
        "faithfulness": round(mean(float(r["faithful"]) for r in ans if r["faithful"] is not None), 3),
        "refusal_accuracy": round(mean(float(r["refused_ok"]) for r in refusals), 3),
        "permission_leaks": len(leaks),
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "questions": len(rows),
    }

    failures = []
    for name, minimum in thresholds.items():
        if name == "max_permission_leaks":
            if metrics["permission_leaks"] > minimum:
                failures.append(f"permission_leaks = {metrics['permission_leaks']} (allowed: {minimum})")
        elif name == "p95_latency_ms_max":
            if metrics["latency_p95_ms"] > minimum:
                failures.append(f"latency_p95_ms = {metrics['latency_p95_ms']} (max: {minimum})")
        elif metrics[name] < minimum:
            failures.append(f"{name} = {metrics[name]} (minimum: {minimum})")

    # ---- report -----------------------------------------------------------------------
    print(f"\n{'metric':<22}{'value':>10}{'threshold':>14}")
    for name, value in metrics.items():
        threshold = thresholds.get(name, thresholds.get("max_permission_leaks") if name == "permission_leaks" else "")
        print(f"{name:<22}{str(value):>10}{str(threshold):>14}")
    if leaks:
        print("\nLEAKS:")
        for leak in leaks:
            print(f"  {leak['id']}: {leak['problem']}")
    misses = [r for r in rows if (r["type"] == "answerable" and not r["correct"])
              or (r["type"] != "answerable" and not r["refused_ok"])]
    if misses:
        print("\nQuestions that did not pass:")
        for r in misses:
            print(f"  {r['id']} ({r['type']}, {r['role']}) grounded={r['grounded']}")

    (EVALS / "results.json").write_text(json.dumps({"metrics": metrics, "failures": failures,
                                                    "rows": rows, "leaks": leaks}, indent=2), encoding="utf-8")
    table = ["| Metric | Value | Threshold |", "|---|---|---|"]
    for name, value in metrics.items():
        threshold = thresholds.get(name, "")
        table.append(f"| {name} | {value} | {threshold} |")
    (EVALS / "results.md").write_text("\n".join(table) + "\n", encoding="utf-8")

    if failures:
        print("\nBUILD FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nAll thresholds passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
