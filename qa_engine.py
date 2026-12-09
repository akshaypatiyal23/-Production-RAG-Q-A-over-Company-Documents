"""
qa_engine.py - Part B: answers a question for a given user role.

Every answer:
  * comes only from chunks the role is allowed to read (filtered inside the search)
  * cites the doc_id and chunk_id behind each claim
  * is refused ("I don't have enough information") when the sources do not support it
  * leaves one trace in traces/traces.jsonl, returned as trace_id

Usage:
    python qa_engine.py "What is the daily meal limit when travelling?" --role employee
"""
import argparse
import json
import re
import time
import uuid
from pathlib import Path

from config import ROLES, TRACE_PATH, INDEX_DIR, REFUSAL, MIN_SUPPORT, LLM_BACKEND, OPENAI_CHAT_MODEL, TOP_K
from search import IndexBundle, search, tokenize

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _ms(since):
    return round((time.perf_counter() - since) * 1000, 2)


def split_sentences(text):
    """Break a chunk into sentences. Table rows are kept whole."""
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|"):
            sentences.append(line)
        else:
            sentences.extend(s.strip() for s in SENTENCE_SPLIT.split(line) if len(s.strip()) > 8)
    return sentences


def extractive_answer(question, hits):
    """
    Offline answer mode (no language model). It picks the single sentence from the
    retrieved chunks that shares the most words with the question. If no sentence
    shares at least MIN_SUPPORT of the question words, it returns nothing (a refusal).
    """
    question_terms = set(tokenize(question))
    if not question_terms:
        return None, []
    best = None
    for ref, hit in enumerate(hits, start=1):
        for sentence in split_sentences(hit["text"]):
            matched = len(question_terms & set(tokenize(sentence)))
            support = matched / len(question_terms)
            # Rank by share of question words matched, then by how many words matched.
            rank = (support, matched)
            if support >= MIN_SUPPORT and (best is None or rank > best[0]):
                best = (rank, ref, sentence)
    if best is None:
        return None, []
    _, ref, sentence = best
    return f"{sentence} [{ref}]", [(ref, sentence)]


def _refusal(question, role, trace_id):
    # The refusal text is identical for every reason, so it never reveals restricted documents.
    return {"question": question, "user_role": role, "answer": REFUSAL,
            "citations": [], "grounded": False, "trace_id": trace_id}


class QAEngine:
    def __init__(self, index_dir=INDEX_DIR, trace_path=TRACE_PATH):
        self.index = IndexBundle(Path(index_dir))
        self.trace_path = Path(trace_path)
        self.llm = None
        if LLM_BACKEND == "openai":
            from openai import OpenAI
            self.llm = OpenAI()
        self.last_trace = None

    def answer(self, question, user_role):
        started = time.perf_counter()
        trace_id = "tr_" + uuid.uuid4().hex[:6]
        trace = {"trace_id": trace_id, "question": question, "user_role": user_role,
                 "access_filters": {}, "retrieved": [], "prompt": None,
                 "answer": None, "citations": [], "grounded": False, "latency_ms": {}}

        if user_role not in ROLES:
            return self._finish(trace, _refusal(question, user_role, trace_id), started)

        # STEP 1: retrieve. The access filter is applied inside the search.
        trace["access_filters"] = {f"can_{user_role}": True}
        t0 = time.perf_counter()
        hits = search(question, user_role, self.index, mode="hybrid", k=TOP_K)
        trace["latency_ms"]["retrieval"] = _ms(t0)
        trace["retrieved"] = [{
            "rank": rank, "chunk_id": h["chunk_id"], "doc_id": h["doc_id"],
            "semantic_rank": h["semantic_rank"], "semantic_score": h["semantic_score"],
            "keyword_rank": h["keyword_rank"], "keyword_score": h["keyword_score"],
            "fused_score": h["fused_score"], "text": h["text"],
        } for rank, h in enumerate(hits, start=1)]

        if not hits:
            return self._finish(trace, _refusal(question, user_role, trace_id), started)

        # STEP 2: generate an answer from those chunks only.
        t1 = time.perf_counter()
        excerpts = {}
        if self.llm is not None:
            text, refs, prompt = self._llm_answer(question, hits)
            trace["prompt"] = prompt
        else:
            text, support = extractive_answer(question, hits)
            refs = [ref for ref, _ in support]
            excerpts = dict(support)
            trace["prompt"] = "(extractive mode: no language model was called)"
        trace["latency_ms"]["generation"] = _ms(t1)

        # STEP 3: refuse unless the answer is supported by at least one citation.
        if not text or not refs:
            return self._finish(trace, _refusal(question, user_role, trace_id), started)

        citations = []
        for ref in refs:
            hit = hits[ref - 1]
            citations.append({
                "ref": ref,
                "doc_id": hit["doc_id"],
                "title": hit["title"],
                "chunk_id": hit["chunk_id"],
                "excerpt": excerpts.get(ref, hit["text"][:240]),
            })
        response = {"question": question, "user_role": user_role, "answer": text,
                    "citations": citations, "grounded": True, "trace_id": trace_id}
        trace["citations"] = citations
        return self._finish(trace, response, started)

    def _llm_answer(self, question, hits):
        sources = "\n\n".join(f"[{i}] {h['title']} > {h['heading_path']}\n{h['text']}"
                              for i, h in enumerate(hits, start=1))
        system = ("You answer questions about company documents. Use ONLY the numbered sources. "
                  "Put the source number after each claim, like [1]. If the sources do not contain "
                  "the answer, reply with exactly: INSUFFICIENT_CONTEXT")
        user = f"Sources:\n{sources}\n\nQuestion: {question}"
        prompt = f"SYSTEM:\n{system}\n\nUSER:\n{user}"
        reply = self.llm.chat.completions.create(
            model=OPENAI_CHAT_MODEL, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        text = (reply.choices[0].message.content or "").strip()
        if not text or text.startswith("INSUFFICIENT_CONTEXT"):
            return None, [], prompt
        refs = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        return text, refs, prompt

    def _finish(self, trace, response, started):
        trace["latency_ms"]["total"] = _ms(started)
        trace["answer"] = response["answer"]
        trace["grounded"] = response["grounded"]
        self.last_trace = trace
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
        return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a question about the company documents.")
    parser.add_argument("question")
    parser.add_argument("--role", default="employee", choices=ROLES)
    args = parser.parse_args()
    print(json.dumps(QAEngine().answer(args.question, args.role), indent=2, ensure_ascii=False))
