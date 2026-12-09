"""
search.py - Finds the chunks that best match a question, for ONE user role.

Three ways to rank chunks:
  semantic : by meaning (vectors stored in ChromaDB)
  keyword  : by words (BM25, a classic word-matching formula)
  hybrid   : both rankings merged with Reciprocal Rank Fusion (RRF)

ACCESS CONTROL happens here, inside the search:
  * ChromaDB is asked only for chunks whose metadata says can_<role> = True
  * BM25 scores only the chunks that the role is allowed to see
Restricted text never reaches the scoring step, so it can never reach the model.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import chromadb

from config import ROLES, TOP_K, RRF_K
from embeddings import get_embedder

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for",
    "by", "with", "from", "and", "or", "what", "which", "who", "when", "where", "how", "why",
    "does", "do", "did", "can", "could", "should", "would", "will", "it", "its", "this", "that",
    "i", "we", "you", "they", "my", "our", "your", "per", "as", "about", "if", "not", "no",
    "there", "any", "me", "us", "have", "has", "had", "many", "much",
}


def _stem(word):
    """A very simple stemmer: 'deleted', 'delete' and 'deletes' all become 'delet'."""
    if len(word) > 4:
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and not word.endswith("ss") and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
    elif len(word) == 4 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]                              # 'days' -> 'day'
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]                              # 'rate' -> 'rat', same as 'rates'
    return word


def tokenize(text):
    """Lowercase words and numbers, drop stopwords, and reduce words to a simple stem."""
    return [_stem(w) for w in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower()) if w not in STOPWORDS]


class BM25:
    """Scores how well each chunk matches the query words, favouring rare, repeated words."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = (sum(self.lengths) / len(docs)) if docs else 1.0
        n = len(docs)
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens, candidates):
        """Score only the chunk numbers in `candidates`. Returns {chunk_number: score}."""
        scores = {}
        for i in candidates:
            total, counts, length = 0.0, self.tf[i], self.lengths[i]
            for term in set(query_tokens):
                f = counts.get(term, 0)
                if f:
                    norm = f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
                    total += self.idf[term] * norm
            if total > 0:
                scores[i] = total
        return scores


class IndexBundle:
    """Everything the search needs, loaded from the index folder."""

    def __init__(self, index_dir):
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
        self.chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        self.id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}

        self.embedder = get_embedder()
        if self.embedder.name != meta["embedder"]:
            raise RuntimeError(
                f"The index was built with '{meta['embedder']}' but the current embedder is "
                f"'{self.embedder.name}'. Run: python rag_pipeline.py ingest")

        self.bm25 = BM25([tokenize(c["embed_text"]) for c in self.chunks])
        client = chromadb.PersistentClient(path=str(index_dir / "chroma"))
        self.collection = client.get_collection("company_docs")


def search(query, role, index, mode="hybrid", k=TOP_K):
    """
    Return the top-k chunks for this question and role.
    mode: "hybrid" (default), "semantic" or "keyword". The other modes exist for the experiments.
    """
    if role not in ROLES:
        raise ValueError(f"Unknown role '{role}'")
    if mode not in {"hybrid", "semantic", "keyword"}:
        raise ValueError(f"Unknown search mode '{mode}'")

    field = f"can_{role}"
    # ACCESS FILTER (keyword side): only chunks this role may read are candidates.
    allowed = [i for i, c in enumerate(index.chunks) if c["meta"].get(field) is True]
    if not allowed:
        return []

    # Keyword ranking over the allowed chunks only.
    keyword_scores = {}
    if mode in ("hybrid", "keyword"):
        keyword_scores = index.bm25.score(tokenize(query), allowed)
    keyword_rank = sorted(keyword_scores, key=keyword_scores.get, reverse=True)[: k * 4]

    # Semantic ranking. The access filter is part of the database query itself.
    semantic_rank, semantic_sim = [], {}
    if mode in ("hybrid", "semantic"):
        query_vector = index.embedder.embed([query])[0]
        result = index.collection.query(
            query_embeddings=[query_vector],
            n_results=k * 4,
            where={field: True},                      # ACCESS FILTER (semantic side)
        )
        for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
            i = index.id_to_idx[chunk_id]
            semantic_rank.append(i)
            semantic_sim[i] = 1.0 - distance          # cosine distance -> similarity

    # Merge the rankings with Reciprocal Rank Fusion: a chunk ranked high in either list rises.
    rankings = []
    if mode in ("hybrid", "semantic"):
        rankings.append(semantic_rank)
    if mode in ("hybrid", "keyword"):
        rankings.append(keyword_rank)
    fused = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:k]

    hits = []
    for i in top:
        chunk = index.chunks[i]
        hits.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "heading_path": chunk["heading_path"],
            "text": chunk["text"],
            "semantic_rank": semantic_rank.index(i) + 1 if i in semantic_rank else None,
            "semantic_score": round(semantic_sim[i], 4) if i in semantic_sim else None,
            "keyword_rank": keyword_rank.index(i) + 1 if i in keyword_rank else None,
            "keyword_score": round(keyword_scores[i], 4) if i in keyword_scores else None,
            "fused_score": round(fused[i], 6),
        })
    return hits
