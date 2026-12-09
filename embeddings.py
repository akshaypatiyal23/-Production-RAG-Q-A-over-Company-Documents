"""
embeddings.py - Turns text into lists of numbers (vectors).

Two options:
  OpenAIEmbedder : real semantic embeddings. Needs OPENAI_API_KEY.
  HashEmbedder   : offline fallback so the project runs without any key.
                   It is NOT truly semantic. It only matches shared words and
                   word fragments. Good for testing, not for quality claims.
"""
import hashlib
import math
import re

from config import EMBEDDING_BACKEND, OPENAI_EMBED_MODEL


class HashEmbedder:
    name = "hash-512"
    dim = 512

    def embed(self, texts):
        return [self._vector(text) for text in texts]

    def _vector(self, text):
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            self._add(vec, "w:" + word, 1.0)              # the whole word
            padded = f"<{word}>"
            for i in range(len(padded) - 2):              # every 3-letter fragment
                self._add(vec, "c:" + padded[i:i + 3], 0.5)
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def _add(self, vec, key, weight):
        h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)  # stable across runs
        sign = 1.0 if (h >> 1) & 1 else -1.0
        vec[h % self.dim] += sign * weight


class OpenAIEmbedder:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()                            # reads OPENAI_API_KEY from the environment
        self.name = f"openai-{OPENAI_EMBED_MODEL}"

    def embed(self, texts):
        vectors = []
        for start in range(0, len(texts), 100):           # send in batches of 100
            response = self.client.embeddings.create(
                model=OPENAI_EMBED_MODEL, input=texts[start:start + 100])
            vectors.extend(item.embedding for item in response.data)
        return vectors


def get_embedder():
    return OpenAIEmbedder() if EMBEDDING_BACKEND == "openai" else HashEmbedder()
