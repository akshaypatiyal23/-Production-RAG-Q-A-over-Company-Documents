"""
config.py - All settings in one place.

Change a value here, or in your .env file, instead of editing the other files.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # reads OPENAI_API_KEY and friends from .env, if it exists

DOCS_DIR = ROOT / "company_docs"             # the source documents
MANIFEST_PATH = DOCS_DIR / "manifest.json"   # who may read each document
INDEX_DIR = ROOT / "index"                   # the saved search index
TRACE_PATH = ROOT / "traces" / "traces.jsonl"

# Every role that exists in the company. Access rules use these exact names.
ROLES = ["intern", "employee", "manager", "finance_manager", "legal_counsel", "executive"]

TOP_K = 5                                    # chunks returned per search
RRF_K = 60                                   # constant used when merging two rankings
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "1200"))  # largest structure-aware chunk
FIXED_CHUNK_CHARS = 400                      # fixed-size chunks (only for the experiment)
MIN_SUPPORT = 0.3                            # extractive answers: share of question words a sentence must contain

# "openai" needs OPENAI_API_KEY. "hash" and "extractive" run fully offline.
_HAS_KEY = bool(os.getenv("OPENAI_API_KEY"))
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "openai" if _HAS_KEY else "hash")
LLM_BACKEND = os.getenv("LLM_BACKEND", "openai" if _HAS_KEY else "extractive")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

REFUSAL = "I don't have enough information to answer that."
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
