"""
rag_pipeline.py - Part A: turns the folder of company documents into a searchable,
access-controlled index.

Run it once, and again whenever the documents change:
    python rag_pipeline.py ingest

What it does, step by step:
  1. Reads each document with the Milestone 1 file tools (fs_tools.read_file)
  2. Splits it into chunks by headings and tables (chunking.py)
  3. Attaches access metadata to every chunk (who may read it)
  4. Creates an embedding (a list of numbers) for every chunk
  5. Stores the embeddings in ChromaDB, and the chunks in index/chunks.json
"""
import json
import shutil
import sys
import time
from datetime import datetime

import chromadb

import fs_tools
from chunking import chunk_structured
from config import DOCS_DIR, MANIFEST_PATH, INDEX_DIR, ROLES, SUPPORTED_EXTENSIONS
from embeddings import get_embedder

# A document with no access rules gets the MOST RESTRICTIVE setting:
# nobody is allowed to read it, not even executives. Access must be granted on purpose.
DEFAULT_ACCESS = {"sensitivity": "restricted", "allowed_roles": []}


def load_manifest():
    """Read manifest.json: a dictionary of file name -> access rules."""
    if not MANIFEST_PATH.exists():
        return {}
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {entry["file"]: entry for entry in data["documents"]}


def read_text(path):
    """Use the Milestone 1 tool to get the text of a PDF, DOCX, TXT or MD file."""
    result = fs_tools.read_file(str(path))
    if not result["success"]:
        raise RuntimeError(result["error"])
    return result["content"]


def build_chunks(docs_dir=DOCS_DIR):
    """Return (chunks, unlisted_files). Each chunk is a dictionary ready for the index."""
    manifest = load_manifest()
    chunks, unlisted = [], []

    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        entry = manifest.get(path.name)
        if entry is None:                                  # no rules declared -> most restrictive
            unlisted.append(path.name)
            entry = {"doc_id": path.stem, "title": path.stem.replace("_", " ").title(),
                     "department": "unknown", **DEFAULT_ACCESS}

        roles = entry["allowed_roles"]
        for n, (heading_path, body) in enumerate(chunk_structured(read_text(path), entry["title"])):
            context = " > ".join(heading_path)            # e.g. "Travel Policy > Meals"
            meta = {
                "doc_id": entry["doc_id"],
                "title": entry["title"],
                "department": entry.get("department", "unknown"),
                "sensitivity": entry["sensitivity"],
                "heading_path": context,
                "chunk_index": n,
                "allowed_roles": ",".join(roles) if roles else "none",
            }
            # One true/false flag per role. The search filters on these flags.
            for role in ROLES:
                meta[f"can_{role}"] = role in roles

            chunks.append({
                "chunk_id": f"{entry['doc_id']}:{n}",
                "doc_id": entry["doc_id"],
                "title": entry["title"],
                "heading_path": context,
                "text": body,                              # what the model reads and what gets cited
                "embed_text": f"{context}\n{body}",        # heading context is included in the search text
                "meta": meta,
            })
    return chunks, unlisted


def ingest():
    started = time.time()
    chunks, unlisted = build_chunks()
    if not chunks:
        raise SystemExit(f"No documents found in {DOCS_DIR}. Run: python scripts/build_dataset.py")

    embedder = get_embedder()
    vectors = embedder.embed([c["embed_text"] for c in chunks])

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)                           # start from a clean index
    INDEX_DIR.mkdir(parents=True)

    client = chromadb.PersistentClient(path=str(INDEX_DIR / "chroma"))
    collection = client.create_collection("company_docs", metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[c["meta"] for c in chunks],
    )

    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    info = {
        "embedder": embedder.name,
        "documents": len({c["doc_id"] for c in chunks}),
        "chunks": len(chunks),
        "unlisted_files": unlisted,
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    (INDEX_DIR / "index_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"Indexed {info['documents']} documents into {info['chunks']} chunks "
          f"using '{embedder.name}' in {time.time() - started:.1f}s")
    if unlisted:
        print("WARNING - these files have no access rules and were locked to everyone:", ", ".join(unlisted))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "ingest":
        ingest()
    else:
        print("Usage: python rag_pipeline.py ingest")
