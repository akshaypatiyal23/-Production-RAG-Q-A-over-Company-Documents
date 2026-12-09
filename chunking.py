"""
chunking.py - Splits a document into chunks.

Two strategies:
  chunk_structured : keeps headings, sections and tables intact (used by the project)
  chunk_fixed      : cuts every N characters, ignoring structure (used only to compare)
"""
import re

from config import CHUNK_MAX_CHARS, FIXED_CHUNK_CHARS

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")   # "## Meals" -> level 2, title "Meals"


def _blocks(lines):
    """Group lines into blocks. Each table is one block, and each paragraph is one block."""
    blocks, current, current_kind = [], [], None
    for raw in lines:
        line = raw.strip()
        if not line:                                  # a blank line ends the current block
            if current:
                blocks.append((current_kind, "\n".join(current)))
            current, current_kind = [], None
            continue
        kind = "table" if line.startswith("|") else "text"
        if current and kind != current_kind:          # switching between text and table
            blocks.append((current_kind, "\n".join(current)))
            current = []
        current_kind = kind
        current.append(line)
    if current:
        blocks.append((current_kind, "\n".join(current)))
    return blocks


def chunk_structured(text, doc_title, max_chars=CHUNK_MAX_CHARS):
    """Return a list of (heading_path, chunk_text). Example heading_path: ['Travel Policy', 'Meals']."""
    # Step 1: split the document into sections, remembering each section's heading path.
    sections = []          # list of (heading_path, body_lines)
    stack = []             # headings currently open, as (level, title)
    body = []
    path = [doc_title]
    for line in text.splitlines():
        match = HEADING.match(line.strip())
        if match:
            level, title = len(match.group(1)), match.group(2).strip()
            if title.lower() == doc_title.lower():
                continue                              # the document's own title is not a section
            sections.append((path, body))
            body = []
            while stack and stack[-1][0] >= level:    # close headings at the same or deeper level
                stack.pop()
            stack.append((level, title))
            path = [doc_title] + [t for _, t in stack]
        else:
            body.append(line)
    sections.append((path, body))

    # Step 2: inside each section, pack blocks into chunks. A block is never split,
    # so a table always stays in one piece.
    chunks = []
    for heading_path, lines in sections:
        current = ""
        for _kind, block in _blocks(lines):
            if current and len(current) + len(block) + 2 > max_chars:
                chunks.append((heading_path, current))
                current = ""
            current = block if not current else current + "\n\n" + block
        if current:
            chunks.append((heading_path, current))
    return chunks


def chunk_fixed(text, size=FIXED_CHUNK_CHARS):
    """Cut the text every `size` characters. Ignores headings and tables on purpose."""
    flat = " ".join(text.split())
    return [flat[i:i + size] for i in range(0, len(flat), size)]
