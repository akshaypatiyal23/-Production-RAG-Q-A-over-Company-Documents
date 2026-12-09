"""
fs_tools.py - File system tools that the LLM is allowed to use.

Each tool is a normal Python function that:
  * takes simple inputs (strings and numbers),
  * never raises an error to the caller - it returns a dict with
    "success": True/False so the LLM can read what went wrong,
  * returns plain, JSON-friendly data (dicts, lists, strings, numbers).

Supported resume formats: .pdf, .docx, .txt (and .md for convenience).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _file_info(path: Path) -> dict[str, Any]:
    """Basic metadata shared by several tools."""
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def _extract_text(path: Path) -> tuple[str, dict[str, Any]]:
    """
    Pull plain text out of a PDF, DOCX, or TXT file.
    Returns (text, extra_metadata). Raises an exception on failure;
    the public tools catch it and turn it into a readable error.
    """
    ext = path.suffix.lower()

    if ext in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        return text, {}

    if ext == ".pdf":
        from pypdf import PdfReader  # imported here so txt-only use doesn't need pypdf
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages), {"pages": len(reader.pages)}

    if ext == ".docx":
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        doc = Document(str(path))
        lines, tables = [], 0
        # Walk the document in order so headings and tables keep their position.
        for child in doc.element.body.iterchildren():
            tag = child.tag.split("}")[-1]
            if tag == "p":
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue
                style = para.style.name if para.style is not None else ""
                level = style[len("Heading"):].strip() if style.startswith("Heading") else ""
                if level.isdigit():
                    lines.append("#" * int(level) + " " + text)   # "Heading 2" -> "## text"
                else:
                    lines.append(text)
            elif tag == "tbl":
                tables += 1
                for row in Table(child, doc).rows:
                    lines.append("| " + " | ".join(cell.text.strip() for cell in row.cells) + " |")
                lines.append("")  # blank line ends the table
        return "\n".join(lines), {"tables": tables}

    raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")


def _normalize_extension(extension: str | None) -> str | None:
    """Accept 'pdf', '.pdf', or 'PDF' and return '.pdf'."""
    if not extension:
        return None
    ext = extension.strip().lower()
    if not ext.startswith("."):
        ext = "." + ext
    return ext


# ---------------------------------------------------------------------------
# Tool 1: read_file
# ---------------------------------------------------------------------------

def read_file(filepath: str) -> dict[str, Any]:
    """
    Read a resume (PDF, DOCX, or TXT) and return its text plus metadata.

    Returns on success:
        {"success": True, "content": "...text...", "metadata": {...}}
    Returns on failure:
        {"success": False, "error": "...what went wrong..."}
    """
    try:
        path = Path(filepath).expanduser()
        if not path.exists():
            return {"success": False, "error": f"File not found: {filepath}"}
        if not path.is_file():
            return {"success": False, "error": f"Not a file: {filepath}"}
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {"success": False, "error": f"Unsupported file type '{path.suffix}'."}

        text, extra = _extract_text(path)
        metadata = {**_file_info(path), **extra, "characters": len(text)}
        return {"success": True, "content": text, "metadata": metadata}

    except Exception as exc:  # any unexpected problem becomes a readable message
        return {"success": False, "error": f"Could not read '{filepath}': {exc}"}


# ---------------------------------------------------------------------------
# Tool 2: list_files
# ---------------------------------------------------------------------------

def list_files(directory: str, extension: str | None = None) -> dict[str, Any]:
    """
    List files in a folder, optionally filtered by extension (e.g. '.pdf').

    Returns on success:
        {"success": True, "directory": "...", "count": 3, "files": [{name, path, size_bytes, modified, ...}]}
    """
    try:
        folder = Path(directory).expanduser()
        if not folder.exists():
            return {"success": False, "error": f"Directory not found: {directory}"}
        if not folder.is_dir():
            return {"success": False, "error": f"Not a directory: {directory}"}

        wanted = _normalize_extension(extension)
        files = []
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue  # skip sub-folders
            if wanted and path.suffix.lower() != wanted:
                continue
            files.append(_file_info(path))

        return {"success": True, "directory": str(folder), "count": len(files), "files": files}

    except Exception as exc:
        return {"success": False, "error": f"Could not list '{directory}': {exc}"}


# ---------------------------------------------------------------------------
# Tool 3: write_file
# ---------------------------------------------------------------------------

def write_file(filepath: str, content: str) -> dict[str, Any]:
    """
    Write text to a file. Missing folders are created automatically.
    Existing files are overwritten.

    Returns on success:
        {"success": True, "path": "...", "bytes_written": 123}
    """
    try:
        path = Path(filepath).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)  # create folders if needed
        path.write_text(content, encoding="utf-8")
        return {"success": True, "path": str(path), "bytes_written": len(content.encode("utf-8"))}

    except Exception as exc:
        return {"success": False, "error": f"Could not write '{filepath}': {exc}"}


# ---------------------------------------------------------------------------
# Tool 4: search_in_file
# ---------------------------------------------------------------------------

def search_in_file(filepath: str, keyword: str, context_lines: int = 1) -> dict[str, Any]:
    """
    Case-insensitive keyword search inside a resume.

    Each match includes the matching line and `context_lines` lines
    before and after it, so the LLM can see the surrounding text.

    Returns on success:
        {"success": True, "file": "...", "keyword": "python", "match_count": 2,
         "matches": [{"line_number": 4, "line": "...", "context": "...\\n...\\n..."}]}
    """
    try:
        if not keyword or not keyword.strip():
            return {"success": False, "error": "Keyword must not be empty."}

        result = read_file(filepath)          # reuse the reader so every format works
        if not result["success"]:
            return result

        needle = keyword.strip().lower()
        lines = result["content"].splitlines()
        matches = []
        for index, line in enumerate(lines):
            if needle in line.lower():
                start = max(0, index - context_lines)
                end = min(len(lines), index + context_lines + 1)
                matches.append({
                    "line_number": index + 1,
                    "line": line.strip(),
                    "context": "\n".join(l.strip() for l in lines[start:end]),
                })

        return {
            "success": True,
            "file": result["metadata"]["path"],
            "keyword": keyword,
            "match_count": len(matches),
            "matches": matches,
        }

    except Exception as exc:
        return {"success": False, "error": f"Search failed in '{filepath}': {exc}"}


# Quick manual test: `python fs_tools.py`
if __name__ == "__main__":
    import json
    print(json.dumps(list_files("resumes", ".txt"), indent=2)[:600])
