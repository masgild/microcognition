"""Deterministic PDF ingestion, structural indexing, concept extraction, and caching."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import time
from collections import Counter

from backend.components.knowledge_graph import build_knowledge_graph
from backend.memory import Memory
from backend.schemas.messages import DocumentManifest

_HEADING_RE = re.compile(
    r"^(?:Chapter\s+\d+[:.\s].+|Part\s+[IVX\d]+[:.\s].+|\d+(?:\.\d+){0,2}\s+[A-Z][^\n]{2,70}|[A-Z][A-Za-z0-9 ,:&/-]{4,60})$"
)
_CODE_RE = re.compile(
    r"(?:^|\n)\s*(?:def |class |import |from .+ import |>>> |In \[\d+\]:|return |for .+ in |while |if __name__)"
)
_MATH_RE = re.compile(r"[∑∫√±≤≥≠≈×÷αβγδθλμσπ]|\\frac|\\sum|\\int|\$\$|[a-zA-Z]\s*=\s*[^=\n]{2,30}[+\-*/^]")
_TABLE_RE = re.compile(r"(?m)^(?:\S+[ \t]{2,}){2,}\S+$")
_TERM_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9_+-]{2,24}|[a-z]+_[a-z0-9_]+)\b")
_STOP_TERMS = {
    "The", "This", "That", "These", "Those", "There", "Their", "When", "Where",
    "Which", "While", "With", "From", "Into", "About", "After", "Before", "Under",
    "Above", "Chapter", "Section", "Figure", "Table", "Example", "Note", "Page",
    "Copyright", "Press", "Edition", "All", "Rights", "Reserved", "Introduction",
    "Summary", "Conclusion", "Appendix", "Index", "Contents", "Preface",
}


def _detect_heading(page_text: str) -> str | None:
    for line in page_text.splitlines()[:8]:
        stripped = line.strip()
        if 4 <= len(stripped) <= 75 and _HEADING_RE.match(stripped):
            if not stripped.endswith((".", ",", ";")):
                return stripped
    return None


def _extract_concepts(pages: list[str], sections: list[dict], limit: int = 40) -> list[str]:
    counts: Counter[str] = Counter()
    for sec in sections:
        for term in _TERM_RE.findall(sec["heading"]):
            if term not in _STOP_TERMS and len(term) >= 3:
                counts[term] += 3
    step = max(1, len(pages) // 60)
    for page in pages[::step]:
        for term in _TERM_RE.findall(page):
            if term not in _STOP_TERMS and len(term) >= 3:
                counts[term] += 1
    return [term for term, _ in counts.most_common(limit)]


def _chunk_pages(
    pages: list[str],
    doc_id: str,
    max_chars: int = 2000,
) -> tuple[list[dict], list[dict]]:
    chunks: list[dict] = []
    sections: list[dict] = []
    current_section = "Front Matter"
    buf = ""
    buf_start_page = 1
    buf_end_page = 1

    def flush():
        nonlocal buf
        text = buf.strip()
        if not text:
            buf = ""
            return
        idx = len(chunks)
        chunks.append(
            {
                "chunk_id": f"{doc_id}:c{idx}",
                "source_id": f"{doc_id}:p{buf_start_page}-{buf_end_page}",
                "page_start": buf_start_page,
                "page_end": buf_end_page,
                "section": current_section,
                "has_code": bool(_CODE_RE.search(text)),
                "has_math": bool(_MATH_RE.search(text)),
                "has_table": bool(_TABLE_RE.search(text)),
                "text": text,
            }
        )
        buf = ""

    for page_idx, raw_page in enumerate(pages, start=1):
        page = raw_page.strip()
        if not page:
            continue
        heading = _detect_heading(page)
        if heading and heading != current_section:
            if sections:
                sections[-1]["page_end"] = page_idx - 1
            current_section = heading
            sections.append(
                {"heading": heading, "page_start": page_idx, "page_end": page_idx}
            )

        pieces = [page] if len(page) <= max_chars else [
            page[i : i + max_chars] for i in range(0, len(page), max_chars)
        ]
        for piece in pieces:
            if not buf:
                buf = piece
                buf_start_page = page_idx
                buf_end_page = page_idx
            elif len(buf) + 2 + len(piece) <= max_chars:
                buf += "\n\n" + piece
                buf_end_page = page_idx
            else:
                flush()
                buf = piece
                buf_start_page = page_idx
                buf_end_page = page_idx
    flush()
    if sections:
        sections[-1]["page_end"] = len(pages)
    return chunks, sections


def _build_knowledge(
    manifest_sections: list[dict],
    concepts: list[str],
    chunks: list[dict],
) -> dict:
    code_chunks = sum(1 for c in chunks if c["has_code"])
    math_chunks = sum(1 for c in chunks if c["has_math"])
    table_chunks = sum(1 for c in chunks if c["has_table"])
    strategies = ["schema_validation", "grounding_check", "semantic_relevance"]
    if code_chunks > 0:
        strategies.insert(0, "python_sandbox_execution")
    if math_chunks > 0:
        strategies.insert(0, "deterministic_math_check")
    return {
        "major_subjects": [s["heading"] for s in manifest_sections[:12]],
        "concepts": concepts[:25],
        "practical_skills": [
            s["heading"] for s in manifest_sections if len(s["heading"].split()) >= 2
        ][:10],
        "code_available": code_chunks > 0,
        "code_chunk_count": code_chunks,
        "math_content": math_chunks > 0,
        "math_chunk_count": math_chunks,
        "table_chunk_count": table_chunks,
        "total_chunks": len(chunks),
        "verification_strategies": strategies,
    }


def ingest_pdf(pdf_bytes: bytes, filename: str, memory: Memory) -> dict:
    """Parse, index, and cache a PDF document deterministically."""
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("Uploaded file is not a valid PDF document.")

    doc_hash = hashlib.sha256(pdf_bytes).hexdigest()
    cached = memory.get_document_cache(doc_hash)
    if cached is not None:
        return {**cached, "cached": True}

    doc_id = doc_hash[:12]
    if sys.platform == "emscripten":
        from io import BytesIO
        from pypdf import PdfReader

        try:
            raw_text = "\f".join(page.extract_text() or "" for page in PdfReader(BytesIO(pdf_bytes)).pages) + "\f"
        except Exception as err:
            raise ValueError("The browser could not read this PDF.") from err
    else:
        try:
            proc = subprocess.run(
                ["pdftotext", "-layout", "-", "-"],
                input=pdf_bytes,
                capture_output=True,
                timeout=120,
            )
        except FileNotFoundError as err:
            raise RuntimeError("PDF text extractor (pdftotext) is not installed.") from err
        except subprocess.TimeoutExpired as err:
            raise ValueError("PDF text extraction timed out.") from err

        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", errors="replace").strip() or "Failed to parse PDF."
            raise ValueError(detail)

        raw_text = proc.stdout.decode("utf-8", errors="replace")
    raw_pages = raw_text.split("\f")
    pages = [p.strip() for p in raw_pages if p.strip()]
    total_chars = sum(len(p) for p in pages)

    if not pages or (len(pages) > 0 and total_chars / max(1, len(pages)) < 15):
        manifest = DocumentManifest(
            id=doc_id,
            hash=doc_hash,
            filename=filename,
            pages=max(1, len(raw_pages) - 1),
            index_status="failed",
            ocr_needed=True,
            metadata={"reason": "Scanned or image-heavy PDF detected; OCR required."},
        )
        return {
            "manifest": manifest.model_dump(),
            "chunks": [],
            "cached": False,
            "ocr_needed": True,
        }

    chunks, sections = _chunk_pages(pages, doc_id)
    concepts = _extract_concepts(pages, sections)
    knowledge = _build_knowledge(sections, concepts, chunks)
    manifest = DocumentManifest(
        id=doc_id,
        hash=doc_hash,
        filename=filename,
        pages=len(pages),
        index_status="complete",
        ocr_needed=False,
        sections=sections,
        concepts=concepts,
        knowledge=knowledge,
        metadata={
            "total_chars": total_chars,
            "total_chunks": len(chunks),
            "copyright_notice": "Source text may be copyrighted; export tracks provenance and avoids verbatim bulk reproduction.",
        },
    )
    kg = build_knowledge_graph(manifest.model_dump(), chunks)
    payload = {
        "manifest": manifest.model_dump(),
        "chunks": chunks,
        "knowledge_graph": kg.model_dump(),
        "cached": False,
        "ocr_needed": False,
    }
    memory.save_document_cache(doc_hash, payload, time.time())
    return payload

