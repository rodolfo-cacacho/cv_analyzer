"""
Extract plain text from a PDF given as raw bytes using PyMuPDF (fitz).

Entry points:
  extract_text(pdf_bytes)        -> (text, num_pages)   — native PDF text layer
  is_scanned(text, num_pages)    -> bool                — heuristic for image-only PDFs
  extract_text_vision(pdf_bytes) -> str                 — vision-LLM OCR fallback
  select_best_pdf(pdfs)          -> (bytes, filename, text, num_pages)
  classify_and_extract_pdf(...)  -> dict                — per-PDF vision classify + route
  build_candidate_document_text(pdfs, email_body) -> (primary_bytes, combined_text, ocr_used)
  render_pdf_pages(pdf_bytes)    -> list[PNG bytes]
"""

from __future__ import annotations

import base64
import json
import logging
import re
import sys
from typing import Optional

logger = logging.getLogger("applicant_evaluator.cv_extractor")

# Below this average char-per-page count we treat the PDF as scanned/image-only.
_SCAN_CHARS_PER_PAGE = 80
# Cap vision-OCR pages to bound latency/cost on long scanned documents.
_OCR_MAX_PAGES = 6
# Document kinds the vision classifier may return.
_DOC_KINDS = {"cv", "cover_letter", "certificate", "transcript", "photo", "other"}
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_text(pdf_bytes: bytes) -> tuple[str, int]:
    """
    Extract the full text from PDF bytes (no truncation).

    Returns:
        (text, num_pages). Returns ("", 0) on any extraction error.
    """
    if not pdf_bytes:
        return "", 0

    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.error("PyMuPDF (fitz) is not installed. Run: pip install pymupdf")
        return "", 0

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages_text: list[str] = []
        for page in doc:
            pages_text.append(page.get_text())
        num_pages = doc.page_count
        doc.close()
        return "\n".join(pages_text).strip(), num_pages
    except Exception as exc:
        logger.warning("Failed to extract text from PDF: %s", exc)
        return "", 0


def is_scanned(text: str, num_pages: int) -> bool:
    """True when a PDF has too little text per page to be a real text layer."""
    return num_pages > 0 and (len(text) / num_pages) < _SCAN_CHARS_PER_PAGE


def select_best_pdf(
    pdfs: list[tuple[bytes, str]],
) -> tuple[Optional[bytes], str, str, int]:
    """
    Choose the most likely CV among multiple PDF attachments.

    Extracts text from each once and returns the PDF with the most text (a full
    CV beats a one-page cover letter), along with that already-extracted text and
    page count so the caller need not re-extract. Falls back to the first PDF when
    none yield text (e.g. all scanned).

    Returns (bytes, filename, text, num_pages); (None, "", "", 0) if no PDFs.
    """
    if not pdfs:
        return None, "", "", 0

    best: Optional[tuple[bytes, str, str, int]] = None
    for pdf_bytes, filename in pdfs:
        text, num_pages = extract_text(pdf_bytes)
        if best is None or len(text) > len(best[2]):
            best = (pdf_bytes, filename, text, num_pages)
    return best  # type: ignore[return-value]


def extract_text_vision(
    pdf_bytes: bytes,
    model: Optional[str] = None,
    max_pages: int = _OCR_MAX_PAGES,
) -> str:
    """
    OCR a scanned PDF by sending rendered page images to a vision LLM (Gemma).

    Renders each page to PNG, asks the model to transcribe verbatim, and joins
    the per-page transcriptions. Returns "" if rendering fails or the model is
    unreachable (caller keeps whatever native text it had).
    """
    pages = render_pdf_pages(pdf_bytes, zoom=2.0)
    if not pages:
        return ""

    try:
        from langchain_core.messages import HumanMessage

        from pipeline.evaluator import DEFAULT_VISION_MODEL, build_vision_llm
    except Exception as exc:  # pragma: no cover - import guard
        logger.error("Vision OCR unavailable (import failed): %s", exc)
        return ""

    llm = build_vision_llm(model or DEFAULT_VISION_MODEL)
    transcripts: list[str] = []
    total = min(len(pages), max_pages)
    if len(pages) > max_pages:
        logger.warning(
            "Scanned PDF has %d pages; OCR limited to first %d.", len(pages), max_pages
        )

    for idx, png in enumerate(pages[:max_pages], 1):
        b64 = base64.b64encode(png).decode("ascii")
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Transcribe ALL text from this CV page verbatim, preserving "
                        "reading order and structure. Output only the transcribed text."
                    ),
                },
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        )
        try:
            resp = llm.invoke([message])
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
            if content.strip():
                transcripts.append(content.strip())
            logger.info("Vision OCR page %d/%d → %d chars", idx, total, len(content))
        except Exception as exc:
            logger.warning("Vision OCR failed on page %d: %s", idx, exc)

    return "\n\n".join(transcripts).strip()


def render_pdf_pages(pdf_bytes: bytes, zoom: float = 2.0) -> list[bytes]:
    """
    Render each page of a PDF as a PNG image.

    Args:
        pdf_bytes: Raw PDF bytes.
        zoom: Render scale factor (2.0 ≈ 150 dpi — good screen quality).

    Returns:
        List of PNG bytes, one per page. Empty list on error.
    """
    if not pdf_bytes:
        return []
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        mat = fitz.Matrix(zoom, zoom)
        pages = []
        for page in doc:
            pix = page.get_pixmap(matrix=mat)
            pages.append(pix.tobytes("png"))
        doc.close()
        return pages
    except Exception as exc:
        logger.warning("Failed to render PDF pages: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Document-type-aware extraction (vision classify + route)
# ---------------------------------------------------------------------------

def _classify_scanned_pdf(first_page_png: bytes, filename: str) -> dict:
    """
    Ask the vision model to classify a scanned/image PDF from its first page.

    Returns {"kind": <_DOC_KINDS>, "has_text": bool}. Falls back to a permissive
    default ({"cv", has_text=True}) if the model is unreachable or returns junk,
    so a real CV is never silently dropped.
    """
    try:
        from langchain_core.messages import HumanMessage

        from pipeline.evaluator import build_vision_json_llm
    except Exception as exc:  # pragma: no cover - import guard
        logger.error("Vision classifier unavailable: %s", exc)
        return {"kind": "cv", "has_text": True}

    b64 = base64.b64encode(first_page_png).decode("ascii")
    prompt = (
        "Classify this scanned document. Respond with JSON only:\n"
        '{"kind": "cv|cover_letter|certificate|transcript|photo|other", '
        '"has_text": true|false}\n'
        "Set has_text=true if the page contains readable text worth transcribing "
        "(CVs, letters, certificates, transcripts); false for pure photos/images."
    )
    message = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ])
    try:
        resp = build_vision_json_llm().invoke([message])
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        m = _JSON_RE.search(content)
        data = json.loads(m.group(0)) if m else {}
        kind = str(data.get("kind", "other")).lower().strip()
        if kind not in _DOC_KINDS:
            kind = "other"
        has_text = bool(data.get("has_text", True))
        logger.info("Classified %s → kind=%s has_text=%s", filename, kind, has_text)
        return {"kind": kind, "has_text": has_text}
    except Exception as exc:
        logger.warning("Vision classification failed for %s: %s", filename, exc)
        return {"kind": "cv", "has_text": True}


def _summarize_image_pdf(first_page_png: bytes) -> str:
    """One- to two-sentence vision summary of a non-text image PDF (photo/diagram)."""
    try:
        from langchain_core.messages import HumanMessage

        from pipeline.evaluator import build_vision_llm
    except Exception as exc:  # pragma: no cover
        logger.error("Vision summary unavailable: %s", exc)
        return ""

    b64 = base64.b64encode(first_page_png).decode("ascii")
    message = HumanMessage(content=[
        {"type": "text", "text": (
            "Describe this document in 1-2 sentences (what type it is and any "
            "job-relevant info). Do NOT describe a person's appearance, gender, age, "
            "ethnicity or nationality — focus only on the document's purpose/content."
        )},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ])
    try:
        resp = build_vision_llm(max_tokens=200).invoke([message])
        return (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
    except Exception as exc:
        logger.warning("Vision summary failed: %s", exc)
        return ""


# Keyword → kind heuristic for text PDFs (filename and content), most specific first.
_KIND_KEYWORDS = [
    ("transcript", ("transcript", "notenspiegel", "leistungsnachweis", "transcript of records")),
    ("reference", ("referenz", "reference", "empfehlung", "recommendation", "arbeitszeugnis")),
    ("certificate", ("zeugnis", "zertifikat", "certificate", "urkunde", "diploma", "diplom", "bescheinigung")),
    ("cover_letter", ("anschreiben", "cover letter", "coverletter", "motivation", "motivationsschreiben", "bewerbungsschreiben")),
    ("cv", ("lebenslauf", "curriculum vitae", "resume", "résumé", " cv", "cv ", "cv_", "cv-", "vita")),
]
# Minimum chars for a generic text doc to count as a plausible CV (no-CV detection).
_CV_LIKE_MIN_CHARS = 400


def classify_document(filename: str, text: str) -> str:
    """Heuristic document kind from filename + content (for text PDFs)."""
    fn = (filename or "").lower()
    sample = (text or "")[:1500].lower()
    for kind, keywords in _KIND_KEYWORDS:
        if any(k in fn for k in keywords):
            return kind
    for kind, keywords in _KIND_KEYWORDS:
        if any(k in sample for k in keywords):
            return kind
    return "other"


def classify_and_extract_pdf(pdf_bytes: bytes, filename: str) -> dict:
    """
    Decide the right strategy for one PDF and extract accordingly.

    - Has a real text layer  → extract text, classify kind by keywords.
    - Scanned/image-only     → vision-classify, then transcribe (has_text) or
                               summarize (photo/diagram).

    Returns {"kind", "filename", "text", "ocr": bool}. "text" holds the
    extracted/transcribed text or a short summary; never None.
    """
    text, num_pages = extract_text(pdf_bytes)
    if not is_scanned(text, num_pages):
        return {"kind": classify_document(filename, text), "filename": filename,
                "text": text, "ocr": False}

    pages = render_pdf_pages(pdf_bytes, zoom=2.0)
    if not pages:
        return {"kind": "other", "filename": filename, "text": text, "ocr": False}

    info = _classify_scanned_pdf(pages[0], filename)
    if info["has_text"]:
        transcribed = extract_text_vision(pdf_bytes)
        return {
            "kind": info["kind"],
            "filename": filename,
            "text": transcribed or text,
            "ocr": True,
        }
    summary = _summarize_image_pdf(pages[0])
    return {"kind": info["kind"], "filename": filename, "text": summary, "ocr": True}


def _is_cv_like(doc: dict) -> bool:
    return doc["kind"] == "cv" or (
        doc["kind"] in ("text", "other") and len((doc.get("text") or "")) >= _CV_LIKE_MIN_CHARS
    )


def build_candidate_document_text(
    pdfs: list[tuple[bytes, str]],
    email_body: str = "",
) -> dict:
    """
    Process all of a candidate's PDFs into one scoring text + a document inventory.

    Returns a dict:
      {
        "primary_bytes": bytes | None,   # the chosen primary CV's PDF bytes
        "combined_text": str,            # labeled blocks fed to the scoring LLM
        "ocr_used": bool,
        "no_cv": bool,                   # True when no CV-like document was found
        "documents": [                   # one entry per attachment (+ email pseudo-doc)
            {"filename", "kind", "text", "ocr", "bytes", "is_primary"}
        ],
      }
    """
    body = (email_body or "").strip()
    has_body = len(body) >= 20

    if not pdfs:
        combined = f"[APPLICANT EMAIL]\n{body}" if has_body else ""
        documents = []
        if has_body:
            documents.append({
                "filename": "(email body)", "kind": "email", "text": body,
                "ocr": False, "bytes": None, "is_primary": True,
            })
        return {
            "primary_bytes": None, "combined_text": combined, "ocr_used": False,
            "no_cv": True, "documents": documents,
        }

    docs = []
    for pdf_bytes, filename in pdfs:
        result = classify_and_extract_pdf(pdf_bytes, filename)
        result["bytes"] = pdf_bytes
        docs.append(result)

    # Primary = the CV-kind doc with the most text; else the longest text doc.
    cv_docs = [d for d in docs if d["kind"] == "cv"]
    pool = cv_docs if cv_docs else docs
    primary = max(pool, key=lambda d: len(d.get("text") or ""))

    parts: list[str] = []
    if has_body:
        parts.append(f"[APPLICANT EMAIL]\n{body}")
    parts.append(f"[CV CONTENT — {primary['filename']}]\n{primary['text']}")
    for d in docs:
        if d is primary:
            continue
        if (d.get("text") or "").strip():
            parts.append(f"[ADDITIONAL DOCUMENT — {d['kind']}: {d['filename']}]\n{d['text']}")

    documents = []
    for d in docs:
        documents.append({
            "filename": d["filename"], "kind": d["kind"], "text": d.get("text") or "",
            "ocr": d["ocr"], "bytes": d["bytes"], "is_primary": d is primary,
        })

    no_cv = not any(_is_cv_like(d) for d in docs)
    return {
        "primary_bytes": primary["bytes"],
        "combined_text": "\n\n".join(parts).strip(),
        "ocr_used": any(d["ocr"] for d in docs),
        "no_cv": no_cv,
        "documents": documents,
    }


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python cv_extractor.py <file.pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    with open(pdf_path, "rb") as f:
        raw = f.read()

    text, num_pages = extract_text(raw)
    print(f"Extracted {len(text)} characters from {num_pages} page(s)")
    print(f"Scanned heuristic: {is_scanned(text, num_pages)}")
    print("---")
    print(text[:500])
