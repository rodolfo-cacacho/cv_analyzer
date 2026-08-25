"""
Identity extraction + de-biasing for fair, name-blind screening.

Two responsibilities:
  1. extract_identity() — reliably identify the applicant's full name and gender
     from ALL available signals (email local part, subject, filenames, CV header),
     using a fast JSON LLM. This runs at PARSE time, on the RAW text.
  2. debias_text() — redact the assembled CV/document text so the scoring LLM
     never sees name, nationality/ethnicity, age/DOB, gender, contact details or
     photo descriptions. The scoring text is the redacted version; per-document
     raw text is kept separately for human review.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

logger = logging.getLogger("applicant_evaluator.anonymizer")

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# Phone numbers — stay on one line (no newline span) so it doesn't swallow dates.
_PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d \t().\-/]{6,}\d(?!\w)")
# Date-of-birth / age signals (EN + DE).
_DOB_RE = re.compile(
    r"(?im)^.*(?:\bgeboren\b|\bgeb\.|date of birth|\bdob\b|\bborn\b|geburtsdatum).*$"
)
_AGE_RE = re.compile(r"(?i)\b\d{1,2}\s*(?:jahre(?:\s*alt)?|years?\s*old|y/?o)\b")
# Labeled demographic lines (EN + DE).
_LABELED_RE = re.compile(
    r"(?im)^.*\b(?:nationalit(?:y|ät)|staatsangehörigkeit|geschlecht|gender|sex|"
    r"familienstand|marital status|herkunft|ethnicity|religion|"
    r"place of birth|geburtsort)\b\s*[:\-].*$"
)


# ── Identity extraction ───────────────────────────────────────────────────────

def _heuristic_name(metadata: dict) -> str:
    """Fallback name from email local part / subject / filename (no LLM)."""
    from pipeline.mbox_parser import _flatten_caps, _pick_best_name

    name = _pick_best_name(
        metadata.get("subject", ""),
        (metadata.get("filenames") or [""])[0],
        metadata.get("from_display", ""),
    )
    if not name:
        local = (metadata.get("from_email", "").split("@")[0]).replace(".", " ").replace("_", " ")
        local = re.sub(r"\d+", " ", local).strip()
        name = _flatten_caps(local.title()) if local else ""
    return name


def extract_identity(
    metadata: dict,
    cv_excerpt: str,
    model: Optional[str] = None,
) -> dict:
    """
    Identify the applicant and list bias-revealing snippets to redact.

    metadata: {subject, from_email, from_display, filenames: [...]}
    cv_excerpt: first ~1800 chars of the primary document.

    Returns {"full_name": str, "gender": "male"|"female"|"unknown",
             "redactions": [verbatim substrings]}. Falls back to a heuristic
    name (gender "unknown", no redactions) if the LLM is unavailable.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    from pipeline.evaluator import DEFAULT_FAST_MODEL, build_json_llm

    fallback = {"full_name": _heuristic_name(metadata), "gender": "unknown", "redactions": []}

    filenames = ", ".join(metadata.get("filenames", []) or [])
    system = (
        "You identify a job applicant from their application metadata and CV, and "
        "list personal details to redact so the application can be screened without bias.\n\n"
        "Return JSON ONLY with this schema:\n"
        '{"full_name": "First Last", "gender": "male|female|unknown", '
        '"redactions": ["verbatim substring", ...]}\n\n'
        "Rules:\n"
        "- full_name: the applicant's real name. Use the strongest signal — the email "
        "local part (e.g. first.last@uni.edu), the CV header, the subject — NOT document "
        "type words (cv, lebenslauf, resume) or filename noise. Title-case it.\n"
        "- gender: infer from name/pronouns/photo; 'unknown' if unsure (used only for stats/salutation).\n"
        "- redactions: copy VERBATIM every snippet from the CV excerpt that reveals name, "
        "nationality, ethnicity, age, date of birth, gender, marital status, religion, "
        "photo, home address or country of origin. Do not invent text; only copy what appears."
    )
    human = (
        f"EMAIL: {metadata.get('from_email','')}\n"
        f"FROM NAME: {metadata.get('from_display','')}\n"
        f"SUBJECT: {metadata.get('subject','')}\n"
        f"ATTACHMENTS: {filenames}\n\n"
        f"CV EXCERPT:\n{cv_excerpt[:1800]}"
    )

    try:
        llm = build_json_llm(model or DEFAULT_FAST_MODEL, max_tokens=1200)
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        m = _JSON_RE.search(content)
        data = json.loads(m.group(0)) if m else {}
        full_name = str(data.get("full_name", "")).strip()
        gender = str(data.get("gender", "unknown")).lower().strip()
        if gender not in ("male", "female", "unknown"):
            gender = "unknown"
        redactions = [str(r) for r in data.get("redactions", []) if str(r).strip()]
        if not full_name:
            full_name = fallback["full_name"]
        return {"full_name": full_name, "gender": gender, "redactions": redactions}
    except Exception as exc:
        logger.warning("Identity extraction failed (%s); using heuristic name.", exc)
        return fallback


# ── De-biasing ────────────────────────────────────────────────────────────────

def _name_tokens(full_name: str, from_email: str = "") -> list[str]:
    tokens = set()
    for tok in re.split(r"\s+", full_name or ""):
        tok = tok.strip()
        if len(tok) >= 3:
            tokens.add(tok)
    # Email local-part pieces (first.last) are strong name signals too.
    local = (from_email or "").split("@")[0]
    for tok in re.split(r"[._\-]+", local):
        tok = re.sub(r"\d+", "", tok).strip()
        if len(tok) >= 3:
            tokens.add(tok)
    # Longest first so multi-part names are replaced before their pieces.
    return sorted(tokens, key=len, reverse=True)


def debias_text(
    text: str,
    full_name: str = "",
    redactions: Optional[list[str]] = None,
    from_email: str = "",
) -> tuple[str, int]:
    """
    Return (redacted_text, num_redactions). Removes name, contact details,
    DOB/age, labeled demographics, and any LLM-provided bias snippets.
    """
    if not text:
        return text, 0
    count = 0
    out = text

    # Order matters: claim whole demographic/DOB lines and contact details BEFORE
    # the greedy name-token pass (which would otherwise mangle emails into [NAME]).
    # 1) Labeled demographic lines, DOB, age.
    for rx, repl in (
        (_LABELED_RE, "[REDACTED]"),
        (_DOB_RE, "[REDACTED-DOB]"),
        (_AGE_RE, "[REDACTED-AGE]"),
    ):
        out, n = rx.subn(repl, out)
        count += n

    # 2) Contact details.
    for rx, repl in ((_EMAIL_RE, "[EMAIL]"), (_PHONE_RE, "[PHONE]")):
        out, n = rx.subn(repl, out)
        count += n

    # 3) LLM-identified verbatim snippets (longest first).
    for snippet in sorted({s for s in (redactions or []) if len(s.strip()) >= 3},
                          key=len, reverse=True):
        out, n = re.compile(re.escape(snippet), re.IGNORECASE).subn("[REDACTED]", out)
        count += n

    # 4) Name tokens (+ email local-part tokens) → [NAME].
    for tok in _name_tokens(full_name, from_email):
        out, n = re.compile(rf"(?<!\w){re.escape(tok)}(?!\w)", re.IGNORECASE).subn("[NAME]", out)
        count += n

    return out, count
