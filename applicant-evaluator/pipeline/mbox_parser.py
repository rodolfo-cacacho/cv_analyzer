"""
Parse an Outlook .mbox file and extract candidate emails with PDF attachments.

Entry points:
  iter_candidates(path, subject_filter) -> Iterator[CandidateEmail]  (memory-efficient)
  parse_mbox(path, subject_filter)      -> list[CandidateEmail]      (compat shim)
"""

from __future__ import annotations

import hashlib
import mailbox
import re
import sys
from dataclasses import dataclass, field
from email.header import decode_header
from email.message import Message
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterator, Optional

_EMAIL_BODY_MAX_CHARS = 2000
# Larger cap for a whole thread's merged body (multiple messages).
_THREAD_BODY_MAX_CHARS = 4000


@dataclass
class CandidateEmail:
    name: str
    email: str
    pdf_bytes: Optional[bytes]  # the primary/first PDF attachment (None if none found)
    pdf_filename: str = ""      # original attachment filename (e.g. "CV_Alice.pdf")
    subject: str = ""
    raw_email_date: str = ""
    email_body: str = ""        # cleaned plain-text email body (capped)
    # Every PDF attachment as (bytes, filename); used to pick the best CV downstream.
    pdfs: list[tuple[bytes, str]] = field(default_factory=list)


def _decode_header_value(raw: str) -> str:
    """Decode a potentially RFC-2047-encoded header value to a plain string."""
    parts = decode_header(raw or "")
    decoded_parts = []
    for part_bytes, charset in parts:
        if isinstance(part_bytes, bytes):
            decoded_parts.append(part_bytes.decode(charset or "utf-8", errors="replace"))
        else:
            decoded_parts.append(part_bytes)
    return "".join(decoded_parts).strip()


def _parse_sender(from_header: str) -> tuple[str, str]:
    """
    Extract (display_name, email_address) from a From header.
    Handles formats:
      - "First Last <user@example.com>"
      - "user@example.com"
      - "=?utf-8?...?= <user@example.com>"
    """
    from_decoded = _decode_header_value(from_header)
    match = re.match(r'^(.*?)\s*<([^>]+)>', from_decoded)
    if match:
        name = match.group(1).strip().strip('"')
        email_addr = match.group(2).strip().lower()
        return name, email_addr
    email_addr = from_decoded.strip().lower()
    return "", email_addr


def _extract_all_pdfs(msg: Message) -> list[tuple[bytes, str]]:
    """Walk the email and return (bytes, filename) for every PDF attachment."""
    pdfs: list[tuple[bytes, str]] = []
    for part in msg.walk():
        content_type = part.get_content_type()
        disposition = part.get("Content-Disposition", "")
        raw_filename = part.get_filename() or ""
        filename = _decode_header_value(raw_filename)

        is_pdf_content_type = content_type == "application/pdf"
        is_pdf_filename = filename.lower().endswith(".pdf")
        is_attachment = "attachment" in disposition.lower() or "inline" in disposition.lower()

        if (is_pdf_content_type or is_pdf_filename) and (is_attachment or is_pdf_content_type):
            payload = part.get_payload(decode=True)
            if payload:
                pdfs.append((payload, filename or "attachment.pdf"))
    return pdfs


class _HTMLTextExtractor(HTMLParser):
    """Collect visible text from HTML, skipping <script>/<style> contents."""

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style"):
            self._skip = True
        elif tag in ("br", "p", "div", "tr", "li"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._chunks.append(data)

    def get_text(self) -> str:
        return "".join(self._chunks)


_QUOTED_LINE_RE = re.compile(r"^\s*>.*$", re.MULTILINE)


def _decode_part_text(part: Message) -> str:
    payload = part.get_payload(decode=True)
    if not payload:
        return ""
    charset = part.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def _extract_body(msg: Message, max_chars: int = _EMAIL_BODY_MAX_CHARS) -> str:
    """
    Return a cleaned plain-text email body.

    Prefers text/plain; falls back to stripped text/html. Quoted reply lines
    (leading '>') are removed and the result is capped to keep the scoring
    prompt focused (consistency).
    """
    plain: Optional[str] = None
    html_text: Optional[str] = None

    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = part.get("Content-Disposition", "")
        if "attachment" in disposition.lower():
            continue
        ct = part.get_content_type()
        if ct == "text/plain" and plain is None:
            plain = _decode_part_text(part)
        elif ct == "text/html" and html_text is None:
            html_text = _decode_part_text(part)

    if plain:
        body = plain
    elif html_text:
        parser = _HTMLTextExtractor()
        parser.feed(html_text)
        body = parser.get_text()
    else:
        return ""

    body = _QUOTED_LINE_RE.sub("", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if len(body) > max_chars:
        body = body[:max_chars].rstrip() + "…"
    return body


# ---------------------------------------------------------------------------
# Name extraction helpers
# ---------------------------------------------------------------------------

# Patterns that typically precede the applicant's name in the subject line.
# The name follows a dash (or em-dash) after keywords like "Bewerbung" / "Application".
_SUBJECT_NAME_PATTERNS = [
    re.compile(
        r'(?:bewerbung|application|cv|lebenslauf|kandidat|candidate)\s*[-–—:]\s*(.+)',
        re.IGNORECASE,
    ),
]


# Document-type tokens that often pollute filenames/subjects (whole words, any position).
_DOC_TOKENS = (
    "cv", "lebenslauf", "resume", "resumé", "cover", "letter", "anschreiben",
    "bewerbung", "bewerbungsunterlagen", "application", "motivation",
    "motivationsschreiben", "zeugnis", "zeugnisse", "certificate", "certificates",
    "transcript", "lj", "doc", "document", "final", "updated", "neu", "new", "copy",
)
_DOC_TOKEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in _DOC_TOKENS) + r")\b",
    re.IGNORECASE,
)
_PARENS_RE = re.compile(r"\([^)]*\)")  # e.g. "(1)", "(copy)"


def _flatten_caps(name: str) -> str:
    """Title-case an ALL-CAPS name ('RODOLFO CACACHO' → 'Rodolfo Cacacho').

    Leaves already mixed-case names untouched (so 'McDonald' / 'van der Berg' survive).
    """
    letters = [c for c in name if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return name.title()
    return name


def _clean_name(raw: str) -> str:
    """
    Strip doc-type tokens, parentheticals, and stray digits from a candidate name,
    and flatten ALL-CAPS to title case.

    "Max Mustermann CV (1)"   → "Max Mustermann"
    "CV Alice Mueller (2)"     → "Alice Mueller"
    "RODOLFO CACACHO"          → "Rodolfo Cacacho"
    """
    name = _PARENS_RE.sub(" ", raw)          # drop (1), (copy), …
    name = _DOC_TOKEN_RE.sub(" ", name)      # drop cv/lebenslauf/… anywhere
    name = re.sub(r"\b\d+\b", " ", name)     # drop standalone digits
    name = re.sub(r"\s+", " ", name).strip().strip("-–—_ ").strip()
    name = _flatten_caps(name)
    return name if len(name) >= 2 else ""


def extract_name_from_subject(subject: str) -> str:
    """
    Try to extract a candidate name from an email subject line.

    Examples that match:
      "[EXT] HIWI Bewerbung - Alice Müller"  → "Alice Müller"
      "Application – John Smith"              → "John Smith"

    Returns "" if no pattern matches.
    """
    for pattern in _SUBJECT_NAME_PATTERNS:
        m = pattern.search(subject)
        if m:
            candidate = m.group(1).strip().strip('"').strip("'")
            candidate = _clean_name(candidate)
            # Reject if it looks like freeform text (too many words or sentence-like)
            if candidate and len(candidate.split()) <= 5:
                return candidate
    return ""


def _name_from_filename(filename: str) -> str:
    """
    Convert a PDF filename to a plausible candidate name.
    "CV_Alice_Mueller.pdf"          → "Alice Mueller"
    "Max Mustermann CV (1).pdf"     → "Max Mustermann"
    "lebenslauf-max-mustermann.pdf" → "max mustermann"
    Strips doc-type tokens (anywhere), parentheticals, digits, and the extension.
    """
    stem = Path(filename).stem  # drop .pdf
    name = re.sub(r"[_\-]+", " ", stem).strip()
    return _clean_name(name)


def _pick_best_name(
    subject: str,
    pdf_filename: str,
    from_display_name: str,
) -> str:
    """Return the best available candidate name using priority order:
    1. Name extracted from subject line (e.g. "Bewerbung - Alice")
    2. Name derived from PDF filename (cleaned)
    3. From-header display name
    4. "" (caller will fall back to email address)
    """
    name = extract_name_from_subject(subject)
    if name:
        return name
    if pdf_filename:
        name = _name_from_filename(pdf_filename)
        if name:
            return name
    # From-header display name — flatten ALL-CAPS but don't strip doc tokens.
    return _flatten_caps(from_display_name.strip())


# ---------------------------------------------------------------------------
# Line-ending normalization
# ---------------------------------------------------------------------------

def _normalize_line_endings(path: Path) -> Path:
    """
    Return a path to an mbox with Unix LF line endings.

    Outlook exports mbox files with CR-only (\\r) or CRLF (\\r\\n) endings.
    mailbox.mbox splits only on \\n, so CR-only files appear as one giant message.
    Returns the original path if already LF-only.
    """
    raw = path.read_bytes()
    has_cr_only = b"\r" in raw and b"\r\n" not in raw
    has_crlf = b"\r\n" in raw

    if not has_cr_only and not has_crlf:
        return path

    normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    import tempfile
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mbox")
    tmp.write(normalized)
    tmp.close()
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def iter_candidates(
    mbox_path: str | Path,
    subject_filter: str = "",
) -> Iterator[CandidateEmail]:
    """
    Yield one CandidateEmail per applicant, aggregating their WHOLE thread.

    A candidate's CV is often attached to an earlier (or differently-subjected)
    message than the latest one, so we collect **every** message from each
    applicant sender — all attachments (deduplicated by content hash) and all
    bodies — not just the first/last. An "applicant" is any sender that has at
    least one message whose subject matches the filter (all senders if no filter).

    Note: because a sender's messages can be scattered through the mbox, this
    accumulates per-applicant data across a full pass before yielding — i.e. it
    is effectively eager for applicant senders (bounded by the filter). Fine at
    hiring-mbox volumes; the temp normalised copy is cleaned up at the end.

    Args:
        mbox_path: Path to the .mbox file.
        subject_filter: Case-insensitive substring that must appear in the
                        subject of at least one thread message.
    """
    path = Path(mbox_path)
    if not path.exists():
        raise FileNotFoundError(f"mbox file not found: {path}")

    # Pass A: which senders are applicants (≥1 filter-matching subject).
    applicants = count_candidates(mbox_path, subject_filter)
    if not applicants:
        return

    working_path = _normalize_line_endings(path)
    tmp_created = working_path != path
    mbox = mailbox.mbox(str(working_path), factory=None)
    filter_lower = subject_filter.lower().strip()

    # Pass B: accumulate every message of each applicant thread.
    threads: dict[str, dict] = {}
    order: list[str] = []
    try:
        for raw_msg in mbox:
            try:
                from_display, email_addr = _parse_sender(raw_msg.get("From", ""))
                if not email_addr or email_addr not in applicants:
                    continue
                subject = _decode_header_value(raw_msg.get("Subject", ""))
                matches = (not filter_lower) or (filter_lower in subject.lower())

                agg = threads.get(email_addr)
                if agg is None:
                    agg = {"pdfs": [], "hashes": set(), "bodies": [],
                           "subject": "", "from_display": "", "matched": False,
                           "any_subject": subject, "any_from": from_display}
                    threads[email_addr] = agg
                    order.append(email_addr)

                # Attachments — dedup identical bytes across the thread.
                for pdf_bytes, filename in _extract_all_pdfs(raw_msg):
                    h = hashlib.md5(pdf_bytes).hexdigest()
                    if h not in agg["hashes"]:
                        agg["hashes"].add(h)
                        agg["pdfs"].append((pdf_bytes, filename))

                body = _extract_body(raw_msg)
                if body:
                    agg["bodies"].append(body)

                # Prefer the filter-matching message for name/subject signals.
                if matches and not agg["matched"]:
                    agg["matched"] = True
                    agg["subject"] = subject
                    agg["from_display"] = from_display
            except Exception as exc:
                print(f"[mbox_parser] Skipping malformed email: {exc}", file=sys.stderr)
                continue

        for email_addr in order:
            agg = threads[email_addr]
            subject = agg["subject"] or agg["any_subject"]
            from_display = agg["from_display"] or agg["any_from"]
            pdfs = agg["pdfs"]
            primary_bytes, primary_filename = pdfs[0] if pdfs else (None, "")
            name = _pick_best_name(subject, primary_filename, from_display)
            body = "\n\n---\n\n".join(agg["bodies"]).strip()
            if len(body) > _THREAD_BODY_MAX_CHARS:
                body = body[:_THREAD_BODY_MAX_CHARS].rstrip() + "…"
            yield CandidateEmail(
                name=name,
                email=email_addr,
                pdf_bytes=primary_bytes,
                pdf_filename=primary_filename,
                subject=subject,
                raw_email_date="",
                email_body=body,
                pdfs=pdfs,
            )
    finally:
        mbox.close()
        if tmp_created:
            try:
                working_path.unlink()
            except OSError:
                pass


def parse_mbox(
    mbox_path: str | Path,
    subject_filter: str = "",
) -> list[CandidateEmail]:
    """Eager wrapper around iter_candidates() — deduplicated by sender."""
    return list(iter_candidates(mbox_path, subject_filter))


def count_candidates(mbox_path: str | Path, subject_filter: str = "") -> set[str]:
    """
    Cheap, header-only pass: return the set of unique sender emails that match the
    subject filter (no PDF/body extraction). Used to size the parsing progress bar
    and, for incremental re-uploads, to subtract already-present senders.
    """
    path = Path(mbox_path)
    if not path.exists():
        raise FileNotFoundError(f"mbox file not found: {path}")

    working_path = _normalize_line_endings(path)
    tmp_created = working_path != path
    mbox = mailbox.mbox(str(working_path), factory=None)
    seen: set[str] = set()
    filter_lower = subject_filter.lower().strip()
    try:
        for raw_msg in mbox:
            try:
                subject = _decode_header_value(raw_msg.get("Subject", ""))
                if filter_lower and filter_lower not in subject.lower():
                    continue
                _disp, email_addr = _parse_sender(raw_msg.get("From", ""))
                if email_addr:
                    seen.add(email_addr)
            except Exception:
                continue
    finally:
        mbox.close()
        if tmp_created:
            try:
                working_path.unlink()
            except OSError:
                pass
    return seen


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python mbox_parser.py <path.mbox> [subject_filter]")
        sys.exit(1)

    mbox_file = sys.argv[1]
    subject_f = sys.argv[2] if len(sys.argv) > 2 else ""

    candidates = parse_mbox(mbox_file, subject_f)
    print(f"\nFound {len(candidates)} candidate(s) (filter={subject_f!r}):\n")
    for i, c in enumerate(candidates, 1):
        has_pdf = f"✓ PDF ({c.pdf_filename})" if c.pdf_bytes else "✗ no PDF"
        print(f"  {i:3}. {c.name or '(no name)':<30} {c.email:<40} {has_pdf}")
        print(f"       subject={c.subject[:80]!r}")
