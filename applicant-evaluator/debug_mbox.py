"""
mbox diagnostic tool.

Usage:
    python debug_mbox.py path/to/file.mbox

Reports:
  - File size and first 10 raw lines (to check the From-separator format)
  - Total messages Python's mailbox.mbox can see (no filter)
  - First 20 subjects + senders
  - Attachment summary per message
"""

import mailbox
import sys
from email.header import decode_header
from pathlib import Path


def _decode(raw: str) -> str:
    if not raw:
        return ""
    parts = decode_header(raw)
    out = []
    for part, charset in parts:
        if isinstance(part, bytes):
            out.append(part.decode(charset or "utf-8", errors="replace"))
        else:
            out.append(part)
    return "".join(out).strip()


def diagnose(path: str) -> None:
    p = Path(path)
    if not p.exists():
        print(f"ERROR: File not found: {p}")
        sys.exit(1)

    size_mb = p.stat().st_size / 1_048_576
    print(f"\n{'='*60}")
    print(f"File : {p}")
    print(f"Size : {size_mb:.2f} MB")
    print(f"{'='*60}")

    # ---- Raw first lines ----
    print("\n[1] First 15 raw bytes / lines of the file:")
    with open(p, "rb") as f:
        raw_head = f.read(2000)

    lines = raw_head.split(b"\n")[:15]
    for i, line in enumerate(lines):
        # Show CRLF vs LF
        marker = " <CRLF>" if line.endswith(b"\r") else ""
        print(f"  {i+1:3}: {line[:120]!r}{marker}")

    # Check for CRLF line endings (common Outlook export issue)
    crlf_count = raw_head.count(b"\r\n")
    lf_only_count = raw_head.count(b"\n") - crlf_count
    print(f"\n  Line ending stats in first 2KB: CRLF={crlf_count}, LF-only={lf_only_count}")

    # Check for From-separator
    from_lines = [l for l in lines if l.startswith(b"From ")]
    if not from_lines:
        print("\n  WARNING: No 'From ' separator found in the first 15 lines.")
        print("  mailbox.mbox requires each message to start with a 'From ' line.")
        print("  This file may not be a valid Unix mbox. Try opening it in a text editor.")
    else:
        print(f"\n  Found 'From ' separator: {from_lines[0][:80]!r}")

    # ---- mailbox.mbox parse (with line-ending normalization) ----
    print(f"\n[2] Parsing with Python mailbox.mbox (after line-ending normalization) …")
    try:
        import tempfile as _tempfile
        raw_bytes = p.read_bytes()
        normalized = raw_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if normalized != raw_bytes:
            print(f"  (Applied line-ending normalization: CR/CRLF → LF)")
        with _tempfile.NamedTemporaryFile(delete=False, suffix=".mbox") as tmp:
            tmp.write(normalized)
            tmp_path_str = tmp.name
        mbox = mailbox.mbox(tmp_path_str, factory=None)
        total = 0
        shown = 0
        rows = []

        for msg in mbox:
            total += 1
            subject = _decode(msg.get("Subject", ""))
            from_hdr = _decode(msg.get("From", ""))
            date = msg.get("Date", "")

            # Check for PDF attachments
            pdf_count = 0
            part_types = []
            for part in msg.walk():
                ct = part.get_content_type()
                part_types.append(ct)
                fn = part.get_filename() or ""
                if ct == "application/pdf" or fn.lower().endswith(".pdf"):
                    pdf_count += 1

            rows.append({
                "#": total,
                "From": from_hdr[:50],
                "Subject": subject[:70],
                "PDFs": pdf_count,
                "Parts": len(part_types),
            })

        mbox.close()
        import os; os.unlink(tmp_path_str)
        print(f"  Total messages seen by mailbox.mbox: {total}")

        if total == 0:
            print("\n  PROBLEM: mailbox.mbox found 0 messages.")
            print("  Likely causes:")
            print("    1. File uses CRLF line endings — mailbox.mbox needs LF-only.")
            print("    2. File is not in Unix mbox format (no 'From ' separator per message).")
            print("    3. File is empty or a different format (e.g. .pst, .eml, .msg).")
            print("\n  FIX: Convert line endings with:")
            print(f"    sed 's/\\r//' \"{p}\" > fixed.mbox")
            print("  Then upload fixed.mbox instead.")
            return

        print(f"\n[3] First {min(20, total)} messages:\n")
        header = f"  {'#':>3}  {'From':<52} {'PDFs':>4}  Subject"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for row in rows[:20]:
            print(f"  {row['#']:>3}  {row['From']:<52} {row['PDFs']:>4}  {row['Subject']}")

        if total > 20:
            print(f"  … ({total - 20} more messages not shown)")

        # ---- Subject filter hints ----
        print(f"\n[4] Unique subject prefixes (for setting your profile's subject filter):")
        subjects = sorted({r["Subject"][:40] for r in rows})
        for s in subjects[:30]:
            print(f"  {s!r}")

    except Exception as exc:
        print(f"\n  ERROR while parsing: {exc}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_mbox.py path/to/file.mbox")
        sys.exit(1)
    diagnose(sys.argv[1])
