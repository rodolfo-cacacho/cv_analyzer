"""
Compare the old heuristic name extraction vs the new LLM identity extraction,
and preview the de-biasing, over a real mbox.

Usage:
    python scripts/eval_name_extraction.py [path/to/Bewerbung.mbox] [limit]

Reads the LiteLLM proxy from the env / repo-root .env (use localhost:4000 on host).
Read-only: does not touch the DB.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from the repo root or the app dir.
_APP_DIR = Path(__file__).resolve().parents[1]
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from pipeline.anonymizer import debias_text, extract_identity  # noqa: E402
from pipeline.cv_extractor import extract_text, select_best_pdf  # noqa: E402
from pipeline.mbox_parser import _pick_best_name, iter_candidates  # noqa: E402


def main() -> None:
    mbox = sys.argv[1] if len(sys.argv) > 1 else \
        "data_test/Bewerbungen.mbox"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    print(f"mbox: {mbox}\n", flush=True)
    n = 0
    for rc in iter_candidates(mbox):
        n += 1
        if n > limit:
            break
        filenames = [fn for _, fn in rc.pdfs]
        old_name = _pick_best_name(rc.subject, filenames[0] if filenames else "", rc.name)

        # Native text only (no vision OCR) — enough to test name/gender + redaction.
        _b, _fn, excerpt, _np = select_best_pdf(rc.pdfs)
        if not excerpt:
            excerpt = rc.email_body

        ident = extract_identity(
            {"subject": rc.subject, "from_email": rc.email,
             "from_display": rc.name, "filenames": filenames},
            excerpt or "",
        )
        clean, redactions = debias_text(
            excerpt or rc.email_body, ident["full_name"], ident["redactions"], rc.email
        )

        print(f"{n:2}. OLD: {old_name!r:38} NEW: {ident['full_name']!r:30} "
              f"gender={ident['gender']:7} redactions={redactions}", flush=True)
        print(f"    from={rc.email}  files={filenames}", flush=True)
        raw_head = (excerpt or "")[:160].replace("\n", " ")
        clean_head = clean[:200].replace("\n", " ")
        print(f"    RAW : {raw_head}", flush=True)
        print(f"    CLEAN: {clean_head}\n", flush=True)

    print(f"\nTotal candidates processed: {min(n, limit)}", flush=True)


if __name__ == "__main__":
    main()
