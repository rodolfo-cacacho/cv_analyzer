"""
Session Results screen.

Shows a summary bar, filter controls, sortable results table with
ProgressColumn score bars, per-criterion columns, and a detail expander
per candidate with fit summary, criterion breakdown, PDF download, and raw CV text.
"""

from __future__ import annotations

import io
import tempfile
from typing import Any

import pandas as pd
import streamlit as st

from db.database import get_db
from db.models import Candidate, Evaluation, Profile, Rubric, RubricCriterion, Session
from pipeline.eval_runner import (
    evaluation_progress,
    is_running,
    start_session_evaluation,
)
from utils.auth import (
    can_run_sessions,
    can_send_email,
    can_set_final_decision,
    current_user,
)
from utils.membership import can_access_session


@st.cache_data(show_spinner=False, max_entries=64)
def _render_pdf_cached(pdf_bytes: bytes) -> list[bytes]:
    """Render PDF pages to PNGs, cached by the PDF bytes so reruns are instant."""
    from pipeline.cv_extractor import render_pdf_pages

    return render_pdf_pages(pdf_bytes)


# ---------------------------------------------------------------------------
# Export helpers (selected candidates → CV zip + scores report)
# ---------------------------------------------------------------------------

def _safe_filename(s: str) -> str:
    import re

    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", (s or "").strip())
    return cleaned or "file"


_REPORT_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
max-width:820px;margin:2rem auto;padding:0 1rem;color:#1a1a1a;line-height:1.5}
h1{margin:.2rem 0}h2{margin-top:1.6rem;border-bottom:1px solid #eee;padding-bottom:.3rem}
.muted{color:#666}.badge{display:inline-block;padding:.15rem .55rem;border-radius:1rem;
font-size:.85rem;font-weight:600}.score{font-size:2rem;font-weight:700}
table{border-collapse:collapse;width:100%;margin:.5rem 0}
th,td{border:1px solid #e2e2e2;padding:.45rem .6rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}.note{background:#fff8e6;border:1px solid #f0d98a;padding:.6rem .8rem;border-radius:6px}
.dq{background:#fdecea;border:1px solid #f5b5ae;padding:.6rem .8rem;border-radius:6px}
.cmt{border-left:3px solid #ccc;padding:.2rem .8rem;margin:.5rem 0}
"""

_DECISION_BADGE = {
    "interview": ("✅ Interview", "#d8f5dd"),
    "rejected": ("❌ Rejected", "#fde2e0"),
    "undecided": ("• Undecided", "#eee"),
}


def _candidate_report_html(c, criteria: list[dict], role_title: str) -> str:
    """Self-contained HTML overview for one candidate (summary + criteria + comments)."""
    import html as _html

    ev = c.evaluation
    name = _html.escape(c.name or "(unknown)")
    dec_label, dec_color = _DECISION_BADGE.get(c.interview_decision or "undecided",
                                               _DECISION_BADGE["undecided"])
    score = f"{ev.overall_score:.1f}" if ev else "—"
    rec = _html.escape(ev.recommendation) if ev and ev.recommendation else "—"

    parts = [
        f"<!doctype html><meta charset='utf-8'><title>{name} — report</title>",
        f"<style>{_REPORT_CSS}</style>",
        f"<h1>{name}</h1>",
        f"<p class='muted'>{_html.escape(c.email or '')} &nbsp;·&nbsp; "
        f"Role: {_html.escape(role_title)}</p>",
        f"<p><span class='badge' style='background:{dec_color}'>{dec_label}</span></p>",
        f"<p><span class='score'>{score}</span> <span class='muted'>/ 100</span> "
        f"&nbsp;·&nbsp; Recommendation: <b>{rec}</b></p>",
    ]
    if ev and ev.disqualified:
        parts.append(f"<p class='dq'>🚫 Disqualified — {_html.escape(ev.disqualify_reason or '')}</p>")

    # Fit summary
    if ev and ev.fit_summary:
        parts.append("<h2>Fit summary</h2>")
        parts.append(f"<p>{_html.escape(ev.fit_summary)}</p>")

    # Criterion breakdown
    scores = ev.criterion_scores if ev else {}
    if criteria:
        parts.append("<h2>Criterion breakdown</h2>")
        parts.append("<table><tr><th>Criterion</th><th>Weight</th><th>Score</th>"
                     "<th>Justification</th></tr>")
        for crit in criteria:
            cd = scores.get(crit["name"]) if isinstance(scores, dict) else None
            sc = cd.get("score") if isinstance(cd, dict) else "—"
            just = _html.escape(cd.get("justification", "")) if isinstance(cd, dict) else ""
            hd = " 🚫" if crit.get("is_hd") else ""
            parts.append(f"<tr><td>{_html.escape(crit['name'])}{hd}</td>"
                         f"<td>{crit.get('weight', 0):.0f}%</td><td>{sc}/3</td><td>{just}</td></tr>")
        parts.append("</table>")

    # Reviewer comments (multi-user) + legacy comment
    reviews = list(c.reviews)
    if reviews or (c.reviewer_comment or "").strip():
        parts.append("<h2>Reviewer comments</h2>")
        for r in reviews:
            who = _html.escape((r.user.name or r.user.username) if r.user else "Reviewer")
            rr = f" — <i>{_html.escape(r.recommendation)}</i>" if r.recommendation else ""
            body = _html.escape(r.comment or "(no comment)")
            parts.append(f"<div class='cmt'><b>{who}</b>{rr}<br>{body}</div>")
        if (c.reviewer_comment or "").strip():
            parts.append(f"<div class='cmt'><b>Note</b><br>{_html.escape(c.reviewer_comment)}</div>")

    return "\n".join(parts)


def _profile_html(profile, criteria: list[dict]) -> str:
    """Self-contained HTML describing the evaluation profile/rubric used."""
    import html as _html

    if profile is None:
        return "<!doctype html><meta charset='utf-8'><p>No profile recorded.</p>"
    parts = [
        "<!doctype html><meta charset='utf-8'><title>Evaluation profile</title>",
        f"<style>{_REPORT_CSS}</style>",
        f"<h1>{_html.escape(profile.role_title or profile.name or 'Profile')}</h1>",
        f"<p class='muted'>Profile: {_html.escape(profile.name or '')}</p>",
    ]
    if profile.role_description:
        parts.append("<h2>Role description</h2>")
        parts.append(f"<p>{_html.escape(profile.role_description).replace(chr(10), '<br>')}</p>")
    if profile.ideal_candidate_description:
        parts.append("<h2>Ideal candidate</h2>")
        parts.append(f"<p>{_html.escape(profile.ideal_candidate_description).replace(chr(10), '<br>')}</p>")
    if criteria:
        parts.append("<h2>Rubric criteria</h2>")
        parts.append("<table><tr><th>Criterion</th><th>Weight</th><th>Hard DQ</th>"
                     "<th>Description</th><th>Score anchors</th></tr>")
        for crit in criteria:
            anchors = crit.get("anchors") or {}
            anc = "<br>".join(f"<b>{lvl}</b>: {_html.escape(anchors.get(lvl, ''))}"
                              for lvl in ("0", "1", "2", "3") if anchors.get(lvl))
            parts.append(f"<tr><td>{_html.escape(crit['name'])}</td>"
                         f"<td>{crit.get('weight', 0):.0f}%</td>"
                         f"<td>{'yes' if crit.get('is_hd') else ''}</td>"
                         f"<td>{_html.escape(crit.get('description', ''))}</td>"
                         f"<td>{anc}</td></tr>")
        parts.append("</table>")
    return "\n".join(parts)


def _export_signature(session_id: int) -> str:
    """Cheap cache-busting signature: invalidates the zip when reviews/decisions change."""
    from sqlalchemy import func

    from db.database import get_db
    from db.models import Candidate, CandidateReview, Evaluation
    with get_db() as db:
        cand_ids = [c.id for c in db.query(Candidate.id).filter(Candidate.session_id == session_id)]
        n_rev = db.query(func.count(CandidateReview.id)).filter(
            CandidateReview.candidate_id.in_(cand_ids)).scalar() if cand_ids else 0
        last_rev = db.query(func.max(CandidateReview.updated_at)).filter(
            CandidateReview.candidate_id.in_(cand_ids)).scalar() if cand_ids else None
        n_eval = db.query(func.count(Evaluation.id)).filter(
            Evaluation.session_id == session_id).scalar()
    return f"{n_rev}:{last_rev}:{n_eval}"


@st.cache_data(show_spinner=False, max_entries=8)
def _build_cv_zip(session_id: int, ids: tuple[int, ...], include_all: bool, sig: str = "") -> bytes:
    """
    Build a ZIP with one folder per selected candidate containing their documents
    and a generated `report.html` (fit summary, criterion breakdown, reviewer
    comments), plus a root `profile.html` (the rubric/role used) and `candidates.csv`.

    Cached on (session, selection, include_all, sig) — `sig` busts the cache when
    reviews/decisions change. include_all → every attachment, else the primary CV.
    """
    import csv as _csv
    import io as _io
    import zipfile

    from db.database import get_db
    from db.models import Candidate, Profile, Rubric, Session

    rows = [("Name", "Email", "Score", "Recommendation", "Decision")]
    buf = _io.BytesIO()
    used_folders: set[str] = set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        with get_db() as db:
            s = db.get(Session, session_id)
            profile = db.get(Profile, s.profile_id) if s and s.profile_id else None
            criteria: list[dict] = []
            if profile and profile.rubric_id:
                rubric = db.get(Rubric, profile.rubric_id)
                if rubric:
                    criteria = [
                        {"name": cr.name, "weight": cr.weight, "is_hd": cr.is_hard_disqualifier,
                         "description": cr.description, "anchors": cr.anchors}
                        for cr in rubric.criteria
                    ]
            role_title = profile.role_title if profile else ""

            # Root: the profile/rubric used for the evaluation.
            zf.writestr("profile.html", _profile_html(profile, criteria))

            for cid in ids:
                c = db.get(Candidate, cid)
                if c is None:
                    continue
                ev = c.evaluation
                rows.append((
                    c.name or "", c.email or "",
                    f"{ev.overall_score:.1f}" if ev else "",
                    ev.recommendation if ev else "",
                    c.interview_decision or "undecided",
                ))
                # Unique per-candidate folder.
                base = _safe_filename(c.name or c.email or f"candidate_{cid}")
                folder = base
                n = 2
                while folder in used_folders:
                    folder = f"{base} ({n})"
                    n += 1
                used_folders.add(folder)

                # Per-candidate report page.
                zf.writestr(f"{folder}/report.html",
                            _candidate_report_html(c, criteria, role_title))
                # Documents.
                if include_all:
                    for j, d in enumerate(c.documents, 1):
                        if d.pdf_blob:
                            fn = _safe_filename(d.filename) or f"doc_{j}.pdf"
                            zf.writestr(f"{folder}/{j:02d}_{fn}", d.pdf_blob)
                elif c.pdf_blob:
                    zf.writestr(f"{folder}/{base}.pdf", c.pdf_blob)
        sio = _io.StringIO()
        _csv.writer(sio).writerows(rows)
        zf.writestr("candidates.csv", sio.getvalue())
    return buf.getvalue()


def _build_report_csv(cands: list[dict], criteria: list[dict]) -> bytes:
    """Detailed scores report (one row per candidate, criterion columns + summary)."""
    rows = []
    for rank, c in enumerate(cands, 1):
        scores = c.get("criterion_scores", {}) or {}
        row = {
            "Rank": rank,
            "Name": c["name"],
            "Email": c["email"],
            "Gender": c.get("gender", "unknown"),
            "Score": round(c["overall_score"], 1) if c.get("overall_score") is not None else "",
            "Recommendation": c.get("recommendation", ""),
            "Decision": c.get("interview_decision", "undecided"),
            "Disqualified": "yes" if c.get("disqualified") else "no",
            "Disqualify reason": c.get("disqualify_reason") or "",
        }
        for crit in criteria:
            cd = scores.get(crit["name"])
            row[crit["name"]] = cd.get("score") if isinstance(cd, dict) else ""
        row["Fit summary"] = c.get("fit_summary", "")
        rows.append(row)
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Mail-merge export (Word) — 3-value outcome status → 3-tab .xlsx
# ---------------------------------------------------------------------------

_EXPORT_STATUSES = ["HIRED", "INTERVIEW_REJECTED", "NO_INTERVIEW_REJECTED"]
_EXPORT_STATUS_LABEL = {
    "": "— (not set)",
    "HIRED": "✅ Hired",
    "INTERVIEW_REJECTED": "❌ Interviewed → rejected",
    "NO_INTERVIEW_REJECTED": "❌ Rejected (no interview)",
}
# status → Word workbook tab name.
_EXPORT_TAB = {
    "HIRED": "Angenommen",
    "INTERVIEW_REJECTED": "AbsageInterview",
    "NO_INTERVIEW_REJECTED": "AbsageOhneInterview",
}
_MERGE_COLUMNS = ["Kategorie", "Anrede", "Vorname", "Nachname", "EMail",
                  "PersonalisierterSatz", "ZukunftsHinweis"]


def _anrede(gender: str) -> str:
    return {"male": "Herr", "female": "Frau"}.get((gender or "").lower(), "")


def _split_name(name: str) -> tuple[str, str]:
    parts = (name or "").split()
    if not parts:
        return "", ""
    return parts[0], " ".join(parts[1:])


def _mailmerge_row(c: dict) -> dict:
    vor, nach = _split_name(c.get("name", ""))
    return {
        "Kategorie": c.get("export_status", ""),
        "Anrede": _anrede(c.get("gender", "")),
        "Vorname": vor,
        "Nachname": nach,
        "EMail": c.get("email", ""),
        "PersonalisierterSatz": c.get("personal_sentence", "") or "",
        "ZukunftsHinweis": c.get("future_hint", "") or "",
    }


def _build_mailmerge_xlsx(cands: list[dict]) -> bytes:
    """
    Build a single .xlsx with three tabs (Angenommen / AbsageInterview /
    AbsageOhneInterview). Each tab holds only its category's rows, so each is a
    standalone Word mail-merge recipient list. Empty categories still get a
    header-only sheet so every Word template always has its data source.
    """
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for status in _EXPORT_STATUSES:
            rows = [_mailmerge_row(c) for c in cands if c.get("export_status") == status]
            df = pd.DataFrame(rows, columns=_MERGE_COLUMNS)
            df.to_excel(writer, sheet_name=_EXPORT_TAB[status], index=False)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_session_data(session_id: int) -> dict | None:
    with get_db() as db:
        s = db.get(Session, session_id)
        if not s:
            return None
        profile = db.get(Profile, s.profile_id) if s.profile_id else None
        criteria: list[RubricCriterion] = []
        if profile and profile.rubric_id:
            rubric = db.get(Rubric, profile.rubric_id)
            if rubric:
                criteria = list(rubric.criteria)

        candidates = db.query(Candidate).filter(Candidate.session_id == session_id).all()
        candidate_data = []
        for c in candidates:
            ev = c.evaluation
            documents = [
                {
                    "id": d.id, "filename": d.filename, "kind": d.kind,
                    "content_text": d.content_text, "pdf_blob": d.pdf_blob,
                    "is_primary": d.is_primary,
                }
                for d in c.documents
            ]
            reviews = [
                {
                    "user_id": r.user_id,
                    "reviewer": (r.user.name or r.user.username) if r.user else "?",
                    "recommendation": r.recommendation,
                    "comment": r.comment,
                }
                for r in c.reviews
            ]
            candidate_data.append({
                "id": c.id,
                "name": c.name or "(unknown)",
                "email": c.email,
                "gender": c.gender or "unknown",
                "ocr_used": bool(c.ocr_used),
                "no_cv": bool(c.no_cv),
                "reviewer_comment": c.reviewer_comment or "",
                "interview_decision": c.interview_decision or "undecided",
                "export_status": c.export_status or "",
                "personal_sentence": c.personal_sentence or "",
                "future_hint": c.future_hint or "",
                "reviews": reviews,
                "documents": documents,
                "attachment_found": c.attachment_found,
                "cv_language": c.cv_language_label,
                "language_accepted": c.effective_language_accepted,
                "cv_text": c.cv_text,
                "pdf_blob": c.pdf_blob,
                "overall_score": ev.overall_score if ev else None,
                "disqualified": ev.disqualified if ev else None,
                "disqualify_reason": ev.disqualify_reason if ev else None,
                "fit_summary": ev.fit_summary if ev else "",
                "recommendation": ev.recommendation if ev else "",
                "criterion_scores": ev.criterion_scores if ev else {},
                "raw_llm_response": ev.raw_llm_response if ev else "",
                "error_message": ev.error_message if ev else None,
                "evaluated": ev is not None,
            })

        return {
            "session": {
                "id": s.id,
                "name": s.name,
                "status": s.status,
                "ollama_model": s.ollama_model,
                "mbox_path": s.mbox_path,
            },
            "profile": {
                "name": profile.name if profile else "—",
                "role_title": profile.role_title if profile else "—",
                "subject_filter": profile.subject_filter if profile else "",
                "accepted_languages": profile.accepted_languages if profile else ["de", "en"],
            },
            "criteria": [
                {"id": c.id, "name": c.name, "weight": c.weight, "is_hd": c.is_hard_disqualifier}
                for c in criteria
            ],
            "candidates": candidate_data,
        }


# ---------------------------------------------------------------------------
# Build results DataFrame
# ---------------------------------------------------------------------------

def _build_results_df(candidates: list[dict], criteria: list[dict]) -> pd.DataFrame:
    """Build the display DataFrame, all candidates sorted by score descending."""
    rows = []

    sorted_cands = sorted(
        [c for c in candidates if c["evaluated"]],
        key=lambda c: c["overall_score"] or 0,
        reverse=True,
    ) + [c for c in candidates if not c["evaluated"]]

    for rank, c in enumerate(sorted_cands, 1):
        score = c["overall_score"]
        _gender_icon = {"male": "Male ♂", "female": "Female ♀"}.get(c.get("gender", "unknown"), "—")
        row: dict[str, Any] = {
            "Rank": rank,
            "Name": c["name"],
            "Email": c["email"],
            "Gender": _gender_icon,
            "Score": float(score) if score is not None else 0.0,
            "Status": "🚫 Disqualified" if c["disqualified"] else ("✅ Qualified" if c["evaluated"] else "⏳ Pending"),
            "Decision": _DECISION_TABLE.get(c.get("interview_decision", "undecided"), "•"),
            "Outcome": {"HIRED": "✅ Hired", "INTERVIEW_REJECTED": "❌ Int→rej",
                        "NO_INTERVIEW_REJECTED": "❌ No-int"}.get(c.get("export_status", ""), ""),
            "_id": c["id"],
            "_disqualified": bool(c["disqualified"]),
        }
        for crit in criteria:
            scores_dict = c.get("criterion_scores", {})
            crit_data = scores_dict.get(crit["name"])
            row[crit["name"]] = int(crit_data["score"]) if crit_data else 0
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Filter helpers
# ---------------------------------------------------------------------------

def _apply_filters(
    candidates: list[dict],
    status_filter: str,
    min_score: float,
    language_filter: list[str],
    decision_filter: str = "All",
) -> list[dict]:
    result = candidates
    if status_filter == "Qualified only":
        result = [c for c in result if c["evaluated"] and not c["disqualified"]]
    elif status_filter == "Disqualified only":
        result = [c for c in result if c["evaluated"] and c["disqualified"]]
    if min_score > 0:
        result = [c for c in result if (c["overall_score"] or 0) >= min_score]
    if language_filter:
        result = [c for c in result if c["cv_language"] in language_filter]
    if decision_filter and decision_filter != "All":
        result = [c for c in result if c.get("interview_decision", "undecided") == decision_filter]
    return result


# ---------------------------------------------------------------------------
# Reviewer persistence + rejection email control
# ---------------------------------------------------------------------------

_DECISION_OPTIONS = ["undecided", "interview", "rejected"]
_DECISION_LABEL = {"undecided": "• Undecided", "interview": "✅ Interview", "rejected": "❌ Reject"}
_DECISION_TABLE = {"undecided": "•", "interview": "✅", "rejected": "❌"}
_REC_OPTIONS = ["", "Strong Yes", "Yes", "Maybe", "No", "Strong No"]


def _update_candidate_meta(candidate_id: int, name: str, gender: str) -> None:
    """Persist corrective metadata edits (name, gender) — any member may do this."""
    with get_db() as db:
        c = db.get(Candidate, candidate_id)
        if c is None:
            return
        c.name = name.strip() or c.name
        c.gender = gender


def _update_candidate_export(candidate_id: int, export_status: str,
                             personal_sentence: str, future_hint: str) -> None:
    """Persist the mail-merge outcome status + PersonalisierterSatz / ZukunftsHinweis."""
    with get_db() as db:
        c = db.get(Candidate, candidate_id)
        if c is None:
            return
        c.export_status = export_status or None
        c.personal_sentence = personal_sentence.strip() or None
        c.future_hint = future_hint.strip() or None


def _upsert_my_review(candidate_id: int, user_id: int, recommendation: str, comment: str) -> None:
    """Insert/update the current user's own review of a candidate."""
    from datetime import datetime, timezone

    from db.models import CandidateReview
    with get_db() as db:
        r = (
            db.query(CandidateReview)
            .filter(CandidateReview.candidate_id == candidate_id,
                    CandidateReview.user_id == user_id)
            .first()
        )
        now = datetime.now(timezone.utc)
        if r is None:
            db.add(CandidateReview(
                candidate_id=candidate_id, user_id=user_id,
                recommendation=recommendation, comment=comment.strip(),
                created_at=now, updated_at=now,
            ))
        else:
            r.recommendation = recommendation
            r.comment = comment.strip()
            r.updated_at = now


def _set_final_decision(candidate_id: int, decision: str, user_id: int) -> None:
    """Set the FINAL interview decision (recruiter/admin only)."""
    from datetime import datetime, timezone

    with get_db() as db:
        c = db.get(Candidate, candidate_id)
        if c is None:
            return
        c.interview_decision = decision
        c.decision_by = user_id
        c.decision_at = datetime.now(timezone.utc)


def _render_email_controls(cand: dict, role_title: str) -> None:
    """
    Render client-side email buttons (rejection + interview invite).

    Emails open on the reviewer's own device via the browser (mailto: → default
    mail app, or an Outlook-web compose tab), so they work even though the app
    itself runs on a server. Uses the current user's per-user email settings.
    """
    from pipeline.evaluator import build_interview_url, build_rejection_url
    from utils.auth import current_user
    from utils.settings import get_email_settings

    cfg = get_email_settings((current_user() or {}).get("id"))
    method, sender = cfg["method"], cfg["from"]
    gender = cand.get("gender", "unknown")
    cid, email, name = cand["id"], cand["email"], cand["name"]
    web = method == "outlook_web"

    invite_url = build_interview_url(method, email, name, role_title, gender, sender, cfg["booking_link"])
    reject_url = build_rejection_url(method, email, name, role_title, gender, sender)

    st.link_button(
        "📅 Invite to interview" + (" (Outlook web)" if web else ""),
        invite_url, key=f"invite_{cid}", type="primary",
    )
    if not cfg["booking_link"]:
        st.caption("Tip: set a booking link in ⚙️ Settings → Interviews to include a self-scheduling URL.")
    st.link_button(
        "✉️ Send rejection" + (" (Outlook web)" if web else ""),
        reject_url, key=f"reject_{cid}",
    )


# ---------------------------------------------------------------------------
# Live background-evaluation progress
# ---------------------------------------------------------------------------

@st.fragment(run_every=3)
def _render_live_progress(session_id: int) -> None:
    """Auto-refreshing progress while a background evaluation runs."""
    from pipeline.eval_runner import session_progress
    from ui.progress_ui import render_candidate_progress

    done, total, _status = evaluation_progress(session_id)
    prog = session_progress(session_id)

    st.subheader("⚙️ Evaluation in progress…")
    if prog and prog.get("name"):
        render_candidate_progress(
            title="Evaluating",
            done=prog.get("done", done),
            total=prog.get("total", total),
            name=prog["name"],
            steps=prog.get("steps", []),
            current_idx=prog.get("step_idx", 0),
        )
    else:
        pct = (done / total) if total else 0.0
        st.progress(pct, text=f"Evaluating: {done} / {total} candidates")
    st.caption("You can leave this page — evaluation keeps running in the background.")

    if not is_running(session_id):
        # Thread finished: refresh the whole page to show the results table.
        st.rerun()


# ---------------------------------------------------------------------------
# Incremental re-upload (add new applications to an existing session)
# ---------------------------------------------------------------------------

def _render_reupload(session_id: int, subject_filter: str, accepted_languages: list[str]) -> None:
    with st.expander("➕ Add more applications (re-upload mbox)"):
        st.caption(
            "Upload an updated mbox. Only senders not already in this session are "
            "added and evaluated; existing candidates are left untouched."
        )
        new_mbox = st.file_uploader("Upload .mbox file", type=["mbox"], key=f"reupload_{session_id}")
        if new_mbox is not None and st.button("Parse & add new applications", key=f"addbtn_{session_id}"):
            from ui.session_setup import _run_parsing

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mbox") as tmp:
                tmp.write(new_mbox.getbuffer())
                tmp_path = tmp.name

            st.markdown("**📨 Parsing new applications…**")
            added = _run_parsing(
                session_id=session_id,
                mbox_path=tmp_path,
                subject_filter=subject_filter,
                accepted_languages=accepted_languages,
                incremental=True,
            )
            if added:
                start_session_evaluation(session_id)
            st.rerun()


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render() -> None:
    session_id = st.session_state.get("active_session_id")

    if session_id is None:
        st.title("📊 Session Results")
        st.info("No session selected. Go to **Home** and open a session.")
        if st.button("← Home"):
            st.session_state.page = "home"
            st.rerun()
        return

    # Membership gate: only admins, the owner, or members may view a process.
    user = current_user()
    if not can_access_session(user, session_id):
        st.error("You don't have access to this hiring process. Ask an admin to add you.")
        if st.button("← Home"):
            st.session_state.page = "home"
            st.rerun()
        return

    data = _load_session_data(session_id)
    if data is None:
        st.error("Session not found.")
        return

    session = data["session"]
    profile = data["profile"]
    candidates = data["candidates"]
    criteria = data["criteria"]

    # ---- Header ----
    st.title(f"📊 {session['name']}")
    st.caption(
        f"Profile: **{profile['name']}** ({profile['role_title']}) &nbsp;·&nbsp; "
        f"Model: `{session['ollama_model']}` &nbsp;·&nbsp; "
        f"Status: **{session['status']}**"
    )

    if not candidates:
        st.info("No candidates found in this session.")
        return

    # ---- Live background-evaluation progress ----
    # Only a genuinely live thread shows the spinner; a session left "running" by a
    # server restart falls through to the Resume control instead of hanging forever.
    done, total_c, _status = evaluation_progress(session_id)
    if is_running(session_id):
        _render_live_progress(session_id)
        return  # show only progress while evaluating; full table renders once done

    # Resume control for partially-evaluated sessions (e.g. after a restart).
    if done < total_c:
        st.warning(f"{total_c - done} candidate(s) not yet evaluated.")
        if st.button("▶ Resume evaluation", type="primary"):
            start_session_evaluation(session_id)
            st.rerun()

    # ---- Summary metrics ----
    total = len(candidates)
    evaluated = sum(1 for c in candidates if c["evaluated"])
    disqualified = sum(1 for c in candidates if c["evaluated"] and c["disqualified"])
    qualified = evaluated - disqualified
    all_scores = [c["overall_score"] for c in candidates if c["evaluated"] and c["overall_score"] is not None]
    qual_scores = [c["overall_score"] for c in candidates if c["evaluated"] and not c["disqualified"] and c["overall_score"] is not None]
    avg_score_all = sum(all_scores) / len(all_scores) if all_scores else 0.0
    avg_score_qual = sum(qual_scores) / len(qual_scores) if qual_scores else 0.0

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total", total)
    m2.metric("Evaluated", evaluated)
    m3.metric("Qualified", qualified)
    m4.metric("Disqualified", disqualified)
    m5.metric("Avg Score (all)", f"{avg_score_all:.1f}" if all_scores else "—")
    m6.metric("Avg Score (qualified)", f"{avg_score_qual:.1f}" if qual_scores else "—")

    # Gender breakdown (for diversity stats; inferred at parse, editable per candidate).
    g_male = sum(1 for c in candidates if c.get("gender") == "male")
    g_female = sum(1 for c in candidates if c.get("gender") == "female")
    g_unknown = total - g_male - g_female
    st.caption(f"Gender — ♂ {g_male} male · ♀ {g_female} female · ? {g_unknown} unknown")

    st.markdown("---")

    # ---- Action row ----
    act1, act2, act3 = st.columns([1, 1, 2])
    with act1:
        if st.button("🔄 Re-run with different profile", width="stretch"):
            st.session_state.page = "session_setup"
            st.session_state.active_session_id = None
            st.session_state.rerun_mbox_path = session.get("mbox_path")
            st.session_state.pop("setup_stage", None)
            st.rerun()

    # Incremental re-upload (add new applications without reprocessing existing).
    _render_reupload(
        session_id,
        profile.get("subject_filter", ""),
        profile.get("accepted_languages", ["de", "en"]),
    )

    # ---- Filter bar ----
    st.subheader("Filters")
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.5])

    with f1:
        status_filter = st.radio(
            "Status",
            options=["All", "Qualified only", "Disqualified only"],
            horizontal=True,
            index=0,
        )
    with f2:
        decision_filter = st.selectbox(
            "Interview decision",
            options=["All"] + _DECISION_OPTIONS,
            format_func=lambda d: d if d == "All" else _DECISION_LABEL[d],
        )
    with f3:
        min_score = st.slider("Min score", min_value=0, max_value=100, value=0, step=5)
    with f4:
        all_languages = sorted({c["cv_language"] for c in candidates if c["cv_language"] != "Unknown"})
        language_filter = st.multiselect("Language", options=all_languages, default=[])

    filtered = _apply_filters(candidates, status_filter, min_score, language_filter, decision_filter)
    st.caption(f"Showing {len(filtered)} of {total} candidates")

    # ---- Results table ----
    st.markdown("---")
    results_df = _build_results_df(filtered, criteria)
    display_df = results_df.drop(columns=["_id", "_disqualified"], errors="ignore")

    # Build column config: Score as ProgressColumn, criteria as NumberColumn
    col_config: dict[str, Any] = {
        "Score": st.column_config.ProgressColumn(
            "Score",
            min_value=0,
            max_value=100,
            format="%.1f",
        ),
    }
    for crit in criteria:
        hd_marker = " 🚫" if crit["is_hd"] else ""
        col_config[crit["name"]] = st.column_config.NumberColumn(
            f"{crit['name']}{hd_marker}",
            min_value=0,
            max_value=3,
            format="%d / 3",
            help=f"Weight: {crit['weight']:.0f}%{' · Hard disqualifier' if crit['is_hd'] else ''}",
        )

    def _style_row(row: pd.Series) -> list[str]:
        dq = results_df.loc[row.name, "_disqualified"] if row.name in results_df.index else False
        if dq:
            return ["background-color: #fde8e8; color: #888"] * len(row)
        return [""] * len(row)

    styled = display_df.style.apply(_style_row, axis=1)
    table_event = st.dataframe(
        styled, column_config=col_config, width="stretch", hide_index=True,
        on_select="rerun", selection_mode="multi-row", key=f"results_table_{session_id}",
    )

    # ---- Export selected candidates (CVs + scores) ----
    sel_positions = []
    try:
        sel_positions = table_event.selection.rows  # positional indices into results_df
    except Exception:
        sel_positions = []

    select_all = st.checkbox(f"Select all shown ({len(results_df)})", key=f"selall_{session_id}")
    if select_all:
        ordered_ids = [int(results_df.iloc[i]["_id"]) for i in range(len(results_df))]
    else:
        ordered_ids = [int(results_df.iloc[i]["_id"]) for i in sel_positions]

    safe_name = session["name"].replace(" ", "_")
    if ordered_ids:
        id_to_cand = {c["id"]: c for c in candidates}
        selected_cands = [id_to_cand[i] for i in ordered_ids if i in id_to_cand]
        st.caption(f"📤 {len(selected_cands)} candidate(s) selected for export.")
        ex1, ex2, ex3 = st.columns([1.4, 1.4, 1.2])
        with ex3:
            include_all = st.checkbox("Include all attachments", key=f"inclall_{session_id}",
                                      help="Otherwise just the primary CV per candidate.")
        with ex1:
            zip_bytes = _build_cv_zip(
                session_id, tuple(sorted(ordered_ids)), include_all,
                _export_signature(session_id),
            )
            st.download_button(
                "⬇ Download CVs + reports (ZIP)", data=zip_bytes,
                file_name=f"cvs_{safe_name}.zip", mime="application/zip", width="stretch",
            )
        with ex2:
            st.download_button(
                "⬇ Download scores report (CSV)",
                data=_build_report_csv(selected_cands, criteria),
                file_name=f"report_{safe_name}.csv", mime="text/csv", width="stretch",
            )
    else:
        st.caption("📤 Tick rows in the table (or **Select all shown**) to export their CVs + a scores report.")

    # ---- Word mail-merge export (session-wide; grouped by outcome status) ----
    if can_send_email():
        categorized = [c for c in candidates if c.get("export_status") in _EXPORT_STATUSES]
        counts = {s: sum(1 for c in categorized if c["export_status"] == s) for s in _EXPORT_STATUSES}
        mm1, mm2 = st.columns([1.4, 2.6])
        with mm1:
            st.download_button(
                "⬇ Export mail-merge (.xlsx)",
                data=_build_mailmerge_xlsx(candidates),
                file_name=f"mailmerge_{safe_name}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
                disabled=not categorized,
                help="3 tabs (Angenommen / AbsageInterview / AbsageOhneInterview) for Word mail merge.",
            )
        with mm2:
            st.caption(
                f"Set each candidate's **Outcome status** in their detail below. "
                f"Categorized: ✅ {counts['HIRED']} hired · "
                f"❌ {counts['INTERVIEW_REJECTED']} interviewed→rejected · "
                f"❌ {counts['NO_INTERVIEW_REJECTED']} rejected(no interview)."
            )

    # ---- Candidate detail expanders ----
    st.markdown("---")
    st.subheader("Candidate Detail")
    st.caption("Click a candidate to expand their full evaluation.")

    sorted_candidates = sorted(
        [c for c in filtered if c["evaluated"]],
        key=lambda c: c["overall_score"] or 0,
        reverse=True,
    ) + [c for c in filtered if not c["evaluated"]]

    _REC_COLOUR = {
        "Strong Yes": "green", "Yes": "green",
        "Maybe": "orange",
        "No": "red", "Strong No": "red",
    }

    for rank, cand in enumerate(sorted_candidates, 1):
        score_val = cand["overall_score"]
        score_str = f"{score_val:.1f}" if score_val is not None else "—"
        rec = cand.get("recommendation", "")
        dq_badge = " 🚫" if cand.get("disqualified") else ""
        rec_badge = f" · {rec}" if rec else ""
        label = f"#{rank}  {cand['name']}  ·  Score: {score_str}{dq_badge}{rec_badge}"

        with st.expander(label):
            top_left, top_right = st.columns([3, 1])

            with top_left:
                st.markdown(f"**Email:** {cand['email']}")
                lang_note = "" if cand["language_accepted"] else " *(not accepted)*"
                st.markdown(f"**Language:** {cand['cv_language']}{lang_note}")
                if cand.get("no_cv"):
                    st.warning("⚠️ No CV attached — scored on email/other documents only.")
                if cand.get("ocr_used"):
                    st.info("📄 CV text recovered via vision OCR (scanned PDF).")
                if not cand["attachment_found"]:
                    st.warning("No PDF attachment found for this candidate.")

            with top_right:
                if cand["evaluated"]:
                    st.metric("Score", f"{score_val:.1f} / 100" if score_val is not None else "—")
                    if rec:
                        colour = _REC_COLOUR.get(rec, "grey")
                        st.markdown(f"**Recommendation:** :{colour}[{rec}]")
                    if cand["disqualified"]:
                        st.error(f"🚫 Disqualified\n\n{cand['disqualify_reason'] or ''}")

                # Email controls only for recruiters/admins (client-side, per-user settings)
                if can_send_email():
                    _render_email_controls(cand, profile["role_title"])

                # Re-run button (recruiters/admins only)
                if can_run_sessions() and st.button("🔄 Re-run evaluation", key=f"rerun_{cand['id']}"):
                    st.session_state[f"_rerun_{cand['id']}"] = True
                    st.rerun()

            # ---- Final decision (recruiter/admin) ----
            if can_set_final_decision():
                fd1, fd2 = st.columns([1, 3])
                with fd1:
                    d_idx = _DECISION_OPTIONS.index(cand["interview_decision"]) \
                        if cand["interview_decision"] in _DECISION_OPTIONS else 0
                    final_dec = st.selectbox(
                        "Final decision", _DECISION_OPTIONS, index=d_idx,
                        format_func=lambda d: _DECISION_LABEL[d], key=f"dec_{cand['id']}",
                    )
                with fd2:
                    new_name = st.text_input("Name (correct if wrong)", value=cand["name"],
                                             key=f"name_{cand['id']}")
                    g_opts = ["unknown", "male", "female"]
                    g_idx = g_opts.index(cand["gender"]) if cand["gender"] in g_opts else 0
                    new_gender = st.selectbox(
                        "Gender", g_opts, index=g_idx,
                        format_func=lambda g: {"unknown": "Unknown", "male": "Male ♂",
                                               "female": "Female ♀"}[g],
                        key=f"gender_{cand['id']}",
                    )
                # Mail-merge outcome status + personalization fields.
                st.markdown("**📧 Mail-merge (Word export)**")
                _status_opts = [""] + _EXPORT_STATUSES
                s_idx = _status_opts.index(cand["export_status"]) \
                    if cand["export_status"] in _status_opts else 0
                new_status = st.selectbox(
                    "Outcome status", _status_opts, index=s_idx,
                    format_func=lambda s: _EXPORT_STATUS_LABEL[s], key=f"exps_{cand['id']}",
                )
                new_personal = st.text_input(
                    "PersonalisierterSatz (optional)", value=cand["personal_sentence"],
                    key=f"pers_{cand['id']}",
                    placeholder="One sentence referencing the interview/CV…",
                )
                new_future = st.text_area(
                    "ZukunftsHinweis (optional)", value=cand["future_hint"],
                    key=f"fut_{cand['id']}", height=68,
                    placeholder="For rejections whose profile could fit a future project…",
                )
                if st.button("💾 Save decision & details", key=f"savefinal_{cand['id']}",
                             type="primary"):
                    _update_candidate_meta(cand["id"], new_name, new_gender)
                    _set_final_decision(cand["id"], final_dec, user["id"])
                    _update_candidate_export(cand["id"], new_status, new_personal, new_future)
                    st.success("Saved.")
                    st.rerun()
            else:
                st.caption(f"Final decision: {_DECISION_LABEL.get(cand['interview_decision'], '—')}")

            # ---- My review (everyone with access) ----
            my = next((r for r in cand.get("reviews", []) if r["user_id"] == user["id"]), None)
            with st.form(f"myreview_{cand['id']}"):
                st.markdown("**📝 My assessment**")
                mr1, mr2 = st.columns([1, 3])
                with mr1:
                    r_idx = _REC_OPTIONS.index(my["recommendation"]) \
                        if my and my["recommendation"] in _REC_OPTIONS else 0
                    my_rec = st.selectbox(
                        "Recommendation", _REC_OPTIONS, index=r_idx,
                        format_func=lambda r: r or "—", key=f"myrec_{cand['id']}",
                    )
                with mr2:
                    my_comment = st.text_area(
                        "Comment", value=my["comment"] if my else "",
                        key=f"mycmt_{cand['id']}", placeholder="Your notes on this candidate…",
                    )
                if st.form_submit_button("💾 Save my assessment", type="primary"):
                    _upsert_my_review(cand["id"], user["id"], my_rec, my_comment)
                    st.success("Saved.")
                    st.rerun()

            # ---- All reviews from the team ----
            other_reviews = [r for r in cand.get("reviews", []) if r["user_id"] != user["id"]]
            if other_reviews:
                st.markdown("**Team assessments**")
                for r in other_reviews:
                    rec = f" — *{r['recommendation']}*" if r["recommendation"] else ""
                    st.markdown(f"- **{r['reviewer']}**{rec}: {r['comment'] or '_(no comment)_'}")

            # Inline re-run flow (triggered above)
            if st.session_state.pop(f"_rerun_{cand['id']}", False):
                with st.status(f"🔄 Re-evaluating {cand['name']}…", expanded=True) as rr_status:
                    from ui.session_setup import rerun_single_candidate
                    ok = rerun_single_candidate(cand["id"], session_id, rr_status)
                    rr_status.update(
                        label=f"✅ Re-evaluation complete" if ok else "❌ Re-evaluation failed",
                        state="complete" if ok else "error",
                    )
                st.rerun()  # refresh to show updated results

            if cand.get("error_message"):
                st.error(f"Evaluation error: {cand['error_message']}")

            if cand.get("fit_summary"):
                st.markdown("**Fit Summary**")
                st.markdown(cand["fit_summary"])

            if cand.get("criterion_scores") and criteria:
                st.markdown("**Criterion Breakdown**")
                for crit in criteria:
                    crit_data = cand["criterion_scores"].get(crit["name"])
                    score_n = crit_data.get("score", "—") if crit_data else "—"
                    just = crit_data.get("justification", "") if crit_data else ""
                    hd_tag = " 🚫" if crit["is_hd"] else ""
                    st.markdown(
                        f"- **{crit['name']}** ({crit['weight']:.0f}%){hd_tag}: "
                        f"**{score_n}/3** — {just}"
                    )

            # Raw LLM responses for debugging
            raw_combined = cand.get("raw_llm_response", "")
            if raw_combined:
                with st.expander("🔬 Raw LLM responses (debug)"):
                    try:
                        import json as _json
                        raw_dict = _json.loads(raw_combined)
                        for call_name, raw_text in raw_dict.items():
                            if raw_text:
                                st.markdown(f"**{call_name.capitalize()} call:**")
                                st.code(raw_text, language=None)
                    except Exception:
                        st.code(raw_combined, language=None)

            # ---- Full application: every attached document ----
            documents = cand.get("documents", [])
            if documents:
                with st.expander(f"📎 Documents ({len(documents)}) — full application"):
                    for d in documents:
                        kind_badge = f"`{d['kind']}`"
                        primary_badge = " ⭐ primary" if d["is_primary"] else ""
                        head_l, head_r = st.columns([4, 1])
                        head_l.markdown(f"**{d['filename']}** &nbsp; {kind_badge}{primary_badge}")
                        if d.get("pdf_blob"):
                            head_r.download_button(
                                "⬇ Download",
                                data=d["pdf_blob"],
                                file_name=d["filename"] or "document.pdf",
                                mime="application/pdf",
                                key=f"doc_dl_{d['id']}",
                                width="stretch",
                            )
                            # Lazy preview: render only when the user asks (expander bodies
                            # always execute, so we gate on session_state, not the expander).
                            show_key = f"show_pdf_{d['id']}"
                            shown = st.session_state.get(show_key, False)
                            if st.button(
                                "🙈 Hide preview" if shown else "🔍 Show preview",
                                key=f"toggle_pdf_{d['id']}",
                            ):
                                st.session_state[show_key] = not shown
                                st.rerun()
                            if st.session_state.get(show_key, False):
                                for p_idx, page_png in enumerate(_render_pdf_cached(d["pdf_blob"]), 1):
                                    st.image(page_png, caption=f"Page {p_idx}", width="stretch")
                        if d.get("content_text"):
                            with st.popover("📝 Extracted text"):
                                st.text(d["content_text"])
                        st.markdown("---")

            if cand.get("cv_text"):
                with st.expander("📝 Combined scoring text (anonymized — what the LLM sees)"):
                    st.text(cand["cv_text"])
