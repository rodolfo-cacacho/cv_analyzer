"""
Session setup wizard.

Stage 1 (config): session name, profile selector, mbox upload, model selector, Parse button.
Stage 2 (review): candidate preview table with language overrides, Run Evaluation button.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from db.database import get_db
from db.models import (
    Candidate,
    CandidateDocument,
    Evaluation,
    Profile,
    Rubric,
    RubricCriterion,
    Session,
)
from pipeline.anonymizer import debias_text, extract_identity
from pipeline.cv_extractor import build_candidate_document_text
from pipeline.eval_runner import start_session_evaluation
from pipeline.evaluator import (
    DEFAULT_MODEL,
    LLMBackendError,
    RubricCriterionSpec,
    build_scoring_chain,
    build_summary_chain,
    evaluate_candidate,
    get_available_models,
)
from pipeline.language_detector import detect_language, is_accepted
from pipeline.mbox_parser import count_candidates, iter_candidates
from ui.progress_ui import render_candidate_progress

logger = logging.getLogger("applicant_evaluator.session_setup")


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_profiles() -> list[Profile]:
    with get_db() as db:
        profiles = db.query(Profile).order_by(Profile.name).all()
        for p in profiles:
            if p.rubric:
                _ = len(p.rubric.criteria)
        return profiles


def _load_session(session_id: int) -> Session | None:
    with get_db() as db:
        s = db.get(Session, session_id)
        if s:
            _ = s.profile
            if s.profile and s.profile.rubric:
                _ = s.profile.rubric.criteria
            _ = s.candidates
        return s


def _load_ollama_models() -> list[str]:
    try:
        return get_available_models()
    except LLMBackendError:
        return []


# ---------------------------------------------------------------------------
# Core pipeline: parse mbox → candidates in DB
# ---------------------------------------------------------------------------

def _run_parsing(
    session_id: int,
    mbox_path: str,
    subject_filter: str,
    accepted_languages: list[str],
    incremental: bool = False,
) -> list[dict]:
    """
    Parse the mbox, extract CV text and language for each candidate, and save
    them to the DB. Returns the parsed candidate list as dicts.

    Renders its own progress UI: an overall bar + a single current-candidate panel
    (checklist of actions) that is replaced as it moves to the next candidate. Full
    detail still goes to the log file via _step().

    incremental=False (default): replace any existing candidates for the session.
    incremental=True: keep existing candidates and add only senders not already
    present (dedup by email) — used for re-uploads.
    """
    def _step(msg: str) -> None:
        logger.info("[parse] %s", msg)

    t0 = time.monotonic()
    _step("📨 Reading mbox and filtering emails…")

    results = []
    seen_emails: set[str] = set()

    with get_db() as db:
        existing = db.query(Candidate).filter(Candidate.session_id == session_id).all()
        existing_emails = {c.email.lower() for c in existing}
        if incremental:
            # Keep existing; pre-seed the dedup set so known senders are skipped.
            seen_emails = set(existing_emails)
            _step(f"➕ Incremental: {len(seen_emails)} existing candidate(s) will be skipped.")
        else:
            for c in existing:
                db.delete(c)
            db.flush()

        # Total for the progress bar (header-only count; subtract known senders).
        try:
            all_senders = count_candidates(mbox_path, subject_filter)
            total = len(all_senders - existing_emails) if incremental else len(all_senders)
        except Exception:
            total = 0

        overall = st.progress(0.0, text=f"Parsing: 0 / {total} candidates")
        slot = st.empty()
        done_count = 0

        def _show(name: str, steps: list[str], idx: int) -> None:
            with slot.container():
                render_candidate_progress(
                    title="Parsing", done=done_count, total=total,
                    name=name, steps=steps, current_idx=idx,
                )

        # Lazy generator: only the current candidate's PDF bytes are in memory.
        for rc in iter_candidates(mbox_path, subject_filter):
            email_lower = rc.email.lower()
            if email_lower in seen_emails:
                continue
            seen_emails.add(email_lower)

            label = rc.name or email_lower

            # Step 0: document extraction (covers vision OCR internally).
            t1 = time.monotonic()
            step0 = "Extracting documents" if rc.pdfs else "Reading email text"
            _show(label, [step0, "Detecting language", "Identifying applicant",
                          "Anonymizing", "Saving"], 0)
            if rc.pdfs:
                n_pdfs = len(rc.pdfs)
                extra = f" ({n_pdfs} PDFs)" if n_pdfs > 1 else ""
                _step(f"📄 Classifying & processing documents{extra} for {label}…")
            else:
                _step(f"⚠️  No PDF attachment for {label} — using email text only")

            # Vision-aware: classify each document, route extraction, assemble combined
            # text + a per-document inventory. Returns email-only text when no PDFs.
            doc_result = build_candidate_document_text(rc.pdfs, rc.email_body)
            best_pdf_bytes = doc_result["primary_bytes"]
            cv_text = doc_result["combined_text"]
            ocr_used = doc_result["ocr_used"]
            no_cv = doc_result["no_cv"]
            documents = doc_result["documents"]
            attachment_found = bool(rc.pdfs)

            # Finalize the step list now that we know whether OCR ran (keeps k/N honest).
            extract_steps = [step0] + (["Vision OCR (scanned)"] if ocr_used else [])
            steps = extract_steps + ["Detecting language", "Identifying applicant",
                                     "Anonymizing", "Saving"]
            e = len(extract_steps)  # index of the first post-extraction step

            kinds = ", ".join(sorted({d["kind"] for d in documents})) or "none"
            note = " (vision OCR used)" if ocr_used else ""
            _step(f"   → {len(cv_text):,} chars · docs: {kinds}{note}"
                  f"{' · NO CV' if no_cv else ''} (took {time.monotonic()-t1:.1f}s)")

            # Detect language on the RAW combined text (before redaction).
            _show(label, steps, e)
            if cv_text.strip():
                _step(f"🔤 Detecting language for {label}…")
                lang_code, lang_label = detect_language(cv_text)
                lang_accepted = is_accepted(lang_code, accepted_languages)
                _step(f"   → {lang_label} ({'accepted' if lang_accepted else 'not accepted'})")
            else:
                lang_code, lang_label = "unknown", "Unknown"
                lang_accepted = False

            # Reliable identity (name + gender) from ALL signals, then anonymize the
            # scoring text so the LLM screens without bias (name/nationality/age/gender).
            _show(label, steps, e + 1)
            primary = next((d for d in documents if d.get("is_primary")), None)
            excerpt = (primary["text"] if primary else cv_text)[:1800]
            identity = extract_identity(
                {"subject": rc.subject, "from_email": rc.email,
                 "from_display": rc.name, "filenames": [fn for _, fn in rc.pdfs]},
                excerpt,
            )
            resolved_name = identity["full_name"] or rc.name or email_lower
            gender = identity["gender"]
            _show(label, steps, e + 2)  # Anonymizing
            clean_text, n_redactions = debias_text(
                cv_text, identity["full_name"], identity["redactions"], rc.email
            )
            _step(f"   🕵️ Identity: {resolved_name} ({gender}) · anonymized {n_redactions} identifier(s)")

            _show(label, steps, e + 3)  # Saving
            candidate = Candidate(
                session_id=session_id,
                name=resolved_name,
                email=email_lower,
                cv_text=clean_text,          # anonymized text is what scoring sees
                cv_language=lang_code,
                cv_language_label=lang_label,
                attachment_found=attachment_found,
                cv_truncated=False,
                ocr_used=ocr_used,
                no_cv=no_cv,
                gender=gender,
                language_accepted=lang_accepted,
                pdf_blob=best_pdf_bytes,
            )
            db.add(candidate)
            db.flush()

            # Store every attachment (+ email pseudo-doc) for full-application exploration.
            for idx, d in enumerate(documents):
                db.add(CandidateDocument(
                    candidate_id=candidate.id,
                    filename=d["filename"],
                    kind=d["kind"],
                    content_text=d["text"],
                    pdf_blob=d["bytes"],
                    is_primary=d["is_primary"],
                    order_index=idx,
                ))
            db.flush()

            results.append({
                "id": candidate.id,
                "Name": resolved_name or "(unknown)",
                "Email": email_lower,
                "Attachment": ("🖼️ OCR" if ocr_used else "✓") if attachment_found else "✗",
                "Language": lang_label,
                "Accepted": lang_accepted,
            })

            done_count += 1
            overall.progress(
                min(done_count / total, 1.0) if total else 1.0,
                text=f"Parsing: {done_count} / {total} candidates",
            )

    slot.empty()
    verb = "added" if incremental else "saved"
    _step(f"✅ Parsing complete — {len(results)} candidate(s) {verb} (took {time.monotonic()-t0:.1f}s)")
    st.success(f"✅ Parsed {len(results)} candidate(s).")
    return results



# ---------------------------------------------------------------------------
# Public: re-run a single candidate (called from session_results.py)
# ---------------------------------------------------------------------------

def rerun_single_candidate(candidate_id: int, session_id: int, status_widget) -> bool:
    """
    Re-evaluate one candidate in-place.  Deletes its existing Evaluation record
    and runs the two-call LLM pipeline.  Uses status_widget (an st.status()
    context already opened by the caller) for step display.

    Returns True on success, False on failure.
    """
    with get_db() as db:
        candidate = db.get(Candidate, candidate_id)
        session = db.get(Session, session_id)
        if not candidate or not session:
            status_widget.write("❌ Candidate or session not found.")
            return False

        profile = db.get(Profile, session.profile_id) if session.profile_id else None
        if not profile or not profile.rubric:
            status_widget.write("❌ Profile or rubric not found.")
            return False

        criteria = list(profile.rubric.criteria)
        role_description = profile.role_description
        ideal_candidate_description = profile.ideal_candidate_description or ""
        model_name = session.ollama_model

        # Delete existing evaluation
        if candidate.evaluation:
            db.delete(candidate.evaluation)
            db.flush()

    if not candidate.cv_text.strip():
        status_widget.write("❌ No CV text available — cannot re-evaluate.")
        return False

    criteria_specs = _build_criteria_specs(criteria)
    scoring_llm = build_scoring_chain(model_name)
    summary_llm = build_summary_chain(model_name)

    raw_responses: dict[str, str] = {}
    result = None
    error_msg = None

    try:
        def step_cb(msg: str) -> None:
            status_widget.write(msg)

        result, raw_responses = evaluate_candidate(
            scoring_llm, summary_llm,
            candidate.cv_text, role_description, criteria_specs,
            step_cb=step_cb,
            model_name=model_name,
            ideal_candidate_description=ideal_candidate_description,
        )
    except Exception as exc:
        error_msg = str(exc)
        logger.error("[rerun] Error for candidate %d: %s", candidate_id, exc, exc_info=True)
        logger.error("[rerun] Raw scoring: %s", raw_responses.get("scoring", "(none)"))
        logger.error("[rerun] Raw summary: %s", raw_responses.get("summary", "(none)"))
        status_widget.write(f"❌ Error: {exc}")

    combined_raw = json.dumps({
        "scoring": raw_responses.get("scoring", ""),
        "summary": raw_responses.get("summary", ""),
    })

    with get_db() as db:
        if result:
            # Gender is set at parse time (on raw text); not overwritten here.
            scores_dict = {
                name: {"score": cs.score, "justification": cs.justification}
                for name, cs in result.criterion_scores.items()
            }
            ev = Evaluation(
                candidate_id=candidate_id, session_id=session_id,
                overall_score=result.overall_score,
                disqualified=result.disqualified,
                disqualify_reason=result.disqualify_reason,
                fit_summary=result.fit_summary,
                recommendation=result.recommendation,
                raw_llm_response=combined_raw,
            )
            ev.criterion_scores = scores_dict
        else:
            ev = Evaluation(
                candidate_id=candidate_id, session_id=session_id,
                overall_score=0.0, disqualified=True,
                disqualify_reason="Evaluation failed (LLM error).",
                fit_summary="", recommendation="",
                raw_llm_response=combined_raw,
                error_message=error_msg,
            )
            ev.criterion_scores = {}
        db.add(ev)

    return result is not None


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _weight_total(criteria: list[RubricCriterion]) -> float:
    return sum(c.weight for c in criteria)


def _build_criteria_specs(criteria: list[RubricCriterion]) -> list[RubricCriterionSpec]:
    return [
        RubricCriterionSpec(
            id=str(c.id),
            name=c.name,
            weight=c.weight,
            description=c.description,
            is_hard_disqualifier=c.is_hard_disqualifier,
            score_anchors=c.anchors,
        )
        for c in criteria
    ]


# ---------------------------------------------------------------------------
# mbox inspector (diagnostic, shown in UI before parsing)
# ---------------------------------------------------------------------------

def _inspect_mbox_bytes(raw: bytes, subject_filter: str) -> dict:
    """Return diagnostic info about an mbox given its raw bytes."""
    import io as _io

    result = {
        "size_kb": len(raw) / 1024,
        "has_crlf": b"\r\n" in raw[:4096],
        "has_from_separator": False,
        "total_messages": 0,
        "subjects": [],
        "after_filter": 0,
        "error": None,
    }

    # Check for From-separator in first 4KB
    for line in raw[:4096].split(b"\n")[:20]:
        if line.startswith(b"From "):
            result["has_from_separator"] = True
            break

    # Try parsing via mailbox.mbox (needs a real file, normalized to LF)
    try:
        import mailbox as _mailbox
        import tempfile as _tempfile

        normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        with _tempfile.NamedTemporaryFile(delete=False, suffix=".mbox") as tmp:
            tmp.write(normalized)
            tmp_path = tmp.name

        from email.header import decode_header as _dh

        def _dec(raw_hdr: str) -> str:
            parts = _dh(raw_hdr or "")
            out = []
            for chunk, charset in parts:
                if isinstance(chunk, bytes):
                    out.append(chunk.decode(charset or "utf-8", errors="replace"))
                else:
                    out.append(chunk)
            return "".join(out).strip()

        mbox = _mailbox.mbox(tmp_path, factory=None)
        filter_lower = subject_filter.lower().strip()
        subjects = []
        after_filter = 0
        for msg in mbox:
            result["total_messages"] += 1
            subj = _dec(msg.get("Subject", "") or "")
            from_hdr = _dec(msg.get("From", "") or "")
            subjects.append((subj, from_hdr))
            if not filter_lower or filter_lower in subj.lower():
                after_filter += 1
        mbox.close()
        import os; os.unlink(tmp_path)
        result["subjects"] = subjects[:30]
        result["after_filter"] = after_filter
    except Exception as exc:
        result["error"] = str(exc)

    return result


def _render_mbox_inspector(mbox_file, selected_profile) -> None:
    """Show a collapsible mbox diagnostic panel when a file is uploaded."""
    if mbox_file is None:
        return

    with st.expander("🔍 Inspect mbox (debug)", expanded=False):
        mbox_file.seek(0)
        raw = mbox_file.read()
        mbox_file.seek(0)

        subject_filter = selected_profile.subject_filter if selected_profile else ""
        info = _inspect_mbox_bytes(raw, subject_filter)

        col1, col2, col3 = st.columns(3)
        col1.metric("File size", f"{info['size_kb']:.1f} KB")
        col2.metric("Messages found", info["total_messages"])
        col3.metric("After subject filter", info["after_filter"])

        if info["error"]:
            st.error(f"Parse error: {info['error']}")

        if info["has_crlf"] and not info["has_from_separator"]:
            st.error(
                "**Problem detected:** File has Windows CRLF line endings and no `From ` separator. "
                "Python's mbox parser requires Unix LF line endings.\n\n"
                "**Fix:** convert the file before uploading:\n"
                "```bash\n"
                "sed 's/\\r//' your_file.mbox > fixed.mbox\n"
                "```"
            )
        elif info["total_messages"] == 0:
            st.error(
                "**Problem:** mailbox.mbox found 0 messages. "
                "The file may not be in Unix mbox format, or may use CRLF line endings. "
                "Check the file with `python debug_mbox.py your_file.mbox` for details."
            )
            if info["has_crlf"]:
                st.warning("CRLF line endings detected — try converting with `sed 's/\\r//' file.mbox > fixed.mbox`")
        elif info["after_filter"] == 0:
            if subject_filter:
                st.warning(
                    f"**Subject filter `{subject_filter}` matched 0 of {info['total_messages']} messages.** "
                    "Check the subjects below and update your profile's subject filter."
                )
            else:
                st.warning(
                    f"**0 of {info['total_messages']} messages matched** (no subject filter set). "
                    "This is unexpected — check the file with `python debug_mbox.py`."
                )
        else:
            filter_label = subject_filter or "(none)"
            st.success(
                f"OK — {info['total_messages']} messages in file, "
                f"{info['after_filter']} match filter `{filter_label}`."
            )

        if info["subjects"]:
            st.markdown("**Subjects in file** (first 30):")
            for subj, from_hdr in info["subjects"]:
                filter_lower = subject_filter.lower().strip()
                matched = not filter_lower or filter_lower in subj.lower()
                icon = "✅" if matched else "⬜"
                st.markdown(f"{icon} `{subj[:80]}` — from `{from_hdr[:50]}`")


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render() -> None:
    st.title("🚀 New Session")

    if "setup_stage" not in st.session_state:
        st.session_state.setup_stage = "config"
    if "parsed_session_id" not in st.session_state:
        st.session_state.parsed_session_id = None
    if "parsed_candidates" not in st.session_state:
        st.session_state.parsed_candidates = []
    if "saved_mbox_path" not in st.session_state:
        st.session_state.saved_mbox_path = None

    profiles = _load_profiles()

    # -------------------------------------------------------------------------
    # Stage 1: Config
    # -------------------------------------------------------------------------
    if st.session_state.setup_stage == "config":
        st.markdown("Fill in the session details and upload your `.mbox` file, then click **Parse**.")

        if not profiles:
            st.warning("No profiles found. Please [create a profile](javascript:void(0)) first.")
            if st.button("Go to Profile Manager"):
                st.session_state.page = "profiles"
                st.rerun()
            return

        session_name = st.text_input(
            "Session name *",
            value=st.session_state.get("draft_session_name", ""),
            placeholder="e.g. HiWi Round 1 – June 2026",
        )
        st.session_state.draft_session_name = session_name

        profile_options = {p.id: f"{p.name} ({p.role_title})" for p in profiles}
        default_profile_id = st.session_state.get("draft_profile_id", list(profile_options.keys())[0])
        if default_profile_id not in profile_options:
            default_profile_id = list(profile_options.keys())[0]

        selected_profile_id = st.selectbox(
            "Profile *",
            options=list(profile_options.keys()),
            format_func=lambda pid: profile_options[pid],
            index=list(profile_options.keys()).index(default_profile_id),
        )
        st.session_state.draft_profile_id = selected_profile_id

        # Quick preview of selected profile's rubric
        selected_profile = next((p for p in profiles if p.id == selected_profile_id), None)
        if selected_profile and selected_profile.rubric:
            weight_total = _weight_total(selected_profile.rubric.criteria)
            wt_color = "green" if abs(weight_total - 100) < 0.01 else "red"
            with st.expander("Profile details", expanded=False):
                st.markdown(f"**Subject filter:** `{selected_profile.subject_filter or '(none — all emails)'}`")
                st.markdown(f"**Accepted languages:** {', '.join(selected_profile.accepted_languages)}")
                st.markdown(f"**Rubric criteria:** ({len(selected_profile.rubric.criteria)} criteria, total weight :{wt_color}[{weight_total:.0f}%])")
                for c in selected_profile.rubric.criteria:
                    hd = " 🚫 Hard disqualifier" if c.is_hard_disqualifier else ""
                    st.markdown(f"- **{c.name}** ({c.weight:.0f}%){hd}: {c.description}")

            if abs(weight_total - 100) > 0.01:
                st.error(
                    f"This profile's rubric weights sum to {weight_total:.1f}% (must be 100%). "
                    "Please fix the profile before running evaluation."
                )

        # mbox upload or re-use from re-run
        rerun_mbox = st.session_state.get("rerun_mbox_path")
        if rerun_mbox and Path(rerun_mbox).exists():
            st.info(f"Re-using mbox from previous session: `{rerun_mbox}`")
            use_existing = st.checkbox("Use existing mbox file", value=True)
            mbox_file = None if use_existing else st.file_uploader("Or upload a new .mbox file", type=["mbox"])
        else:
            use_existing = False
            mbox_file = st.file_uploader("Upload .mbox file *", type=["mbox"])

        # ---- mbox inspector (diagnostic) ----
        _render_mbox_inspector(mbox_file, selected_profile)

        # LLM model selector (served via the LiteLLM proxy)
        st.markdown("**LLM model**")
        available_models = _load_ollama_models()
        if available_models:
            default_idx = 0
            if DEFAULT_MODEL in available_models:
                default_idx = available_models.index(DEFAULT_MODEL)
            selected_model = st.selectbox("Model", available_models, index=default_idx)
        else:
            from utils.llm_config import get_llm_settings
            try:
                _base, _ = get_llm_settings()
                _detail = f"Tried `{_base}`."
            except Exception as cfg_exc:
                _detail = str(cfg_exc)
            st.error(
                "Cannot reach the LiteLLM proxy, so the model list is unavailable. "
                f"{_detail}\n\n"
                "Check that `LLM_BASE_URL` and `API_LITELLM_KEY` are set correctly "
                "(in the repo-root `.env` or the environment). When running on the host, "
                "use the published port, e.g. `http://localhost:4000`; inside Docker use "
                "the service name, e.g. `http://litellm:4000`."
            )
            selected_model = st.text_input("Model name (type manually)", value=DEFAULT_MODEL)

        st.session_state.selected_model = selected_model

        if st.button("Parse mbox", type="primary", width="stretch"):
            errors = []
            if not session_name.strip():
                errors.append("Session name is required.")
            if not selected_profile:
                errors.append("Select a profile.")
            if selected_profile and selected_profile.rubric and abs(_weight_total(selected_profile.rubric.criteria) - 100) > 0.01:
                errors.append("Profile rubric weights must sum to 100%.")

            mbox_path_to_use = None
            if use_existing and rerun_mbox:
                mbox_path_to_use = rerun_mbox
            elif mbox_file is not None:
                # Save uploaded file to a temp location
                suffix = ".mbox"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir="/tmp")
                tmp.write(mbox_file.read())
                tmp.close()
                mbox_path_to_use = tmp.name
            else:
                errors.append("Upload an .mbox file.")

            if errors:
                for e in errors:
                    st.error(e)
            else:
                # Create the session record, owned by the current user (auto-member).
                from utils.auth import current_user
                from db.models import SessionMember
                _uid = (current_user() or {}).get("id")
                with get_db() as db:
                    s = Session(
                        name=session_name.strip(),
                        profile_id=selected_profile_id,
                        mbox_path=mbox_path_to_use,
                        ollama_model=selected_model,
                        status="pending",
                        created_at=datetime.now(timezone.utc),
                        created_by=_uid,
                    )
                    db.add(s)
                    db.flush()
                    session_id = s.id
                    if _uid is not None:
                        db.add(SessionMember(session_id=session_id, user_id=_uid))

                st.subheader("📨 Parsing applications…")
                parsed = _run_parsing(
                    session_id=session_id,
                    mbox_path=mbox_path_to_use,
                    subject_filter=selected_profile.subject_filter,
                    accepted_languages=selected_profile.accepted_languages,
                )

                st.session_state.parsed_session_id = session_id
                st.session_state.parsed_candidates = parsed
                st.session_state.saved_mbox_path = mbox_path_to_use
                st.session_state.setup_stage = "review"
                st.rerun()

    # -------------------------------------------------------------------------
    # Stage 2: Review candidates + Run Evaluation
    # -------------------------------------------------------------------------
    elif st.session_state.setup_stage == "review":
        session_id = st.session_state.parsed_session_id
        parsed = st.session_state.parsed_candidates

        st.success(f"Parsed **{len(parsed)} candidate(s)** from the mbox.")

        if not parsed:
            st.warning("No emails matched the subject filter. Check your profile settings.")
            if st.button("← Back"):
                st.session_state.setup_stage = "config"
                st.rerun()
            return

        st.markdown("Review the parsed candidates below. You can override language acceptance per row.")

        # Build editable df
        df = pd.DataFrame(parsed)
        display_df = df[["Name", "Email", "Attachment", "Language", "Accepted"]].copy()

        edited = st.data_editor(
            display_df,
            width="stretch",
            disabled=["Name", "Email", "Attachment", "Language"],
            column_config={
                "Accepted": st.column_config.CheckboxColumn("Accepted", help="Override language acceptance"),
            },
            key="candidate_review_editor",
        )

        # Apply overrides back to DB
        def _apply_overrides() -> None:
            with get_db() as db:
                for idx, row in edited.iterrows():
                    cand_id = df.at[idx, "id"]
                    c = db.get(Candidate, cand_id)
                    if c:
                        original_accepted = df.at[idx, "Accepted"]
                        new_accepted = row["Accepted"]
                        c.language_override = new_accepted if new_accepted != original_accepted else None

        st.markdown("---")
        col_back, col_run = st.columns([1, 3])
        with col_back:
            if st.button("← Back"):
                st.session_state.setup_stage = "config"
                st.rerun()

        with col_run:
            if st.button("▶ Run Evaluation", type="primary", width="stretch"):
                _apply_overrides()

                # Load profile + criteria
                with get_db() as db:
                    s = db.get(Session, session_id)
                    profile = db.get(Profile, s.profile_id)
                    if not profile or not profile.rubric:
                        st.error("Profile or rubric not found.")
                        return
                    criteria = list(profile.rubric.criteria)
                    role_desc = profile.role_description
                    ideal_desc = profile.ideal_candidate_description or ""
                    model_name = s.ollama_model

                weight_total = _weight_total(criteria)
                if abs(weight_total - 100) > 0.01:
                    st.error(f"Rubric weights sum to {weight_total:.1f}% — must be 100% before running.")
                    return

                # Launch evaluation in a background thread so it survives navigation.
                # The model name was already stored on the session at parse time.
                start_session_evaluation(session_id)

                st.session_state.active_session_id = session_id
                st.session_state.setup_stage = "config"
                st.session_state.page = "session_results"
                st.rerun()
