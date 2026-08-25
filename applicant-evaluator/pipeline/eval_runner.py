"""
Headless, thread-safe session evaluation runner.

This module contains NO Streamlit calls so it can run in a background daemon
thread that survives the user navigating between pages. Progress is tracked
purely in the DB (Session.status + the count of Evaluation rows), which the UI
polls. Evaluation is resumable by construction: only candidates without an
Evaluation are processed, so the same function powers fresh runs, resumes after
a restart, and incremental re-uploads.

Public API:
  start_session_evaluation(session_id) -> bool   # False if already running
  is_running(session_id) -> bool
  evaluation_progress(session_id) -> (done, total, status)
  evaluate_session(session_id)                    # the headless core (blocking)
"""

from __future__ import annotations

import json
import logging
import threading
import time

from db.database import get_db
from db.models import Candidate, Evaluation, Profile, Session
from pipeline.evaluator import (
    RubricCriterionSpec,
    build_scoring_chain,
    build_summary_chain,
    evaluate_candidate,
)

logger = logging.getLogger("applicant_evaluator.eval_runner")

# Module-global registry of running evaluation threads. Persists across Streamlit
# reruns because the module is imported once per server process.
_RUNNING: dict[int, threading.Thread] = {}
_LOCK = threading.Lock()

# Live per-session progress published by the worker thread, polled by the UI.
# {session_id: {"name", "steps": [..], "step_idx", "done", "total"}}
_PROGRESS: dict[int, dict] = {}

# Eval step list for the full (non-skipped) path; markers advance step_idx.
_EVAL_STEPS = ["Scoring criteria (LLM)", "Computing weighted score", "Writing summary (LLM)"]
_STEP_MARKERS = ("📋", "🧮", "✍")  # scoring / computing / summary


def session_progress(session_id: int) -> dict | None:
    """Current per-candidate progress for the live UI, or None if not tracked."""
    with _LOCK:
        p = _PROGRESS.get(session_id)
        return dict(p) if p else None


def _criteria_specs_for(profile: Profile) -> list[RubricCriterionSpec]:
    specs = []
    if profile and profile.rubric:
        for c in profile.rubric.criteria:
            specs.append(
                RubricCriterionSpec(
                    id=str(c.id),
                    name=c.name,
                    weight=c.weight,
                    description=c.description,
                    is_hard_disqualifier=c.is_hard_disqualifier,
                    score_anchors=c.anchors,
                )
            )
    return specs


def _save_skip(session_id: int, candidate_id: int, reason: str) -> None:
    with get_db() as db:
        ev = Evaluation(
            candidate_id=candidate_id, session_id=session_id,
            overall_score=0.0, disqualified=True,
            disqualify_reason=reason, fit_summary="", recommendation="No",
        )
        ev.criterion_scores = {}
        db.add(ev)


def evaluate_session(session_id: int) -> None:
    """
    Evaluate every candidate in the session that does not yet have an Evaluation.

    Blocking; intended to be run inside a daemon thread. Each candidate is saved
    immediately (crash-safe). Sets Session.status to "running" on entry and
    "complete" on exit (even on error).
    """
    # Load everything needed up front (own DB session).
    with get_db() as db:
        session = db.get(Session, session_id)
        if not session:
            logger.error("[eval] Session %s not found", session_id)
            return
        session.status = "running"
        profile = db.get(Profile, session.profile_id) if session.profile_id else None
        criteria_specs = _criteria_specs_for(profile)
        role_description = profile.role_description if profile else ""
        ideal_desc = (profile.ideal_candidate_description or "") if profile else ""
        model_name = session.ollama_model

    if not criteria_specs:
        logger.error("[eval] Session %s has no rubric criteria — aborting", session_id)
        with get_db() as db:
            s = db.get(Session, session_id)
            if s:
                s.status = "complete"
        return

    logger.info("[eval] Building LLM chains for model: %s", model_name)
    scoring_chain = build_scoring_chain(model_name)
    summary_chain = build_summary_chain(model_name)

    # IDs of candidates still needing evaluation (resumable / incremental).
    with get_db() as db:
        pending_ids = [
            c.id
            for c in db.query(Candidate).filter(Candidate.session_id == session_id).all()
            if c.evaluation is None
        ]

    total = len(pending_ids)
    logger.info("[eval] Session %s: %d candidate(s) to evaluate", session_id, total)

    try:
        for i, candidate_id in enumerate(pending_ids, 1):
            with get_db() as db:
                candidate = db.get(Candidate, candidate_id)
                if candidate is None or candidate.evaluation is not None:
                    continue  # deleted or already done by another pass
                label = candidate.name or candidate.email
                cv_text = candidate.cv_text
                lang_ok = candidate.effective_language_accepted
                lang_label = candidate.cv_language_label
                no_cv = bool(candidate.no_cv)

            logger.info("[eval] ── Candidate %d/%d: %s ──", i, total, label)
            t_start = time.monotonic()

            def _publish(steps: list[str], step_idx: int) -> None:
                with _LOCK:
                    _PROGRESS[session_id] = {
                        "name": label, "steps": steps, "step_idx": step_idx,
                        "done": i - 1, "total": total,
                    }

            # Pre-LLM skips
            if not lang_ok:
                _publish(["Checking eligibility"], 1)
                _save_skip(session_id, candidate_id, f"CV language ({lang_label}) not accepted.")
                logger.info("[eval] Skipped (language): %s", label)
                continue
            if not cv_text.strip():
                _publish(["Checking eligibility"], 1)
                _save_skip(session_id, candidate_id, "No CV text found (missing PDF or extraction failed).")
                logger.info("[eval] Skipped (no CV text): %s", label)
                continue

            # Full evaluation — publish step progress as the LLM calls proceed.
            _publish(_EVAL_STEPS, 0)

            def _step_cb(m: str) -> None:
                logger.info("[eval]   %s", m)
                stripped = m.lstrip()
                # Map each phase marker to its absolute step index (active step).
                idx = next((j for j, mk in enumerate(_STEP_MARKERS)
                            if stripped.startswith(mk)), None)
                if idx is not None:
                    with _LOCK:
                        p = _PROGRESS.get(session_id)
                        if p is not None:
                            p["step_idx"] = idx

            raw_responses: dict[str, str] = {}
            result = None
            error_msg = None
            try:
                result, raw_responses = evaluate_candidate(
                    scoring_chain, summary_chain,
                    cv_text, role_description, criteria_specs,
                    step_cb=_step_cb,
                    model_name=model_name,
                    ideal_candidate_description=ideal_desc,
                    no_cv=no_cv,
                )
                logger.info(
                    "[eval] Done: %s | score=%.1f | rec=%s | %.1fs",
                    label, result.overall_score, result.recommendation,
                    time.monotonic() - t_start,
                )
            except Exception as exc:
                error_msg = str(exc)
                logger.error("[eval] Error for %s: %s", label, exc, exc_info=True)
                logger.error("[eval] Raw scoring: %s", raw_responses.get("scoring", "(none)"))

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
                        raw_llm_response=combined_raw, error_message=error_msg,
                    )
                    ev.criterion_scores = {}
                db.add(ev)
    finally:
        with get_db() as db:
            s = db.get(Session, session_id)
            if s:
                s.status = "complete"
        with _LOCK:
            _PROGRESS.pop(session_id, None)
        logger.info("[eval] Session %s complete.", session_id)


def _guarded(session_id: int) -> None:
    try:
        evaluate_session(session_id)
    except Exception:  # pragma: no cover - defensive: never let the thread die silently
        logger.exception("[eval] Unhandled error evaluating session %s", session_id)
    finally:
        with _LOCK:
            _RUNNING.pop(session_id, None)


def is_running(session_id: int) -> bool:
    with _LOCK:
        t = _RUNNING.get(session_id)
        return t is not None and t.is_alive()


def start_session_evaluation(session_id: int) -> bool:
    """Start a background evaluation thread. Returns False if one is already running."""
    with _LOCK:
        existing = _RUNNING.get(session_id)
        if existing is not None and existing.is_alive():
            return False
        thread = threading.Thread(
            target=_guarded, args=(session_id,),
            name=f"eval-session-{session_id}", daemon=True,
        )
        _RUNNING[session_id] = thread
        thread.start()
        return True


def evaluation_progress(session_id: int) -> tuple[int, int, str]:
    """Return (evaluated_count, total_candidates, session_status)."""
    with get_db() as db:
        total = db.query(Candidate).filter(Candidate.session_id == session_id).count()
        done = db.query(Evaluation).filter(Evaluation.session_id == session_id).count()
        s = db.get(Session, session_id)
        status = s.status if s else "unknown"
    return done, total, status
