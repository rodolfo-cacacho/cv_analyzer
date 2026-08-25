"""Home screen — lists all past sessions with Open / Re-run / Delete actions."""

from __future__ import annotations

import streamlit as st
from sqlalchemy import func

from db.database import get_db
from db.models import Candidate, Profile, Session, User
from utils.auth import can_run_sessions, current_user
from utils.membership import accessible_session_ids


def _delete_session(session_id: int) -> None:
    with get_db() as db:
        session = db.get(Session, session_id)
        if session:
            db.delete(session)


def _load_sessions(user: dict) -> list[dict]:
    allowed = accessible_session_ids(user)  # None = admin (all)
    with get_db() as db:
        q = (
            db.query(
                Session,
                Profile.role_title,
                func.count(Candidate.id).label("candidate_count"),
                User.name,
            )
            .outerjoin(Profile, Session.profile_id == Profile.id)
            .outerjoin(Candidate, Candidate.session_id == Session.id)
            .outerjoin(User, Session.created_by == User.id)
            .group_by(Session.id)
            .order_by(Session.created_at.desc())
        )
        if allowed is not None:
            if not allowed:
                return []
            q = q.filter(Session.id.in_(allowed))
        return [
            {
                "id": s.id,
                "name": s.name,
                "role": role_title or "—",
                "created_at": s.created_at,
                "status": s.status,
                "candidate_count": count,
                "mbox_path": s.mbox_path,
                "owner": owner_name or "—",
                "created_by": s.created_by,
            }
            for s, role_title, count, owner_name in q.all()
        ]


def render() -> None:
    user = current_user()
    may_run = can_run_sessions()

    st.title("📋 Applicant Evaluator")
    st.markdown("Select a hiring process to review, or start a new one.")

    col_new, col_profile = st.columns([1, 1])
    with col_new:
        if may_run and st.button("➕ New Session", width="stretch", type="primary"):
            st.session_state.page = "session_setup"
            st.session_state.active_session_id = None
            st.session_state.rerun_mbox_path = None
            st.session_state.pop("setup_stage", None)
            st.rerun()
    with col_profile:
        if st.button("👤 Manage Profiles", width="stretch"):
            st.session_state.page = "profiles"
            st.rerun()

    st.markdown("---")

    sessions = _load_sessions(user)

    if not sessions:
        msg = ("No sessions yet. Click **New Session** to get started."
               if may_run else
               "No hiring processes shared with you yet. Ask an admin to add you to one.")
        st.info(msg)
        return

    st.subheader(f"Past Sessions ({len(sessions)})")

    status_badge = {
        "pending": "⏳ Pending",
        "running": "⚙️ Running",
        "complete": "✅ Complete",
    }

    for s in sessions:
        with st.container(border=True):
            col_info, col_actions = st.columns([3, 1])

            with col_info:
                badge = status_badge.get(s["status"], s["status"])
                date_str = (
                    s["created_at"].strftime("%Y-%m-%d %H:%M")
                    if s["created_at"]
                    else "—"
                )
                st.markdown(f"**{s['name']}** &nbsp;&nbsp; {badge}")
                st.caption(
                    f"Role: {s['role']} &nbsp;·&nbsp; "
                    f"Candidates: {s['candidate_count']} &nbsp;·&nbsp; "
                    f"Owner: {s['owner']} &nbsp;·&nbsp; "
                    f"Created: {date_str}"
                )

            # Delete allowed for admins or the session owner.
            may_delete = user["role"] == "admin" or s["created_by"] == user["id"]
            with col_actions:
                btn_col1, btn_col2, btn_col3 = st.columns(3)
                with btn_col1:
                    if st.button("Open", key=f"open_{s['id']}", width="stretch"):
                        st.session_state.active_session_id = s["id"]
                        st.session_state.page = "session_results"
                        st.rerun()
                with btn_col2:
                    if may_run and st.button("Re-run", key=f"rerun_{s['id']}", width="stretch"):
                        st.session_state.page = "session_setup"
                        st.session_state.active_session_id = None
                        st.session_state.rerun_mbox_path = s["mbox_path"]
                        st.session_state.pop("setup_stage", None)
                        st.rerun()
                with btn_col3:
                    if may_delete and st.button("🗑", key=f"del_{s['id']}", width="stretch"):
                        st.session_state[f"confirm_delete_{s['id']}"] = True

            # Confirm delete
            if st.session_state.get(f"confirm_delete_{s['id']}"):
                st.warning(
                    f"Delete **{s['name']}** and all its results? This cannot be undone."
                )
                yes_col, no_col = st.columns(2)
                with yes_col:
                    if st.button("Yes, delete", key=f"yes_del_{s['id']}", type="primary"):
                        _delete_session(s["id"])
                        st.session_state.pop(f"confirm_delete_{s['id']}", None)
                        st.rerun()
                with no_col:
                    if st.button("Cancel", key=f"no_del_{s['id']}"):
                        st.session_state.pop(f"confirm_delete_{s['id']}", None)
                        st.rerun()
