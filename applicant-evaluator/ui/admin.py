"""
Admin page: manage users and hiring-process membership. Admins only.
"""

from __future__ import annotations

import streamlit as st

from db.database import get_db
from db.models import Profile, Session
from utils.auth import (
    ROLES,
    create_user,
    list_users,
    reset_password,
    set_active,
    set_role,
)
from utils.membership import add_member, list_members, remove_member


def _load_sessions_with_owner() -> list[dict]:
    with get_db() as db:
        rows = (
            db.query(Session, Profile.role_title)
            .outerjoin(Profile, Session.profile_id == Profile.id)
            .order_by(Session.created_at.desc())
            .all()
        )
        return [{"id": s.id, "name": s.name, "role": rt or "—", "created_by": s.created_by}
                for s, rt in rows]


def render() -> None:
    st.title("🛠️ Admin")

    tab_users, tab_members = st.tabs(["👥 Users", "🧩 Hiring-process members"])

    # ── Users ────────────────────────────────────────────────────────────────
    with tab_users:
        st.subheader("Create user")
        with st.form("create_user_form"):
            c1, c2, c3 = st.columns(3)
            username = c1.text_input("Username")
            name = c2.text_input("Full name")
            email = c3.text_input("Email")
            c4, c5 = st.columns(2)
            password = c4.text_input("Temporary password", type="password")
            role = c5.selectbox("Role", ROLES, index=ROLES.index("viewer"))
            if st.form_submit_button("➕ Create user", type="primary"):
                ok, msg = create_user(username, name, password, role, email)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

        st.markdown("---")
        st.subheader("Existing users")
        for u in list_users():
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([2, 1.2, 1, 1])
                c1.markdown(f"**{u['name'] or u['username']}** &nbsp; `{u['username']}`"
                            f"{'' if u['is_active'] else ' · 🚫 inactive'}")
                new_role = c2.selectbox(
                    "Role", ROLES, index=ROLES.index(u["role"]) if u["role"] in ROLES else 2,
                    key=f"role_{u['id']}", label_visibility="collapsed",
                )
                if new_role != u["role"]:
                    set_role(u["id"], new_role)
                    st.rerun()
                if c3.button("Reset pw", key=f"rp_{u['id']}"):
                    st.session_state[f"_resetpw_{u['id']}"] = True
                if c4.button("Deactivate" if u["is_active"] else "Activate", key=f"act_{u['id']}"):
                    set_active(u["id"], not u["is_active"])
                    st.rerun()
                if st.session_state.get(f"_resetpw_{u['id']}"):
                    with st.form(f"resetpw_form_{u['id']}"):
                        np = st.text_input("New temporary password", type="password",
                                           key=f"np_{u['id']}")
                        if st.form_submit_button("Set password"):
                            if np and len(np) >= 6:
                                reset_password(u["id"], np)
                                st.session_state.pop(f"_resetpw_{u['id']}", None)
                                st.success("Password reset.")
                                st.rerun()
                            else:
                                st.error("Min 6 characters.")

    # ── Membership ───────────────────────────────────────────────────────────
    with tab_members:
        st.subheader("Add people to a hiring process")
        st.caption("Members can open the session and add their assessment. Recruiters/admins "
                   "can also decide and send emails.")
        sessions = _load_sessions_with_owner()
        if not sessions:
            st.info("No sessions yet.")
            return
        sess = st.selectbox(
            "Hiring process (session)", sessions,
            format_func=lambda s: f"#{s['id']} · {s['name']} ({s['role']})",
        )
        sid = sess["id"]

        members = list_members(sid)
        member_ids = {m["user_id"] for m in members}
        st.markdown("**Current members**")
        if members:
            for m in members:
                mc1, mc2 = st.columns([4, 1])
                mc1.markdown(f"- **{m['name'] or m['username']}** `{m['username']}` · _{m['role']}_")
                if mc2.button("Remove", key=f"rm_{sid}_{m['user_id']}"):
                    remove_member(sid, m["user_id"])
                    st.rerun()
        else:
            st.caption("No members yet.")

        addable = [u for u in list_users() if u["is_active"] and u["id"] not in member_ids]
        if addable:
            ac1, ac2 = st.columns([4, 1])
            pick = ac1.selectbox(
                "Add a user", addable,
                format_func=lambda u: f"{u['name'] or u['username']} ({u['role']})",
                key=f"addpick_{sid}",
            )
            if ac2.button("➕ Add", key=f"add_{sid}"):
                add_member(sid, pick["id"])
                st.rerun()
        else:
            st.caption("All active users are already members.")
