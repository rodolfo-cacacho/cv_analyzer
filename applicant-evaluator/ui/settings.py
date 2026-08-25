"""
Settings hub (extensible). Sections:
  • 👤 My settings — per-user email + interview booking link (everyone)
  • 🔐 Password — change your own password (everyone)
  • 🏢 Shared defaults — org fallback for email/booking (admins only)
"""

from __future__ import annotations

import streamlit as st

from utils.auth import change_own_password, current_user, is_admin
from utils.settings import (
    EMAIL_FROM,
    EMAIL_METHOD,
    INTERVIEW_BOOKING_LINK,
    get_email_settings,
    get_shared_email_settings,
    save_setting,
    save_user_setting,
)

_METHOD_LABELS = {
    "system": "Default mail app (mailto:)",
    "outlook_web": "Outlook on the web",
}


def _email_form(form_key: str, current: dict, save_fn, with_method: bool = True) -> None:
    methods = list(_METHOD_LABELS.keys())
    idx = methods.index(current["method"]) if current["method"] in methods else 0
    with st.form(form_key):
        method = st.radio(
            "How should email buttons open mail? (opens on your own device)",
            options=methods, index=idx, format_func=lambda m: _METHOD_LABELS[m],
        ) if with_method else current["method"]
        from_address = st.text_input(
            "From address (sender mailbox)", value=current["from"],
            placeholder="jobs@example.org",
        )
        booking_link = st.text_input(
            "Interview booking link", value=current["booking_link"],
            placeholder="https://cal.com/your-team/interview",
            help="Inserted into the interview-invitation email so candidates self-book.",
        )
        if st.form_submit_button("💾 Save", type="primary"):
            save_fn(EMAIL_METHOD, method)
            save_fn(EMAIL_FROM, from_address.strip())
            save_fn(INTERVIEW_BOOKING_LINK, booking_link.strip())
            st.success("Saved.")


def render() -> None:
    user = current_user()
    st.title("⚙️ Settings")
    st.caption("Configure how the app behaves. More settings sections will appear here "
               "as features are added.")

    # ── My settings (per-user) ───────────────────────────────────────────────
    with st.expander("👤 My settings (email & interviews)", expanded=True):
        st.caption("Your personal email sender and booking link. Empty fields fall back "
                   "to the shared defaults. Emails open on your own device.")
        mine = get_email_settings(user["id"])
        _email_form(
            "my_email_form", mine,
            save_fn=lambda k, v: save_user_setting(user["id"], k, v),
        )

    # ── Password ─────────────────────────────────────────────────────────────
    with st.expander("🔐 Change password", expanded=bool(user.get("must_change"))):
        if user.get("must_change"):
            st.warning("You're using a temporary password — please set a new one.")
        with st.form("change_pw_form"):
            p1 = st.text_input("New password", type="password")
            p2 = st.text_input("Confirm new password", type="password")
            if st.form_submit_button("Update password", type="primary"):
                if not p1 or len(p1) < 6:
                    st.error("Password must be at least 6 characters.")
                elif p1 != p2:
                    st.error("Passwords do not match.")
                else:
                    change_own_password(user["id"], p1)
                    st.success("Password updated.")
                    st.rerun()

    # ── Shared defaults (admins only) ────────────────────────────────────────
    if is_admin():
        with st.expander("🏢 Shared defaults (org-wide fallback)"):
            st.caption("Used when a user hasn't set their own value.")
            _email_form(
                "shared_email_form", get_shared_email_settings(),
                save_fn=save_setting,
            )
