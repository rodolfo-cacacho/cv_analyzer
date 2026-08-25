import streamlit as st
from db.database import init_db
from utils.auth import (
    can_manage_users,
    can_run_sessions,
    current_user,
    login_gate,
    render_logout,
)
from utils.log_setup import get_run_log_path, setup_logging

st.set_page_config(
    page_title="Applicant Evaluator",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialise once per process (Streamlit re-runs the script on every interaction,
# but setup_logging() is idempotent after the first call).
setup_logging()
init_db()

# ── Authentication gate ──────────────────────────────────────────────────────
if current_user() is None:
    st.title("📋 Applicant Evaluator")
    if login_gate() is None:
        st.stop()

user = current_user()

# Navigation state
if "page" not in st.session_state:
    st.session_state.page = "home"
if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None
if "rerun_mbox_path" not in st.session_state:
    st.session_state.rerun_mbox_path = None

with st.sidebar:
    st.title("Applicant Evaluator")
    st.caption(f"👤 **{user['name']}** · _{user['role']}_")
    render_logout(location="sidebar")
    st.markdown("---")
    if st.button("🏠 Home", width="stretch"):
        st.session_state.page = "home"
        st.rerun()
    if st.button("👤 Profiles", width="stretch"):
        st.session_state.page = "profiles"
        st.rerun()
    if can_run_sessions() and st.button("🚀 New Session", width="stretch"):
        st.session_state.page = "session_setup"
        st.session_state.active_session_id = None
        st.session_state.pop("setup_stage", None)
        st.rerun()
    if st.button("📊 Results", width="stretch"):
        st.session_state.page = "session_results"
        st.rerun()
    if st.button("⚙️ Settings", width="stretch"):
        st.session_state.page = "settings"
        st.rerun()
    if can_manage_users() and st.button("🛠️ Admin", width="stretch"):
        st.session_state.page = "admin"
        st.rerun()
    st.markdown("---")
    log_path = get_run_log_path()
    if log_path:
        st.caption(f"📝 Log: `{log_path.name}`")
    st.caption("All evaluation runs locally via Ollama. No data leaves your machine.")

# Must-change-password nudge (handled on the Settings page).
if user.get("must_change"):
    st.warning("🔐 You are using a temporary password. Please change it in ⚙️ Settings.")

page = st.session_state.page

if page == "home":
    from ui.home import render
    render()
elif page == "profiles":
    from ui.profiles import render
    render()
elif page == "session_setup":
    if not can_run_sessions():
        st.error("You don't have permission to create sessions.")
    else:
        from ui.session_setup import render
        render()
elif page == "session_results":
    from ui.session_results import render
    render()
elif page == "settings":
    from ui.settings import render
    render()
elif page == "admin":
    if not can_manage_users():
        st.error("Admins only.")
    else:
        from ui.admin import render
        render()
