"""
Local-account authentication, roles, and user management.

Uses streamlit-authenticator for the login widget + persistent cookie, but the
credentials come from the local `users` table (bcrypt hashes), so everything
stays offline. Roles: admin | recruiter | viewer.
"""

from __future__ import annotations

import secrets
from typing import Optional

import bcrypt
import streamlit as st

from db.database import get_db
from db.models import AppSetting, User

ROLES = ("admin", "recruiter", "viewer")
_COOKIE_KEY_SETTING = "auth_cookie_key"


# ── Password hashing ─────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


# ── Cookie key (stable secret persisted in app_settings) ─────────────────────

def _get_cookie_key() -> str:
    with get_db() as db:
        row = db.get(AppSetting, _COOKIE_KEY_SETTING)
        if row and row.value:
            return row.value
        key = secrets.token_hex(16)
        if row is None:
            db.add(AppSetting(key=_COOKIE_KEY_SETTING, value=key))
        else:
            row.value = key
        return key


# ── Credentials + authenticator ──────────────────────────────────────────────

def _build_credentials() -> dict:
    with get_db() as db:
        users = db.query(User).filter(User.is_active == True).all()  # noqa: E712
        return {
            "usernames": {
                u.username: {
                    "name": u.name or u.username,
                    "email": u.email or "",
                    "password": u.password_hash,
                    "failed_login_attempts": 0,
                    "logged_in": False,
                }
                for u in users
            }
        }


def _get_authenticator():
    import streamlit_authenticator as stauth

    auth = stauth.Authenticate(
        _build_credentials(),
        cookie_name="cv_eval_auth",
        cookie_key=_get_cookie_key(),
        cookie_expiry_days=7,
        auto_hash=False,  # passwords are already bcrypt hashes from the DB
    )
    st.session_state["_authenticator"] = auth
    return auth


def login_gate() -> Optional[dict]:
    """
    Render the login widget and return the logged-in user dict, or None.

    On success, stores the user (id, username, name, role, must_change) in
    st.session_state["user"].
    """
    auth = _get_authenticator()
    auth.login(location="main")
    status = st.session_state.get("authentication_status")

    if status is False:
        st.error("Username or password is incorrect.")
        return None
    if status is None:
        st.info("Please log in to continue.")
        return None

    username = st.session_state.get("username")
    with get_db() as db:
        u = db.query(User).filter(
            User.username == username, User.is_active == True  # noqa: E712
        ).first()
        if not u:
            st.error("Your account was not found or is inactive. Contact an admin.")
            return None
        user = {
            "id": u.id, "username": u.username, "name": u.name or u.username,
            "role": u.role, "must_change": u.must_change_password,
        }
    st.session_state["user"] = user
    return user


def render_logout(location: str = "sidebar") -> None:
    auth = st.session_state.get("_authenticator") or _get_authenticator()
    auth.logout(location=location, key="logout_btn")


# ── Current user + role checks ───────────────────────────────────────────────

def current_user() -> Optional[dict]:
    return st.session_state.get("user")


def _role() -> str:
    u = current_user()
    return u["role"] if u else ""


def can_manage_users() -> bool:
    return _role() == "admin"


def can_run_sessions() -> bool:
    return _role() in ("admin", "recruiter")


def can_send_email() -> bool:
    return _role() in ("admin", "recruiter")


def can_set_final_decision() -> bool:
    return _role() in ("admin", "recruiter")


def is_admin() -> bool:
    return _role() == "admin"


# ── User CRUD (admin-facing) ─────────────────────────────────────────────────

def list_users() -> list[dict]:
    with get_db() as db:
        return [
            {"id": u.id, "username": u.username, "name": u.name, "email": u.email,
             "role": u.role, "is_active": u.is_active}
            for u in db.query(User).order_by(User.username).all()
        ]


def create_user(username: str, name: str, password: str, role: str, email: str = "") -> tuple[bool, str]:
    username = username.strip().lower()
    if not username or not password:
        return False, "Username and password are required."
    if role not in ROLES:
        return False, f"Role must be one of {ROLES}."
    with get_db() as db:
        if db.query(User).filter(User.username == username).first():
            return False, "Username already exists."
        db.add(User(
            username=username, name=name.strip() or username, email=email.strip(),
            password_hash=hash_password(password), role=role,
            is_active=True, must_change_password=True,
        ))
    return True, "User created."


def set_role(user_id: int, role: str) -> None:
    if role not in ROLES:
        return
    with get_db() as db:
        u = db.get(User, user_id)
        if u:
            u.role = role


def set_active(user_id: int, active: bool) -> None:
    with get_db() as db:
        u = db.get(User, user_id)
        if u:
            u.is_active = active


def reset_password(user_id: int, new_password: str) -> None:
    with get_db() as db:
        u = db.get(User, user_id)
        if u:
            u.password_hash = hash_password(new_password)
            u.must_change_password = True


def change_own_password(user_id: int, new_password: str) -> None:
    with get_db() as db:
        u = db.get(User, user_id)
        if u:
            u.password_hash = hash_password(new_password)
            u.must_change_password = False
    if st.session_state.get("user", {}).get("id") == user_id:
        st.session_state["user"]["must_change"] = False
