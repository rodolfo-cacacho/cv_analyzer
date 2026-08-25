"""
Generic application settings stored as key/value rows in the app_settings table.

Designed to be extensible: new settings sections just add new keys. Round 6
ships the email-sending configuration; future features add their own keys.
"""

from __future__ import annotations

from typing import Optional

from db.database import get_db
from db.models import AppSetting, UserSetting

# ── Email settings keys + defaults ───────────────────────────────────────────
# Email is opened CLIENT-SIDE (the app may run on a server), so methods are
# browser-openable links only:
#   "system"      → mailto: link → the client's default mail app (Outlook if set as default)
#   "outlook_web" → outlook.office.com compose tab in the client's browser
EMAIL_METHOD = "email_method"            # "system" | "outlook_web"
EMAIL_FROM = "email_from"                # sender address, e.g. jobs@example.org
INTERVIEW_BOOKING_LINK = "interview_booking_link"  # calendar self-booking URL

# These keys resolve per-user (with a shared/org default fallback).
PER_USER_KEYS = {EMAIL_METHOD, EMAIL_FROM, INTERVIEW_BOOKING_LINK}

_DEFAULTS = {
    EMAIL_METHOD: "system",
    EMAIL_FROM: "",
    INTERVIEW_BOOKING_LINK: "",
}


def get_setting(key: str, user_id: Optional[int] = None, default: str | None = None) -> str:
    """
    Resolve a setting: per-user override → shared default (app_settings) → built-in.

    Pass user_id for per-user keys (email/booking). Without user_id only the
    shared default is consulted.
    """
    with get_db() as db:
        if user_id is not None:
            us = db.get(UserSetting, (user_id, key))
            if us is not None and us.value != "":
                return us.value
        row = db.get(AppSetting, key)
        if row is not None and row.value != "":
            return row.value
    if default is not None:
        return default
    return _DEFAULTS.get(key, "")


def save_setting(key: str, value: str) -> None:
    """Save a SHARED (org default) setting."""
    with get_db() as db:
        row = db.get(AppSetting, key)
        if row is None:
            db.add(AppSetting(key=key, value=value))
        else:
            row.value = value


def save_user_setting(user_id: int, key: str, value: str) -> None:
    """Save a PER-USER setting override."""
    with get_db() as db:
        us = db.get(UserSetting, (user_id, key))
        if us is None:
            db.add(UserSetting(user_id=user_id, key=key, value=value))
        else:
            us.value = value


def get_email_settings(user_id: Optional[int] = None) -> dict:
    """Email/interview config resolved for the given user (per-user → shared → default)."""
    return {
        "method": get_setting(EMAIL_METHOD, user_id),
        "from": get_setting(EMAIL_FROM, user_id),
        "booking_link": get_setting(INTERVIEW_BOOKING_LINK, user_id),
    }


def get_shared_email_settings() -> dict:
    """The shared/org defaults only (for the admin settings panel)."""
    with get_db() as db:
        def _v(k):
            r = db.get(AppSetting, k)
            return r.value if r else ""
        return {"method": _v(EMAIL_METHOD) or _DEFAULTS[EMAIL_METHOD],
                "from": _v(EMAIL_FROM), "booking_link": _v(INTERVIEW_BOOKING_LINK)}
