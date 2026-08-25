"""
Hiring-process (Session) membership & access helpers.

Access rule: admins see/act on everything; other users only on sessions they own
(created_by) or are a member of (SessionMember).
"""

from __future__ import annotations

from db.database import get_db
from db.models import Session, SessionMember, User


def can_access_session(user: dict, session_id: int) -> bool:
    if user["role"] == "admin":
        return True
    with get_db() as db:
        s = db.get(Session, session_id)
        if s is None:
            return False
        if s.created_by == user["id"]:
            return True
        return (
            db.query(SessionMember)
            .filter(SessionMember.session_id == session_id, SessionMember.user_id == user["id"])
            .first()
            is not None
        )


def accessible_session_ids(user: dict) -> set[int] | None:
    """Return the set of session ids the user may see, or None for 'all' (admin)."""
    if user["role"] == "admin":
        return None
    with get_db() as db:
        owned = {s.id for s in db.query(Session).filter(Session.created_by == user["id"]).all()}
        member = {
            m.session_id
            for m in db.query(SessionMember).filter(SessionMember.user_id == user["id"]).all()
        }
        return owned | member


def can_manage_members(user: dict, session_id: int) -> bool:
    """Admins manage any process; recruiters manage the ones they own."""
    if user["role"] == "admin":
        return True
    if user["role"] != "recruiter":
        return False
    with get_db() as db:
        s = db.get(Session, session_id)
        return s is not None and s.created_by == user["id"]


def list_members(session_id: int) -> list[dict]:
    with get_db() as db:
        rows = (
            db.query(SessionMember, User)
            .join(User, SessionMember.user_id == User.id)
            .filter(SessionMember.session_id == session_id)
            .all()
        )
        return [
            {"user_id": u.id, "username": u.username, "name": u.name, "role": u.role}
            for _m, u in rows
        ]


def add_member(session_id: int, user_id: int) -> None:
    with get_db() as db:
        exists = (
            db.query(SessionMember)
            .filter(SessionMember.session_id == session_id, SessionMember.user_id == user_id)
            .first()
        )
        if not exists:
            db.add(SessionMember(session_id=session_id, user_id=user_id))


def remove_member(session_id: int, user_id: int) -> None:
    with get_db() as db:
        m = (
            db.query(SessionMember)
            .filter(SessionMember.session_id == session_id, SessionMember.user_id == user_id)
            .first()
        )
        if m:
            db.delete(m)
