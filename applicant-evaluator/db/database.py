import os
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from db.models import Base

_DB_DIR = Path(__file__).parent.parent / "data"
_DB_PATH = _DB_DIR / "evaluator.db"

_engine = None
_SessionLocal = None


def _get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        _DB_DIR.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(
            f"sqlite:///{_DB_PATH}",
            # check_same_thread=False: the background evaluation thread shares the engine.
            # timeout: wait (don't immediately raise) when the DB is briefly write-locked.
            connect_args={"check_same_thread": False, "timeout": 30},
            echo=False,
        )
        _enable_sqlite_concurrency(_engine)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def _enable_sqlite_concurrency(engine) -> None:
    """
    WAL journaling + a busy timeout so the polling reads on the main thread and
    the writes from the background evaluation thread don't collide with
    'database is locked' errors.
    """
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_conn, _record):  # noqa: ANN001
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=30000")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.close()


def init_db() -> None:
    engine = _get_engine()
    Base.metadata.create_all(engine)
    _run_migrations(engine)
    _seed_admin_and_backfill()


def _run_migrations(engine) -> None:
    """Apply additive schema changes that create_all() won't handle on existing DBs."""
    from sqlalchemy import text

    migrations = [
        "ALTER TABLE candidates ADD COLUMN pdf_blob BLOB",
        "ALTER TABLE evaluations ADD COLUMN recommendation VARCHAR(20) DEFAULT ''",
        # Round 4 additions
        "ALTER TABLE rubric_criteria ADD COLUMN score_anchors TEXT DEFAULT NULL",
        "ALTER TABLE profiles ADD COLUMN ideal_candidate_description TEXT DEFAULT NULL",
        "ALTER TABLE candidates ADD COLUMN gender VARCHAR(20) DEFAULT NULL",
        "ALTER TABLE candidates ADD COLUMN ocr_used BOOLEAN DEFAULT 0",
        # Round 6 additions (new tables are created by create_all)
        "ALTER TABLE candidates ADD COLUMN no_cv BOOLEAN DEFAULT 0",
        "ALTER TABLE candidates ADD COLUMN reviewer_comment TEXT DEFAULT NULL",
        "ALTER TABLE candidates ADD COLUMN interview_decision VARCHAR(20) DEFAULT 'undecided'",
        # Round 7 additions (users/roles; new tables via create_all)
        "ALTER TABLE sessions ADD COLUMN created_by INTEGER",
        "ALTER TABLE candidates ADD COLUMN decision_by INTEGER",
        "ALTER TABLE candidates ADD COLUMN decision_at TIMESTAMP",
        # Round 10 additions (mail-merge export)
        "ALTER TABLE candidates ADD COLUMN export_status VARCHAR(30) DEFAULT NULL",
        "ALTER TABLE candidates ADD COLUMN personal_sentence TEXT DEFAULT NULL",
        "ALTER TABLE candidates ADD COLUMN future_hint TEXT DEFAULT NULL",
    ]
    with engine.connect() as conn:
        for stmt in migrations:
            try:
                conn.execute(text(stmt))
                conn.commit()
            except Exception:
                pass  # column already exists — safe to ignore


def _seed_admin_and_backfill() -> None:
    """
    Seed an initial admin account on first run and backfill legacy data.

    Admin credentials come from APP_ADMIN_USER / APP_ADMIN_PASSWORD (default
    admin/admin, flagged must_change_password). Existing sessions are assigned to
    the admin as owner+member, and any legacy Candidate.reviewer_comment becomes
    an admin-authored CandidateReview so multi-user review history is consistent.
    """
    import os

    from db.models import (
        Candidate,
        CandidateReview,
        Session as SessionModel,
        SessionMember,
        User,
    )

    with get_db() as db:
        if db.query(User).count() == 0:
            from utils.auth import hash_password

            username = os.getenv("APP_ADMIN_USER", "admin")
            password = os.getenv("APP_ADMIN_PASSWORD", "admin")
            admin = User(
                username=username, name="Administrator", email="",
                password_hash=hash_password(password), role="admin",
                is_active=True, must_change_password=True,
            )
            db.add(admin)
            db.flush()

            # Adopt any pre-auth sessions: owner=admin + admin as member.
            for s in db.query(SessionModel).all():
                if s.created_by is None:
                    s.created_by = admin.id
                    db.add(SessionMember(session_id=s.id, user_id=admin.id))

            # Backfill legacy single comments into admin-authored reviews.
            for c in db.query(Candidate).filter(Candidate.reviewer_comment.isnot(None)).all():
                if (c.reviewer_comment or "").strip():
                    db.add(CandidateReview(
                        candidate_id=c.id, user_id=admin.id,
                        recommendation="", comment=c.reviewer_comment,
                    ))


@contextmanager
def get_db():
    if _SessionLocal is None:
        _get_engine()
    db: Session = _SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
