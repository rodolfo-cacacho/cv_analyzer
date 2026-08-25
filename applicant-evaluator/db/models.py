import json
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Rubric(Base):
    __tablename__ = "rubrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)

    criteria: Mapped[list["RubricCriterion"]] = relationship(
        "RubricCriterion", back_populates="rubric", cascade="all, delete-orphan"
    )
    profiles: Mapped[list["Profile"]] = relationship("Profile", back_populates="rubric")

    def __repr__(self) -> str:
        return f"<Rubric id={self.id} name={self.name!r}>"


class RubricCriterion(Base):
    __tablename__ = "rubric_criteria"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rubric_id: Mapped[int] = mapped_column(ForeignKey("rubrics.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    weight: Mapped[float] = mapped_column(Float, nullable=False)  # 0–100
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    is_hard_disqualifier: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # Optional per-criterion score anchors — JSON {"0": str, "1": str, "2": str, "3": str}
    # or NULL to fall back to the global 0–3 scale. Grounds the LLM for consistency.
    score_anchors: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    rubric: Mapped["Rubric"] = relationship("Rubric", back_populates="criteria")

    @property
    def anchors(self) -> Optional[dict[str, str]]:
        if not self.score_anchors:
            return None
        try:
            data = json.loads(self.score_anchors)
            return data if isinstance(data, dict) and data else None
        except (ValueError, TypeError):
            return None

    @anchors.setter
    def anchors(self, value: Optional[dict[str, str]]) -> None:
        # Drop empty/blank entries; store NULL when nothing meaningful is provided.
        cleaned = {k: v.strip() for k, v in (value or {}).items() if v and v.strip()}
        self.score_anchors = json.dumps(cleaned) if cleaned else None

    def __repr__(self) -> str:
        return f"<RubricCriterion id={self.id} name={self.name!r} weight={self.weight}>"


class Profile(Base):
    __tablename__ = "profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    role_title: Mapped[str] = mapped_column(String(200), nullable=False)
    role_description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    subject_filter: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    # JSON list of ISO-639-1 codes, e.g. '["de", "en"]'
    accepted_languages_json: Mapped[str] = mapped_column(Text, nullable=False, default='["de","en"]')
    # Free-text description of the ideal candidate — grounds the scoring LLM.
    ideal_candidate_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rubric_id: Mapped[Optional[int]] = mapped_column(ForeignKey("rubrics.id"), nullable=True)

    rubric: Mapped[Optional["Rubric"]] = relationship("Rubric", back_populates="profiles")
    sessions: Mapped[list["Session"]] = relationship("Session", back_populates="profile")

    @property
    def accepted_languages(self) -> list[str]:
        return json.loads(self.accepted_languages_json)

    @accepted_languages.setter
    def accepted_languages(self, value: list[str]) -> None:
        self.accepted_languages_json = json.dumps(value)

    def __repr__(self) -> str:
        return f"<Profile id={self.id} name={self.name!r} role={self.role_title!r}>"


class Session(Base):
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    # Local filesystem path — stored for reference only, never tracked in git
    mbox_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ollama_model: Mapped[str] = mapped_column(String(200), nullable=False, default="qwen3.5:35b")
    profile_id: Mapped[Optional[int]] = mapped_column(ForeignKey("profiles.id"), nullable=True)
    # Owner of the hiring process (User.id). Nullable for pre-auth/legacy sessions.
    created_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)

    profile: Mapped[Optional["Profile"]] = relationship("Profile", back_populates="sessions")
    candidates: Mapped[list["Candidate"]] = relationship(
        "Candidate", back_populates="session", cascade="all, delete-orphan"
    )
    members: Mapped[list["SessionMember"]] = relationship(
        "SessionMember", back_populates="session", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Session id={self.id} name={self.name!r} status={self.status!r}>"


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    email: Mapped[str] = mapped_column(String(300), nullable=False)
    cv_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cv_language: Mapped[str] = mapped_column(String(10), nullable=False, default="unknown")
    cv_language_label: Mapped[str] = mapped_column(String(100), nullable=False, default="Unknown")
    attachment_found: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cv_truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    language_accepted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # User can override the auto-detected language acceptance
    language_override: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    # Original PDF bytes — stored for later download
    pdf_blob: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    # LLM-inferred gender ("male" | "female" | "unknown") — editable by the reviewer.
    gender: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    # True when the CV text was recovered via vision OCR (scanned PDF).
    ocr_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # True when no CV was attached (email/other docs only) — drives a scoring note.
    no_cv: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # Legacy single reviewer comment (pre multi-user). Kept for back-compat read.
    reviewer_comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # FINAL interview decision: "undecided" | "interview" | "rejected".
    interview_decision: Mapped[str] = mapped_column(String(20), nullable=False, default="undecided")
    # Who set the final decision (User.id) and when.
    decision_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    decision_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    # Final outcome status for the mail-merge export (independent of interview_decision):
    # "HIRED" | "INTERVIEW_REJECTED" | "NO_INTERVIEW_REJECTED" | None.
    export_status: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    # Mail-merge fields (recruiter-entered): PersonalisierterSatz / ZukunftsHinweis.
    personal_sentence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    future_hint: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    session: Mapped["Session"] = relationship("Session", back_populates="candidates")
    evaluation: Mapped[Optional["Evaluation"]] = relationship(
        "Evaluation", back_populates="candidate", cascade="all, delete-orphan", uselist=False
    )
    documents: Mapped[list["CandidateDocument"]] = relationship(
        "CandidateDocument", back_populates="candidate",
        cascade="all, delete-orphan", order_by="CandidateDocument.order_index",
    )
    reviews: Mapped[list["CandidateReview"]] = relationship(
        "CandidateReview", back_populates="candidate", cascade="all, delete-orphan",
    )

    @property
    def effective_language_accepted(self) -> bool:
        if self.language_override is not None:
            return self.language_override
        return self.language_accepted

    def __repr__(self) -> str:
        return f"<Candidate id={self.id} email={self.email!r}>"


class CandidateDocument(Base):
    """One attachment of an application — its classified kind + extracted content."""
    __tablename__ = "candidate_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id"), nullable=False)
    filename: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    # cv | cover_letter | certificate | reference | transcript | photo | text | email | other
    kind: Mapped[str] = mapped_column(String(40), nullable=False, default="other")
    content_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    pdf_blob: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    order_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    candidate: Mapped["Candidate"] = relationship("Candidate", back_populates="documents")

    def __repr__(self) -> str:
        return f"<CandidateDocument id={self.id} kind={self.kind!r} file={self.filename!r}>"


class Evaluation(Base):
    __tablename__ = "evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id"), nullable=False)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), nullable=False)
    overall_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    disqualified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    disqualify_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    fit_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    recommendation: Mapped[str] = mapped_column(String(20), nullable=False, default="")
    # JSON: {criterion_name: {"score": int, "justification": str}}
    criterion_scores_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    raw_llm_response: Mapped[str] = mapped_column(Text, nullable=False, default="")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    candidate: Mapped["Candidate"] = relationship("Candidate", back_populates="evaluation")

    @property
    def criterion_scores(self) -> dict:
        return json.loads(self.criterion_scores_json)

    @criterion_scores.setter
    def criterion_scores(self, value: dict) -> None:
        self.criterion_scores_json = json.dumps(value)

    def __repr__(self) -> str:
        return f"<Evaluation id={self.id} candidate_id={self.candidate_id} score={self.overall_score}>"


class AppSetting(Base):
    """Generic key/value application settings (shared defaults). Extensible."""
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False, default="")

    def __repr__(self) -> str:
        return f"<AppSetting {self.key!r}={self.value!r}>"


class User(Base):
    """A local account. Roles: admin | recruiter | viewer."""
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    email: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    password_hash: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="viewer")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} username={self.username!r} role={self.role!r}>"


class UserSetting(Base):
    """Per-user settings (override the shared AppSetting defaults)."""
    __tablename__ = "user_settings"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False, default="")


class SessionMember(Base):
    """Membership of a user in a hiring process (Session)."""
    __tablename__ = "session_members"
    __table_args__ = (UniqueConstraint("session_id", "user_id", name="uq_session_user"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), nullable=False)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    added_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    session: Mapped["Session"] = relationship("Session", back_populates="members")
    user: Mapped["User"] = relationship("User")


class CandidateReview(Base):
    """One reviewer's assessment of a candidate (recommendation + comment)."""
    __tablename__ = "candidate_reviews"
    __table_args__ = (UniqueConstraint("candidate_id", "user_id", name="uq_candidate_user"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id"), nullable=False)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    recommendation: Mapped[str] = mapped_column(String(20), nullable=False, default="")
    comment: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    candidate: Mapped["Candidate"] = relationship("Candidate", back_populates="reviews")
    user: Mapped["User"] = relationship("User")
