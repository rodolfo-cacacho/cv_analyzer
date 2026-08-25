-- Reference DDL — SQLAlchemy handles actual table creation via create_all().
-- This file is for documentation and manual inspection only.

CREATE TABLE IF NOT EXISTS rubrics (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rubric_criteria (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    rubric_id            INTEGER NOT NULL REFERENCES rubrics(id) ON DELETE CASCADE,
    name                 TEXT    NOT NULL,
    weight               REAL    NOT NULL,
    description          TEXT    NOT NULL DEFAULT '',
    is_hard_disqualifier INTEGER NOT NULL DEFAULT 0  -- boolean: 0/1
);

CREATE TABLE IF NOT EXISTS profiles (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    name                    TEXT NOT NULL,
    role_title              TEXT NOT NULL,
    role_description        TEXT NOT NULL DEFAULT '',
    subject_filter          TEXT NOT NULL DEFAULT '',
    accepted_languages_json TEXT NOT NULL DEFAULT '["de","en"]',
    rubric_id               INTEGER REFERENCES rubrics(id)
);

CREATE TABLE IF NOT EXISTS sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,  -- ISO-8601 UTC
    status       TEXT    NOT NULL DEFAULT 'pending',  -- pending/running/complete
    mbox_path    TEXT,
    ollama_model TEXT    NOT NULL DEFAULT 'qwen3.5:35b',
    profile_id   INTEGER REFERENCES profiles(id)
);

CREATE TABLE IF NOT EXISTS candidates (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    name              TEXT    NOT NULL DEFAULT '',
    email             TEXT    NOT NULL,
    cv_text           TEXT    NOT NULL DEFAULT '',
    cv_language       TEXT    NOT NULL DEFAULT 'unknown',
    cv_language_label TEXT    NOT NULL DEFAULT 'Unknown',
    attachment_found  INTEGER NOT NULL DEFAULT 0,  -- boolean
    cv_truncated      INTEGER NOT NULL DEFAULT 0,
    language_accepted INTEGER NOT NULL DEFAULT 1,
    language_override INTEGER             -- NULL = no override
);

CREATE TABLE IF NOT EXISTS evaluations (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id         INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    session_id           INTEGER NOT NULL REFERENCES sessions(id),
    overall_score        REAL    NOT NULL DEFAULT 0.0,
    disqualified         INTEGER NOT NULL DEFAULT 0,
    disqualify_reason    TEXT,
    fit_summary          TEXT    NOT NULL DEFAULT '',
    criterion_scores_json TEXT   NOT NULL DEFAULT '{}',
    raw_llm_response     TEXT    NOT NULL DEFAULT '',
    error_message        TEXT
);
