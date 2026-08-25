-- Round 4 additions (applied automatically by _run_migrations in db/database.py).
-- Reference DDL only — the app applies these idempotently at startup.

-- Per-criterion score anchors: JSON {"0":..,"1":..,"2":..,"3":..} or NULL.
ALTER TABLE rubric_criteria ADD COLUMN score_anchors TEXT DEFAULT NULL;

-- Free-text ideal-candidate description used to ground the scoring LLM.
ALTER TABLE profiles ADD COLUMN ideal_candidate_description TEXT DEFAULT NULL;

-- LLM-inferred gender for email salutation ("male" | "female" | "unknown").
ALTER TABLE candidates ADD COLUMN gender VARCHAR(20) DEFAULT NULL;

-- True when CV text was recovered via vision OCR (scanned PDF).
ALTER TABLE candidates ADD COLUMN ocr_used BOOLEAN DEFAULT 0;
