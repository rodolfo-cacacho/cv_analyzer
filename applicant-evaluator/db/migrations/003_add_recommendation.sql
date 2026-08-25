-- Add hiring recommendation column to evaluations.
-- Applied automatically by db/database.py _run_migrations() on startup.
ALTER TABLE evaluations ADD COLUMN recommendation VARCHAR(20) DEFAULT '';
