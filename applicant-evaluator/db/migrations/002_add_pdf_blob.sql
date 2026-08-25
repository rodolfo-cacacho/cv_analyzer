-- Add original PDF bytes column to candidates table.
-- Applied automatically by db/database.py _run_migrations() on startup.
ALTER TABLE candidates ADD COLUMN pdf_blob BLOB;
