# cv_analyzer

A local-first CV screening tool. It reads job applications from an Outlook
`.mbox` export, extracts and classifies the attached documents, redacts
identifying details so scoring is name-blind, and scores each candidate against
a weighted rubric using an LLM.

The application lives in [`applicant-evaluator/`](applicant-evaluator/) — see
its [README](applicant-evaluator/README.md) for features and usage, and
[`applicant-evaluator/docs/ROADMAP.md`](applicant-evaluator/docs/ROADMAP.md)
for the state of the project and what is still missing.

## Quick start

```bash
cd applicant-evaluator
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp ../.env.example ../.env    # fill in LLM_BASE_URL and API_LITELLM_KEY
streamlit run app.py
```

You also need an LLM endpoint. The app talks to a **LiteLLM proxy**
(`LLM_BASE_URL`, e.g. `http://localhost:4000`), which in turn fronts an Ollama
model. Set both keys in `.env` or the app will not start an evaluation.

## Before using this with real applicants

- **Change the default admin credentials.** With `APP_ADMIN_USER` /
  `APP_ADMIN_PASSWORD` unset, the first admin is seeded as `admin` / `admin`
  (`db/database.py`), and the must-change-password state is only a warning.
- **CV data is personal data.** The SQLite database stores names, email
  addresses, and the original CV PDFs; the run logs currently record applicant
  names too. Retention, purge, and audit logging are not implemented — see
  Tier 1 of the roadmap.

## What is not in this repository

No applicant data and no credentials, by design: `data/`, `data_test/`,
`test_files/`, `*.mbox`, `*.csv`, `*.db`, and `.env` are all git-ignored.
A clone starts with an empty database and creates `data/` on first run.

Migration notes, the restore procedure, and macOS setup caveats are in
[RESTORE.md](RESTORE.md).
