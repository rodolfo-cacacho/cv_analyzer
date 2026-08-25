# Applicant Evaluator

A local, privacy-first CV screening tool. Screens job applicants from an Outlook `.mbox` email dump using a locally-running LLM via [Ollama](https://ollama.com). No applicant data leaves your machine.

## Features

- **Session-based**: every analysis run is a Session (mbox + Profile). All sessions are saved and reloadable.
- **Reusable Profiles**: define role title, rubric, accepted languages, and subject-line filter once — reuse across rounds.
- **Weighted rubric**: per-criterion scoring (0–3), hard disqualifiers, weights must sum to 100%.
- **Local LLM**: runs against any Ollama model (default: `qwen3.5:35b`).
- **Language filtering**: CVs in non-accepted languages are flagged and skipped before the LLM is called.
- **Persistent results**: SQLite storage — crash-safe (saved after each candidate), reloadable forever.

## Setup

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Start Ollama (in a separate terminal)
ollama serve
ollama pull qwen3.5:35b   # or any model you prefer

# 3. Run the app
streamlit run app.py
```

## Project Structure

```
applicant-evaluator/
├── app.py              # Streamlit entry + navigation
├── pages/              # One file per screen
├── pipeline/           # mbox parsing → PDF extraction → language detection → LLM eval
├── db/                 # SQLAlchemy ORM + database init
├── data/               # SQLite DB lives here (git-ignored)
└── requirements.txt
```

## Data Privacy

- `.mbox` files, raw CV text, and exported CSVs are **never committed** (see `.gitignore`).
- All evaluation happens locally via Ollama — no data is sent to any external API.

## Workflow

1. Create a **Profile** (role description + rubric + language filters)
2. Start a **Session** — upload your `.mbox`, review parsed candidates
3. Click **Run Evaluation** — results saved incrementally to SQLite
4. Review **Results** — sort, filter, export CSV, drill into each candidate
