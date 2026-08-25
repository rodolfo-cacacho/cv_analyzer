# Restore & Migration Guide

**Written 2026-08-25, when the original host (Ubuntu 22.04, x86_64) was decommissioned.**
This file is intended to be followed by someone six months from now with no other context.

---

## 1. What is safe in git, and what is not

### Safe in git — verified

| Claim | Evidence (command + result) |
|---|---|
| 42 files tracked | `git ls-files \| wc -l` → **42** |
| No unpushed commits | `git log --all --not --remotes --oneline \| wc -l` → **0** |
| Two independent remotes hold the identical commit | `git ls-remote <remote> refs/heads/main` on both → identical to each other and to local `HEAD` |
| Server-independent copy exists | `git bundle create` → ~100 KB; cloned back, `HEAD` **and** the tree hash both matched, 42/42 files, all commits (exact expected values are in `START-HERE.md` in the backup directory) |
| No credential is in any commit | `git grep -F <API_LITELLM_KEY value> $(git rev-list --all)` → **0 commits** |
| No secret file was ever committed on any branch | Every path that ever existed in history is: `.env.example`, `.gitignore`, `.gitlab-ci.yml`, `README.md`, `requirements.txt` — enumerated exhaustively via `git rev-list --objects --all` |
| Largest blob ever committed | **49,650 bytes** (`ui/session_results.py`) — far below GitHub's 100 MB limit |
| The database schema is fully recoverable | `db/models.py` declares **12** tables; the live DB had **12**; set difference is **empty** |

Remotes:

- GitHub — `https://github.com/rodolfo-cacacho/cv_analyzer.git` (public)
- An internal institutional GitLab mirror. Its URL is intentionally not
  recorded in this public repository; it is in `START-HERE.md` in the private
  backup directory, and in `.git/config` of any existing clone (`git remote -v`).

> **A caveat that matters.** The internal GitLab mirror lived on the same institution's
> infrastructure as the decommissioned host. If it is ever retired too, the
> `.bundle` file in the backup directory is the only copy that depends on no
> server at all. Keep it.

### How this repository nearly lost everything

Until 2026-08-25 `applicant-evaluator/` was recorded as a **gitlink**
(mode `160000`, commit `60987f9e`) with no `.gitmodules` and no inner `.git`
directory — the inner repository had been removed with
`rm -rf applicant-evaluator/.git`.

The effect was that git reported a completely clean, fully-pushed tree
(`git status` → empty, `git log --all --not --remotes` → 0) while **37 source
files existed in no repository at all**, local or remote. `git status --ignored`
did not mention them either, because git does not look inside a submodule path.

If you ever see `160000` in `git ls-files -s` without a matching `.gitmodules`,
that is the same trap:

```bash
git ls-files -s | awk '$1=="160000"'   # any output here needs investigating
```

### NOT in git, by deliberate choice

Applicant data is personal data under GDPR and is excluded from both remotes.
It lives only in the backup archives.

| Item | Size | Contents |
|---|---|---|
| `applicant-evaluator/data/evaluator.db` | 170,721,280 B | 703 rows / 12 tables, incl. **220 real applicants** and 137.5 MB of CV PDFs |
| `applicant-evaluator/data_test/Bewerbungen.mbox` | 2,473,156 B | original email export |
| `test_files/Bewerbung.mbox` | 20,479,496 B | original email export |
| `applicant-evaluator/data/logs/` (39 files) | 980,751 B | run logs; contain applicant names and emails |
| `.env` | — | `API_LITELLM_KEY`, `LLM_BASE_URL` |

---

## 2. Restore procedure

### 2.1 Code only (enough to develop or open-source the tool)

```bash
git clone https://github.com/rodolfo-cacacho/cv_analyzer.git
cd cv_analyzer
```

Or, with no server involved at all, from the bundle in the backup directory:

```bash
git clone cv_analyzer-2026-08-25.bundle cv_analyzer
cd cv_analyzer
git remote set-url origin https://github.com/rodolfo-cacacho/cv_analyzer.git
```

The app creates `data/` and `data/logs/` itself on first run, so a fresh clone
starts with an empty database and works immediately. **No data restore is
required to run the tool** — that is the point of keeping them separate.

### 2.2 Data (only if you need the historical evaluations)

```bash
cd /path/to/cv_analyzer
tar -xzf /path/to/backup/archives/db.tar.gz        # -> applicant-evaluator/data/evaluator.db
tar -xzf /path/to/backup/archives/inputs.tar.gz    # -> the two .mbox files
tar -xzf /path/to/backup/archives/logs.tar.gz      # -> applicant-evaluator/data/logs/
```

Verify before trusting it (see `VERIFY-ON-MAC.md` in the backup directory for
the macOS command spellings):

```bash
sha256sum -c /path/to/backup/manifests/MANIFEST.sha256   # expect 42 OK, 0 failed
```

### 2.3 Secrets

Not in any archive by design. Restore them by hand into `.env` at the repo root:

```
API_LITELLM_KEY = <from your password manager>
LLM_BASE_URL    = <URL of your LiteLLM proxy, e.g. http://localhost:4000>
```

`.env.example` in the repo lists the required key names.

---

## 3. Completeness proof

Every file in the project directory falls into exactly one category. Method:
`find -print0 | sort -z` throughout — `xargs` without `-0` silently breaks on
paths containing spaces, which can make two empty file lists "verify" against
each other.

| Category | Count |
|---|---|
| Tracked in git | 42 |
| In `manifests/MANIFEST.sha256` (backed up + checksum-verified) | 42 |
| Named regenerable cache — `__pycache__/`, `*.pyc` | 28 |
| Transient / regenerated on next run — `evaluator.db-wal`, `evaluator.db-shm`, `data/.gitkeep` | 3 |
| Secret, deliberately excluded, restored by hand — `.env` | 1 |
| **Files in more than one category (overlap)** | **0** |
| **Files in none of the above** | **0** |
| **Total** | **116** |

Reproduce it with the script in the backup directory (`verify.sh`).

---

## 4. What was deliberately NOT backed up, and why that is safe

| Not backed up | Evidence it is safe to skip |
|---|---|
| `__pycache__/` (28 files) | Python bytecode, regenerated on import. |
| `evaluator.db-wal` (0 bytes), `evaluator.db-shm` (32 KB) | SQLite sidecars. The `-wal` was **0 bytes**, meaning the database was fully checkpointed and contained no uncommitted pages; `PRAGMA integrity_check` returned **ok**. The app re-creates both — it enables WAL explicitly in `db/database.py`. |
| `data/.gitkeep` (0 bytes) | `db/database.py:20` and `utils/log_setup.py:110` both call `mkdir(parents=True, exist_ok=True)`, so the directory is created on first run. |
| `~/workspace/envs/cv_analyzer_env` (632 MB venv) | Rebuildable. Because `requirements.txt` pins nothing (`>=` only), the exact resolved set was captured as `infra/pip-freeze.txt` (93 packages). |
| `.env` values | Deliberate. Credentials in an archive that gets copied around are a liability; they belong in a password manager. The **key names** are preserved in `infra/ENV-KEYS.txt` so the wiring is reconstructible. |
| Any deployment config | There is none. Verified, not assumed: 51 containers inspected — none referenced the project and **none mounted any path under `cv_evaluation`**; `systemctl list-units` (system and `--user`) had no matching unit; `crontab -l` → `no crontab for rodolfo`; nothing listened on ports 8501–8509. The app was started by hand with `streamlit run app.py`. |
| A second copy of the data elsewhere on the host | `find / -xdev -name 'evaluator*.db'` returned **exactly one** result, and no `.mbox` existed outside the project. There was no drifted deployed copy to reconcile. |

Also gone, and **not** recoverable — recorded here so nobody hunts for it later:

- The inner git history of `applicant-evaluator` (commit `60987f9e` and its
  ancestors). Deleted by `rm -rf`. Today's history starts at the import commit.
- The six original uploaded `.mbox` files for the completed sessions. All six
  `sessions.mbox_path` values point at Streamlit temp uploads under `/tmp/`;
  all six were confirmed **gone**. Their *results* survive in the database
  (including the CV PDFs as blobs), but the raw inputs do not. The two `.mbox`
  files that were backed up are separate test/sample exports.

---

## 5. Setup on macOS

```bash
git clone https://github.com/rodolfo-cacacho/cv_analyzer.git
cd cv_analyzer/applicant-evaluator

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cd .. && cp .env.example .env   # then fill in the two values
cd applicant-evaluator && streamlit run app.py
```

### Platform-pinned things to watch

- **Python.** The original ran **3.10.12**. `infra/pip-freeze.txt` was resolved
  against that version. On Apple Silicon some pinned wheels may not exist for
  3.10 — prefer `pip install -r requirements.txt` (unpinned) and keep
  `pip-freeze.txt` only as a reference for what the working set was.
- **PyMuPDF** ships as a compiled wheel; it needs the arm64 build. If it fails,
  upgrade pip first (`pip install -U pip`) rather than building from source.
- **The LLM backend is not local.** The inner `README.md` claims evaluation runs
  locally via Ollama, but `utils/llm_config.py` requires `LLM_BASE_URL` and
  `API_LITELLM_KEY` and calls a **LiteLLM proxy**. On the old host that proxy was
  a container on `localhost:4000` and it **does not exist on your Mac**. You must
  either run Ollama plus a LiteLLM proxy locally, or point `LLM_BASE_URL` at a
  reachable proxy. Nothing else in the app will work until this is set.
- **`sha256sum` does not exist on macOS.** Use `shasum -a 256`; to check a
  manifest, `shasum -a 256 -c MANIFEST.sha256`.
- **Do not use `--use-compress-program=zstd` on macOS** — it fails with
  `Broken pipe` / status 70. Every archive here is plain **gzip**, which
  macOS's bsdtar detects automatically with `tar -xf`.
- **Never put this working copy in iCloud** — not
  `~/Library/Mobile Documents/…`, and not `~/Documents` or `~/Desktop` if
  "Desktop & Documents" sync is enabled. iCloud syncs `.git` file-by-file and
  evicts local files, which corrupts repositories. Archives there are fine; a
  working copy is not. Use `~/Projects` or similar.

### Two things to fix before this is used with real applicants again

1. **`db/database.py:114-115` seeds the first admin as `admin` / `admin`** when
   `APP_ADMIN_USER` / `APP_ADMIN_PASSWORD` are unset, and the
   must-change-password state is only a warning, not a block. Set both env vars,
   or change the password immediately after first login.
2. **The run logs record applicant names and LLM response previews** — personal
   data at rest outside the database. `docs/ROADMAP.md` items 1 and 4 track both.
