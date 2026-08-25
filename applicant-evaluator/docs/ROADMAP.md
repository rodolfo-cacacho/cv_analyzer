# Applicant Evaluator — Improvement Roadmap

_A prioritized plan to make the app more **secure**, **intuitive**, and **easy to use**._
Grounded in a review of the current codebase (27 modules, ~6.3k LOC).

---

## Where the app stands today

**Strong foundation already built:**
- Local-only AI screening via a LiteLLM proxy → local Ollama models (no applicant data leaves the machine).
- Auth with local accounts (bcrypt), roles **admin / recruiter / viewer**, per-hiring-process membership, per-user settings.
- Profiles & rubrics with weights, 0–3 score anchors, hard disqualifiers, AI-suggested criteria + ideal-candidate, weight normalize.
- Robust intake: lazy mbox parsing, multi-PDF, document classification, vision OCR for scans, email-body fallback.
- **Fairness:** reliable LLM name + gender extraction, then identity redaction (name/nationality/age/gender) so scoring is bias-blind.
- Evaluation: background thread, reproducible (seed + temp 0), two-call scoring + Python-weighted score, resumable, live per-candidate progress.
- Results workspace: filters, per-criterion columns, multi-user reviews, final decision, configurable rejection/interview emails, incremental re-upload, rich export (per-candidate `report.html` + `profile.html` + CV zip + CSV).

**The biggest gaps are not features — they are trust (security/compliance), first-run clarity, and bulk workflows.**

---

## Guiding principles

1. **This is sensitive personal data (GDPR).** Security/retention is the #1 lever for a real hiring tool — prioritize it.
2. **Optimize the 80% path:** create profile → run → review → decide → contact → export. Remove friction there before adding breadth.
3. **Make state obvious:** what's running, what's done, what I've already acted on.
4. **Keep it local & simple** — no new heavy infra unless it clearly pays off.

---

## Tier 1 — Security & trust (do first; mostly small, high impact)

| # | Feature | Why it matters | Effort |
|---|---------|----------------|--------|
| 1 | **Enforce first-login password change** — block the app (not just warn) until a temp password is changed; seed admin with a random temp password written once to the log instead of `admin/admin`. | Today `must_change` only shows a warning ([app.py:72](../app.py)); the default `admin/admin` is a real risk. | S |
| 2 | **Audit log** — record logins, exports, decision changes, deletions, member changes (who/when/what) + an admin "Activity" view. | No audit trail exists; hiring decisions need accountability. | M |
| 3 | **Data retention & purge** — per-session "delete all applicant data", configurable auto-purge after N days, and "anonymize/forget candidate" (drop PDFs + PII, keep aggregate scores). | GDPR storage-limitation + right-to-erasure; currently only whole-session delete. | M |
| 4 | **Log hygiene** — stop writing candidate **names** and raw LLM/CV previews to the persistent file log (redact to ids, or gate verbose logging behind a debug flag). | The log file currently contains applicant names ([eval_runner.py:141](../pipeline/eval_runner.py)) and response previews — PII at rest outside the DB. | S |
| 5 | **Authorization audit** — confirm every mutating/exporting action re-checks role + session membership server-side (not just hidden UI). Add a tiny `@require_member` guard used everywhere. | Defense in depth; some checks are UI-gating. | S |
| 6 | **Login hardening** — enable streamlit-authenticator's `max_login_attempts`, sensible cookie expiry, and a real logout-everywhere. | Brute-force resistance. | S |
| 7 | **DB backup/restore** — one-click encrypted export/import of the SQLite DB (admin). | Disaster recovery; no backup path today. | M |

## Tier 2 — Intuitive & easy to use (high day-to-day value)

| # | Feature | Why it matters | Effort |
|---|---------|----------------|--------|
| 8 | **First-run onboarding + Home dashboard** — guided "set password → create first profile → start a session", and a Home overview (counts, running-eval banner, **"evaluation finished" notification**, recent activity, quick actions). | Background eval means you leave the page — you need to know when it's done and where to go next. | M |
| 9 | **Bulk actions in results** — select rows → bulk set decision (Interview/Reject), bulk "mark contacted", bulk re-run failed. | Today decisions/emails are one-by-one; reviewing 36+ candidates is slow. | M |
| 10 | **Contact tracking** — record that a rejection/interview email was sent (status + timestamp) and show it in the table; filter "not yet contacted". | The email buttons open a draft but nothing tracks who you've actually contacted. | S |
| 11 | **Search + smarter sorting** — a name/email search box and quick filters ("interview-marked", "needs review", "failed"). | Faster navigation of large sessions. | S |
| 12 | **Candidate comparison view** — side-by-side of 2–4 selected candidates (scores per criterion + summaries). | Final shortlisting is inherently comparative. | M |
| 13 | **Retry/repair failed candidates** — surface evaluation errors clearly with a one-click bulk "retry failed". | Single re-run exists; failures need a visible, batched path. | S |
| 14 | **Inline help & empty states** — short tooltips on rubric/anchors/decisions and friendly empty screens with the next action. | Lowers the learning curve for non-technical reviewers (viewers). | S |

## Tier 3 — Quality, reliability & scale (when the basics are solid)

| # | Feature | Why it matters | Effort |
|---|---------|----------------|--------|
| 15 | **Automated test suite** — unit tests for the pure pipeline (name extraction, `debias_text`, weighted score, document classification, mbox parse). | Zero tests today; these functions are the core and are easy to test. | M |
| 16 | **System health page** — check LiteLLM/Ollama reachability, available models, DB status; clear setup errors. | Most failures are connectivity/model issues — make them self-diagnosable. | S |
| 17 | **Profile/rubric template library** — starter rubrics for common roles to clone. | Faster, more consistent profile creation. | S |
| 18 | **Analytics** — funnel (parsed → evaluated → interview → reject), score distributions, diversity stats over time. | Hiring insight + bias monitoring. | M |
| 19 | **Postgres + task-queue option** — for multiple concurrent recruiters / larger volumes (SQLAlchemy already abstracts the DB; background thread → worker). | Productization path; not needed for a single team yet. | L |
| 20 | **Direct email sending** (Graph/Gmail service mailbox) with logged history, instead of opening a compose draft. | Closes the loop on candidate communication. | L |

---

## Recommended next 3 increments

1. **"Trust pack" (Tier 1: #1, #4, #5, #6)** — enforce password change, redact logs, lock down authz, harden login. Small, mostly-config, removes the scariest risks.
2. **"Compliance pack" (Tier 1: #2, #3, #7)** — audit log + retention/purge + backup. Makes it defensible to store real applicant data.
3. **"Daily-driver pack" (Tier 2: #8, #9, #10, #11)** — dashboard + completion notification + bulk decisions + contact tracking + search. The biggest felt improvement for actual reviewing.

> Suggested order rationale: ship the small security wins first (cheap, critical), then the compliance backbone, then the usability multipliers. Tests (#15) can run alongside any pack to lock in the pipeline behavior.
