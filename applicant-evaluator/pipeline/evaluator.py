"""
LangChain evaluation chain against a LiteLLM (OpenAI-compatible) proxy.

Two-call evaluation:
  1. _invoke_llm() → ScoringResult (criterion scores 0–3 + inferred gender)
  2. Python computes weighted average (compute_weighted_score)
  3. _invoke_llm() → SummaryResult (fit summary + recommendation)

We deliberately do NOT use with_structured_output() because it wraps every
call in a retry loop that hangs indefinitely when a thinking model's JSON
validation fails. Instead we invoke ChatOpenAI with response_format=json_object,
recover JSON (stripping any <think>…</think> blocks Qwen emits), and validate
with Pydantic ourselves — raising immediately so the caller can store and
surface the raw response.

Public API:
  get_available_models() -> list[str]
  build_scoring_llm(model_name) -> ChatOpenAI
  build_summary_llm(model_name) -> ChatOpenAI
  build_vision_llm(model_name) -> ChatOpenAI
  evaluate_candidate(...) -> tuple[EvaluationResult, dict[str, str]]
  compute_weighted_score(criterion_scores, criteria) -> float
  build_rejection_mailto(email, name, role_title, gender) -> str
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Callable, Literal, Optional
from urllib.parse import quote

import requests
from pydantic import BaseModel, Field

from utils.llm_config import LLMConfigError, get_llm_settings

logger = logging.getLogger("applicant_evaluator.evaluator")

DEFAULT_MODEL = "qwen3.6:35b"
DEFAULT_VISION_MODEL = "gemma3:12b"
# Fast, non-thinking model for cheap per-candidate text tasks (identity extraction,
# profile-assistant suggestions) — the slow thinking model must not run 36× at parse.
DEFAULT_FAST_MODEL = "gemma3:12b"

# Fixed seed + temperature 0 → reproducible scores across runs (grounding goal).
LLM_SEED = 42


class LLMBackendError(RuntimeError):
    """Raised when the LiteLLM proxy is not reachable or misconfigured."""


# Backwards-compatible alias (older imports referenced OllamaNotRunningError).
OllamaNotRunningError = LLMBackendError


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class CriterionScore(BaseModel):
    score: int = Field(ge=0, le=3, description="Score from 0 (no fit) to 3 (excellent fit)")
    justification: str = Field(description="One sentence explaining this score")


_Gender = Literal["male", "female", "unknown"]


class ScoringResult(BaseModel):
    """Output of the first LLM call: raw criterion scores only.

    Gender is NOT inferred here — the scoring text is anonymized (name/gender/
    nationality/age redacted) for fair screening; gender is captured at parse time.
    """
    disqualified: bool
    disqualify_reason: Optional[str] = None
    criterion_scores: dict[str, CriterionScore]


_Recommendation = Literal["Strong Yes", "Yes", "Maybe", "No", "Strong No"]


class SummaryResult(BaseModel):
    """Output of the second LLM call: narrative summary + hiring recommendation."""
    fit_summary: str
    recommendation: _Recommendation


class EvaluationResult(BaseModel):
    """Assembled result stored to DB — combines both LLM calls + Python score."""
    disqualified: bool
    disqualify_reason: Optional[str]
    criterion_scores: dict[str, CriterionScore]
    overall_score: float = Field(ge=0.0, le=100.0)  # computed by Python
    fit_summary: str
    recommendation: str
    gender: str = "unknown"  # inferred during scoring; used for salutation


# ---------------------------------------------------------------------------
# Model discovery (LiteLLM / OpenAI-compatible)
# ---------------------------------------------------------------------------

def get_available_models() -> list[str]:
    """
    Query the LiteLLM proxy's OpenAI-compatible /models endpoint.

    Embedding models are filtered out (they can't be used for chat scoring).
    Raises LLMBackendError if the proxy is unreachable or misconfigured.
    """
    try:
        base_url, api_key = get_llm_settings()
    except LLMConfigError as exc:
        raise LLMBackendError(str(exc)) from exc

    try:
        resp = requests.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        entries = data.get("data", data if isinstance(data, list) else [])
        ids = {
            (m.get("id") or m.get("model_name"))
            for m in entries
            if (m.get("id") or m.get("model_name"))
        }
        return sorted(m for m in ids if "embedding" not in m.lower())
    except requests.exceptions.ConnectionError as exc:
        raise LLMBackendError(
            f"Cannot connect to the LLM proxy at {base_url}. "
            "Check that the LiteLLM service is running and reachable."
        ) from exc
    except Exception as exc:
        raise LLMBackendError(f"LLM proxy error: {exc}") from exc


# ---------------------------------------------------------------------------
# LLM builders  (ChatOpenAI against the LiteLLM proxy)
# ---------------------------------------------------------------------------

def _build_chat_llm(model_name: str, max_tokens: int):
    """ChatOpenAI client pointed at the LiteLLM proxy, forcing JSON output.

    seed + temperature=0 make scoring reproducible across runs. Qwen thinking
    models return <think> blocks inside content; _invoke_llm strips them.
    """
    from langchain_openai import ChatOpenAI

    base_url, api_key = get_llm_settings()
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        seed=LLM_SEED,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


def build_scoring_llm(model_name: str = DEFAULT_MODEL):
    """Call 1 (criterion scoring) — larger token budget for thinking models."""
    return _build_chat_llm(model_name, max_tokens=10000)


def build_summary_llm(model_name: str = DEFAULT_MODEL):
    """Call 2 (fit summary + recommendation)."""
    return _build_chat_llm(model_name, max_tokens=5000)


def build_vision_llm(model_name: str = DEFAULT_VISION_MODEL, max_tokens: int = 4000):
    """Vision client for scanned-PDF OCR — free-text output (no JSON format)."""
    from langchain_openai import ChatOpenAI

    base_url, api_key = get_llm_settings()
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        seed=LLM_SEED,
        max_tokens=max_tokens,
    )


def build_vision_json_llm(model_name: str = DEFAULT_VISION_MODEL, max_tokens: int = 500):
    """Vision client that returns JSON — used to classify a scanned document."""
    from langchain_openai import ChatOpenAI

    base_url, api_key = get_llm_settings()
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        seed=LLM_SEED,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


def build_json_llm(model_name: str = DEFAULT_FAST_MODEL, max_tokens: int = 1500):
    """Text JSON client for cheap helper tasks (identity extraction, suggestions)."""
    from langchain_openai import ChatOpenAI

    base_url, api_key = get_llm_settings()
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        seed=LLM_SEED,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


# Keep old names as aliases so session_setup.py doesn't need immediate changes
build_scoring_chain = build_scoring_llm
build_summary_chain = build_summary_llm


# ---------------------------------------------------------------------------
# Thinking-mode-safe invocation
# ---------------------------------------------------------------------------

# Kept as safety net: when reasoning=None the model may still emit <think> tags
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_CONTENT_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _find_json(text: str) -> str | None:
    """Return the first {...} block in text, or None."""
    m = _JSON_RE.search(text)
    return m.group(0) if m else None


def _invoke_llm(
    llm,
    messages: list,
    pydantic_model: type[BaseModel],
    label: str,
    callback=None,
) -> tuple[str, BaseModel]:
    """
    Invoke the LLM and extract a validated Pydantic object from the JSON response.

    Through the LiteLLM (OpenAI-compatible) proxy, Qwen thinking models return their
    reasoning as <think>…</think> blocks inside response.content; some providers
    instead expose it under additional_kwargs['reasoning_content']. Gemma is
    non-thinking and returns clean JSON in content.

    Recovery chain:
      1. Strip <think> tags from content, then find JSON.
      2. Look for JSON embedded inside a <think> block in content.
      3. Fall back to JSON in additional_kwargs['reasoning_content'].

    Returns (raw_response_text, parsed_instance).
    """
    from langchain_core.messages import BaseMessage

    cfg = {"callbacks": [callback]} if callback else {}
    response = llm.invoke(messages, config=cfg)

    if isinstance(response, BaseMessage):
        raw_text: str = str(response.content) if response.content else ""
        reasoning_content: str = response.additional_kwargs.get("reasoning_content", "") or ""
    else:
        raw_text = str(response)
        reasoning_content = ""

    logger.debug(
        "[LLM:%s] response content=%d chars, reasoning=%d chars",
        label, len(raw_text), len(reasoning_content),
    )
    if reasoning_content:
        logger.debug("[LLM:%s] reasoning preview: %.200s…", label, reasoning_content)

    # --- Strategy 1: clean content (primary path with reasoning=True) ---
    clean = _strip_thinking(raw_text)  # no-op when reasoning=True
    json_str = _find_json(clean)

    # --- Strategy 2: JSON embedded in <think> tags within content ---
    if json_str is None:
        for block in _THINK_CONTENT_RE.findall(raw_text):
            json_str = _find_json(block)
            if json_str:
                logger.warning(
                    "[LLM:%s] JSON found inside <think> block in content — "
                    "model did not output anything after thinking",
                    label,
                )
                break

    # --- Strategy 3: model put JSON in reasoning_content, nothing in content ---
    if json_str is None and reasoning_content:
        json_str = _find_json(reasoning_content)
        if json_str:
            logger.warning(
                "[LLM:%s] JSON found in reasoning_content, not in main response — "
                "model reasoning (%d chars) but empty actual output",
                label, len(reasoning_content),
            )

    if json_str is None:
        raise ValueError(
            f"No JSON found in LLM response.\n"
            f"content ({len(raw_text)} chars): {raw_text[:500]}\n"
            f"reasoning ({len(reasoning_content)} chars): {reasoning_content[:300]}"
        )

    data = json.loads(json_str)
    parsed = pydantic_model.model_validate(data)

    # Return something useful for debugging even when fallback paths were used
    debug_text = raw_text if raw_text else f"[from reasoning] {reasoning_content[:800]}"
    return debug_text, parsed


# ---------------------------------------------------------------------------
# Criterion spec (passed in from UI layer)
# ---------------------------------------------------------------------------

@dataclass
class RubricCriterionSpec:
    id: str
    name: str
    weight: float  # 0–100
    description: str
    is_hard_disqualifier: bool
    # Optional per-criterion anchors {"0":.., "1":.., "2":.., "3":..}; None → global scale.
    score_anchors: Optional[dict[str, str]] = None


# ---------------------------------------------------------------------------
# Python weighted score computation
# ---------------------------------------------------------------------------

def compute_weighted_score(
    criterion_scores: dict[str, CriterionScore],
    criteria: list[RubricCriterionSpec],
) -> float:
    """
    Compute a 0–100 weighted average from raw 0–3 criterion scores.
    Each score is normalised to 0–100 (score/3 * 100) before weighting.
    """
    total_weight = sum(c.weight for c in criteria)
    if total_weight == 0:
        return 0.0

    weighted_sum = 0.0
    for c in criteria:
        cs = criterion_scores.get(c.name)
        if cs is not None:
            normalised = (cs.score / 3) * 100
            weighted_sum += normalised * (c.weight / total_weight)

    return round(weighted_sum, 1)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _build_scoring_prompt(
    cv_text: str,
    role_description: str,
    criteria: list[RubricCriterionSpec],
    ideal_candidate_description: str = "",
    no_cv: bool = False,
) -> list:
    from langchain_core.messages import HumanMessage, SystemMessage

    # Build each rubric entry; inline criterion-specific anchors when provided so
    # the model grades against concrete evidence thresholds (consistency across runs).
    rubric_lines = []
    for c in criteria:
        hd_tag = " [HARD DISQUALIFIER]" if c.is_hard_disqualifier else ""
        rubric_lines.append(f"- {c.name} (weight={c.weight:.0f}%{hd_tag}): {c.description}")
        if c.score_anchors:
            rubric_lines.append("    Score anchors:")
            for level in ("0", "1", "2", "3"):
                if c.score_anchors.get(level):
                    rubric_lines.append(f"      {level} = {c.score_anchors[level]}")

    disqualifiers = [c for c in criteria if c.is_hard_disqualifier]
    dq_note = ""
    if disqualifiers:
        dq_names = ", ".join(c.name for c in disqualifiers)
        dq_note = (
            f"\n\nHARD DISQUALIFIERS: If the candidate fails ANY of the following: "
            f"{dq_names} — set disqualified=true and provide a disqualify_reason. "
            f"Still score ALL criteria regardless of disqualification status."
        )

    reference_block = ""
    if ideal_candidate_description.strip():
        reference_block = (
            f"\nREFERENCE PROFILE (ideal candidate — calibrate scores against this):\n"
            f"{ideal_candidate_description.strip()}\n"
        )

    no_cv_note = ""
    if no_cv:
        no_cv_note = (
            "\nIMPORTANT: This applicant did NOT attach a CV — only an email message "
            "and/or supporting documents are available. Required evidence is largely "
            "missing. Score conservatively: do NOT assume unstated qualifications, and "
            "give low scores where the CV would normally provide the evidence.\n"
        )

    criterion_keys = ", ".join(f'"{c.name}"' for c in criteria)

    system = f"""You are an expert recruiter evaluating a job applicant's CV.

ROLE: {role_description}
{reference_block}{no_cv_note}
RUBRIC:
{chr(10).join(rubric_lines)}
{dq_note}

DEFAULT SCORING SCALE (use ONLY for criteria without their own score anchors):
  0 = No evidence
  1 = Weak or indirect evidence
  2 = Clear evidence, meets expectations
  3 = Excellent, exceeds expectations

For criteria that list their own score anchors, grade strictly against those anchors.
Base every score on concrete evidence in the CV; do not speculate.

FAIRNESS: Identifying details (name, gender, nationality/ethnicity, age, photo,
contact info) have been redacted and appear as [NAME]/[REDACTED]. Judge ONLY on
skills, experience and evidence. Never infer or factor in any protected attribute.

OUTPUT: Return valid JSON with this exact schema:
{{
  "disqualified": bool,
  "disqualify_reason": string or null,
  "criterion_scores": {{
    <criterion_name>: {{"score": 0-3, "justification": "one sentence"}}
  }}
}}

The criterion_scores keys must be exactly: {criterion_keys}
Do NOT compute an overall score — that is done externally.
"""
    human = f"""Evaluate this CV:

---CV START---
{cv_text}
---CV END---
"""
    return [SystemMessage(content=system), HumanMessage(content=human)]


def _build_summary_prompt(
    role_description: str,
    criteria: list[RubricCriterionSpec],
    criterion_scores: dict[str, CriterionScore],
    overall_score: float,
    disqualified: bool,
    disqualify_reason: Optional[str],
) -> list:
    from langchain_core.messages import HumanMessage, SystemMessage

    breakdown_lines = []
    for c in criteria:
        cs = criterion_scores.get(c.name)
        if cs:
            breakdown_lines.append(
                f"  - {c.name} ({c.weight:.0f}%): {cs.score}/3 — {cs.justification}"
            )

    dq_section = ""
    if disqualified:
        dq_section = f"\nNOTE: Candidate is disqualified. Reason: {disqualify_reason or 'hard disqualifier failed'}\n"

    system = f"""You are an expert recruiter writing a brief hiring assessment.

ROLE: {role_description}

CANDIDATE RESULTS (overall score: {overall_score:.1f}/100){dq_section}
{chr(10).join(breakdown_lines)}

Write 2–3 sentences summarising the candidate's fit for the role.
Then choose exactly ONE recommendation from this list (copy it verbatim):
  Strong Yes, Yes, Maybe, No, Strong No

OUTPUT: Return valid JSON with this exact schema:
{{
  "fit_summary": "2-3 sentence paragraph here",
  "recommendation": "Recommendation from the list above"
}}
"""
    human = "Provide the fit summary and recommendation."
    return [SystemMessage(content=system), HumanMessage(content=human)]


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_candidate(
    scoring_llm,
    summary_llm,
    cv_text: str,
    role_description: str,
    criteria: list[RubricCriterionSpec],
    step_cb: Optional[Callable[[str], None]] = None,
    model_name: str = DEFAULT_MODEL,
    ideal_candidate_description: str = "",
    no_cv: bool = False,
) -> tuple[EvaluationResult, dict[str, str]]:
    """
    Full two-call evaluation for a single candidate.

    Returns:
        (EvaluationResult, raw_responses)
        where raw_responses = {"scoring": "<raw text>", "summary": "<raw text>"}
        Raw responses are always returned — even on success — so the caller can
        store them for debugging.

    Raises:
        Any exception from LLM call / JSON parsing / Pydantic validation,
        with the raw_responses dict partially filled so the caller can save it.
    """
    from utils.llm_callback import LLMLogCallback

    raw_responses: dict[str, str] = {"scoring": "", "summary": ""}

    def _step(msg: str) -> None:
        logger.info(msg)
        if step_cb:
            step_cb(msg)

    # --- Call 1: score each criterion ---
    _step("📋 Scoring criteria (LLM call 1)…")
    t1 = time.monotonic()
    scoring_prompt = _build_scoring_prompt(
        cv_text, role_description, criteria, ideal_candidate_description, no_cv=no_cv
    )
    raw_scoring, scoring = _invoke_llm(
        scoring_llm, scoring_prompt, ScoringResult, "scoring", LLMLogCallback("scoring")
    )
    raw_responses["scoring"] = raw_scoring
    _step(
        f"   ✅ {len(scoring.criterion_scores)} criteria scored in {time.monotonic()-t1:.1f}s"
        + (f" | ⚠ Disqualified: {scoring.disqualify_reason}" if scoring.disqualified else "")
    )

    # --- Python weighted average ---
    _step("🧮 Computing weighted score…")
    overall_score = compute_weighted_score(scoring.criterion_scores, criteria)
    _step(f"   ✅ Overall score: {overall_score:.1f}/100")

    # --- Call 2: generate summary ---
    _step("✍️  Generating fit summary (LLM call 2)…")
    t2 = time.monotonic()
    summary_prompt = _build_summary_prompt(
        role_description, criteria,
        scoring.criterion_scores, overall_score,
        scoring.disqualified, scoring.disqualify_reason,
    )
    raw_summary, summary = _invoke_llm(
        summary_llm, summary_prompt, SummaryResult, "summary", LLMLogCallback("summary")
    )
    raw_responses["summary"] = raw_summary
    _step(
        f"   ✅ Recommendation: {summary.recommendation}  "
        f"(summary in {time.monotonic()-t2:.1f}s)"
    )

    result = EvaluationResult(
        disqualified=scoring.disqualified,
        disqualify_reason=scoring.disqualify_reason,
        criterion_scores=scoring.criterion_scores,
        overall_score=overall_score,
        fit_summary=summary.fit_summary,
        recommendation=summary.recommendation,
        # Gender is determined at parse time (on raw text), not from anonymized scoring.
        gender="unknown",
    )
    return result, raw_responses


# ---------------------------------------------------------------------------
# Gendered salutations + rejection email builder
# ---------------------------------------------------------------------------

def gender_salutation(gender: str, name: str) -> tuple[str, str]:
    """
    Return (english, german) salutation lines for the given inferred gender.

    Falls back to gender-neutral forms when gender is unknown or the name is empty.
    """
    g = (gender or "unknown").lower()
    if not name:
        return "Dear Applicant", "Sehr geehrte/r Bewerber/in"
    if g == "male":
        return f"Dear Mr. {name}", f"Sehr geehrter Herr {name}"
    if g == "female":
        return f"Dear Ms. {name}", f"Sehr geehrte Frau {name}"
    return f"Dear {name}", f"Sehr geehrte/r {name}"


def _rejection_subject_body(name: str, role_title: str, gender: str) -> tuple[str, str]:
    """Return (subject, body) for the bilingual (EN + DE) rejection email."""
    en_salutation, de_salutation = gender_salutation(gender, name)
    subject = f"Re: Application – {role_title}"
    body = (
        f"{en_salutation},\n\n"
        f"Thank you for your interest in the {role_title} position and for taking "
        f"the time to submit your application. After careful consideration we have "
        f"decided not to move forward with your application at this time.\n\n"
        f"We truly appreciate your effort and wish you all the best in your "
        f"future endeavours.\n\n"
        f"Kind regards\n\n"
        f"---\n\n"
        f"{de_salutation},\n\n"
        f"vielen Dank für Ihr Interesse an der Stelle {role_title} und für die "
        f"Einreichung Ihrer Bewerbungsunterlagen. Nach sorgfältiger Prüfung haben wir "
        f"entschieden, Ihre Bewerbung leider nicht weiterzuverfolgen.\n\n"
        f"Wir schätzen Ihre Mühe sehr und wünschen Ihnen für Ihre weitere "
        f"berufliche Zukunft alles Gute.\n\n"
        f"Mit freundlichen Grüßen"
    )
    return subject, body


def _interview_subject_body(
    name: str, role_title: str, gender: str, booking_link: str
) -> tuple[str, str]:
    """Return (subject, body) for the bilingual (EN + DE) interview invitation."""
    en_salutation, de_salutation = gender_salutation(gender, name)
    subject = f"Interview invitation – {role_title}"
    link_en = (
        f"Please pick a time slot that suits you here:\n{booking_link}\n\n"
        if booking_link else
        "We will contact you shortly with proposed time slots.\n\n"
    )
    link_de = (
        f"Bitte wählen Sie hier einen für Sie passenden Termin:\n{booking_link}\n\n"
        if booking_link else
        "Wir melden uns in Kürze mit Terminvorschlägen bei Ihnen.\n\n"
    )
    body = (
        f"{en_salutation},\n\n"
        f"Thank you for your application for the {role_title} position. We were "
        f"impressed by your profile and would like to invite you to an interview.\n\n"
        f"{link_en}"
        f"We look forward to speaking with you.\n\n"
        f"Kind regards\n\n"
        f"---\n\n"
        f"{de_salutation},\n\n"
        f"vielen Dank für Ihre Bewerbung für die Stelle {role_title}. Ihr Profil hat "
        f"uns überzeugt und wir möchten Sie gerne zu einem Vorstellungsgespräch einladen.\n\n"
        f"{link_de}"
        f"Wir freuen uns auf das Gespräch mit Ihnen.\n\n"
        f"Mit freundlichen Grüßen"
    )
    return subject, body


def _mailto(email: str, subject: str, body: str, from_address: str = "") -> str:
    url = f"mailto:{quote(email)}?subject={quote(subject)}&body={quote(body)}"
    if from_address:
        url += f"&from={quote(from_address)}"
    return url


def _outlook_web(email: str, subject: str, body: str) -> str:
    return (
        "https://outlook.office.com/mail/deeplink/compose"
        f"?to={quote(email)}&subject={quote(subject)}&body={quote(body)}"
    )


def build_rejection_url(
    method: str, email: str, name: str, role_title: str,
    gender: str = "unknown", from_address: str = "",
) -> str:
    """Browser-openable rejection-email URL for the given client-side method."""
    subject, body = _rejection_subject_body(name, role_title, gender)
    if method == "outlook_web":
        return _outlook_web(email, subject, body)
    return _mailto(email, subject, body, from_address)


def build_interview_url(
    method: str, email: str, name: str, role_title: str,
    gender: str = "unknown", from_address: str = "", booking_link: str = "",
) -> str:
    """Browser-openable interview-invitation URL (includes the self-booking link)."""
    subject, body = _interview_subject_body(name, role_title, gender, booking_link)
    if method == "outlook_web":
        return _outlook_web(email, subject, body)
    return _mailto(email, subject, body, from_address)


# Back-compat aliases (older imports).
def build_rejection_mailto(email, name, role_title, gender="unknown", from_address=""):
    return build_rejection_url("system", email, name, role_title, gender, from_address)


def build_outlook_web_url(email, name, role_title, gender="unknown", from_address=""):
    return build_rejection_url("outlook_web", email, name, role_title, gender, from_address)
