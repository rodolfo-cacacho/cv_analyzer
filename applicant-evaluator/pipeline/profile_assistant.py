"""
LLM brainstorming helpers for the profile editor: suggest rubric criteria and an
ideal-candidate description from the role title + description. Uses the fast JSON
model so the recruiter gets quick suggestions to edit, not a blocking wait.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

logger = logging.getLogger("applicant_evaluator.profile_assistant")

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _invoke_json(system: str, human: str, max_tokens: int = 1800) -> dict:
    from langchain_core.messages import HumanMessage, SystemMessage

    from pipeline.evaluator import DEFAULT_FAST_MODEL, build_json_llm

    llm = build_json_llm(DEFAULT_FAST_MODEL, max_tokens=max_tokens)
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
    content = resp.content if isinstance(resp.content, str) else str(resp.content)
    m = _JSON_RE.search(content)
    return json.loads(m.group(0)) if m else {}


def suggest_rubric_criteria(role_title: str, role_description: str) -> list[dict]:
    """
    Suggest 4–6 weighted rubric criteria from the role. Weights are normalized to
    sum to 100. Returns [{name, weight, description, anchors:{"0".."3"}}].
    """
    system = (
        "You are an expert recruiter designing a scoring rubric for a role. "
        "Propose 4 to 6 evaluation criteria. Return JSON ONLY:\n"
        '{"criteria": [{"name": "Short name", "weight": 25, '
        '"description": "what to look for", '
        '"anchors": {"0": "no evidence", "1": "weak", "2": "meets", "3": "exceeds"}}]}\n'
        "Weights are integers that should sum to about 100. Keep names short (1-4 words). "
        "Make anchors concrete and role-specific so scoring is consistent."
    )
    human = f"ROLE TITLE: {role_title}\n\nROLE DESCRIPTION:\n{role_description}"
    try:
        data = _invoke_json(system, human)
    except Exception as exc:
        logger.warning("suggest_rubric_criteria failed: %s", exc)
        return []

    raw = data.get("criteria", []) if isinstance(data, dict) else []
    criteria = []
    for c in raw:
        if not isinstance(c, dict) or not str(c.get("name", "")).strip():
            continue
        anchors = c.get("anchors") or {}
        criteria.append({
            "name": str(c["name"]).strip(),
            "weight": float(c.get("weight", 0) or 0),
            "description": str(c.get("description", "")).strip(),
            "anchors": {k: str(anchors.get(k, "")).strip() for k in ("0", "1", "2", "3")},
        })
    if not criteria:
        return []

    # Normalize weights to sum 100 (rounded), fixing the remainder on the largest.
    total = sum(c["weight"] for c in criteria) or float(len(criteria))
    for c in criteria:
        c["weight"] = round(c["weight"] / total * 100) if total else round(100 / len(criteria))
    diff = 100 - sum(c["weight"] for c in criteria)
    if diff and criteria:
        criteria[max(range(len(criteria)), key=lambda i: criteria[i]["weight"])]["weight"] += diff
    return criteria


def suggest_ideal_candidate(role_title: str, role_description: str) -> str:
    """Suggest a concise ideal-candidate reference paragraph (3–5 sentences)."""
    system = (
        "You are an expert recruiter. Write a concise 'ideal candidate' reference "
        "profile (3-5 sentences) describing the background, skills and experience the "
        "strongest applicant would have. Return JSON ONLY: {\"ideal_candidate\": \"...\"}. "
        "Be concrete (degrees, years, tools/skills, languages) so it can calibrate scoring."
    )
    human = f"ROLE TITLE: {role_title}\n\nROLE DESCRIPTION:\n{role_description}"
    try:
        data = _invoke_json(system, human, max_tokens=600)
        return str(data.get("ideal_candidate", "")).strip()
    except Exception as exc:
        logger.warning("suggest_ideal_candidate failed: %s", exc)
        return ""
