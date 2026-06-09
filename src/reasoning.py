"""Fact-based reasoning generation for submission CSV."""

from __future__ import annotations

from typing import Any

from src.constants import IR_KEYWORDS
from src.text_utils import build_career_text


def _top_ir_evidence(candidate: dict[str, Any], limit: int = 2) -> list[str]:
    career = build_career_text(candidate)
    hits = [kw for kw in IR_KEYWORDS if kw in career]
    return hits[:limit]


def _concern(candidate: dict[str, Any], components: dict[str, float]) -> str | None:
    signals = candidate.get("redrob_signals", {})
    profile = candidate.get("profile", {})
    years = profile.get("years_of_experience")
    notice = signals.get("notice_period_days")
    response = signals.get("recruiter_response_rate")

    if components.get("trap_multiplier", 1.0) < 0.2:
        return "profile coherence concerns"
    if notice and notice > 60:
        return f"{notice}-day notice"
    if response is not None and response < 0.25:
        return f"low response rate ({response:.2f})"
    if years is not None and years < 5:
        return f"below target experience band ({years:.1f} yrs)"
    if not signals.get("open_to_work_flag", True):
        return "not marked open to work"
    return None


def generate_reasoning(candidate: dict[str, Any], components: dict[str, float]) -> str:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    title = profile.get("current_title") or "Unknown title"
    years = profile.get("years_of_experience")
    years_text = f"{years:.1f} yrs" if isinstance(years, (int, float)) else "unknown yrs"

    evidence = _top_ir_evidence(candidate)
    evidence_text = ", ".join(evidence) if evidence else "limited IR evidence in career text"

    skills = candidate.get("skills", [])
    jd_skill_count = sum(
        1 for s in skills
        if (s.get("proficiency") or "").lower() in {"advanced", "expert"}
        and (s.get("duration_months") or 0) >= 12
    )

    response = signals.get("recruiter_response_rate")
    response_text = f"response rate {response:.2f}" if response is not None else "response rate n/a"

    base = (
        f"{title} with {years_text}; {evidence_text}; "
        f"{jd_skill_count} trusted JD-relevant skills; {response_text}."
    )

    concern = _concern(candidate, components)
    if concern:
        base = base[:-1] + f"; concern: {concern}."
    return base
