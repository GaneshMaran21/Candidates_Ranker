"""Honeypot and inconsistency detection."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from src.constants import PROFICIENCY_SCORES


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def check_inverted_salary(signals: dict[str, Any]) -> bool:
    salary = signals.get("expected_salary_range_inr_lpa") or {}
    min_val = salary.get("min")
    max_val = salary.get("max")
    if min_val is None or max_val is None:
        return False
    try:
        return float(min_val) > float(max_val)
    except (TypeError, ValueError):
        return False


def check_impossible_education(education: list[dict[str, Any]]) -> bool:
    suspicious_fields = {"mba", "commerce", "marketing", "finance", "accounting"}
    for edu in education:
        degree = (edu.get("degree") or "").lower()
        field = (edu.get("field_of_study") or "").lower()
        start_year = edu.get("start_year")
        end_year = edu.get("end_year")
        if start_year and end_year and end_year < start_year:
            return True
        if "ph.d" in degree and any(x in field for x in suspicious_fields):
            return True
        if degree.strip() in {"b.sc", "b.sc."} and "mba" in field:
            return True
        if "m.tech" in degree and "commerce" in field:
            return True
    return False


def check_expert_zero_duration_skills(skills: list[dict[str, Any]], threshold: int = 4) -> bool:
    count = 0
    for skill in skills:
        proficiency = (skill.get("proficiency") or "").lower()
        duration = skill.get("duration_months") or 0
        if proficiency == "expert" and duration == 0:
            count += 1
            if count >= threshold:
                return True
    return False


def check_impossible_career_timeline(career_history: list[dict[str, Any]]) -> bool:
    total_months = 0
    for role in career_history:
        duration = role.get("duration_months") or 0
        total_months += duration
        start = _parse_date(role.get("start_date"))
        end = _parse_date(role.get("end_date"))
        if start and end and end < start:
            return True
    years = total_months / 12.0
    profile_years = None
    return years > 45


def check_skill_assessment_mismatch(
    skills: list[dict[str, Any]],
    assessments: dict[str, float],
    threshold: int = 3,
) -> bool:
    mismatches = 0
    for skill in skills:
        name = skill.get("name", "")
        proficiency = (skill.get("proficiency") or "").lower()
        score = assessments.get(name)
        if score is None:
            continue
        if proficiency in {"advanced", "expert"} and score < 35:
            mismatches += 1
            if mismatches >= threshold:
                return True
    return False


def honeypot_score(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    """Return multiplier in [0, 1] and reasons. 0 means hard honeypot."""
    reasons: list[str] = []
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])
    career = candidate.get("career_history", [])

    if check_inverted_salary(signals):
        reasons.append("inverted salary range")
    if check_impossible_education(education):
        reasons.append("impossible education")
    if check_expert_zero_duration_skills(skills):
        reasons.append("expert skills with zero duration")
    if check_impossible_career_timeline(career):
        reasons.append("impossible career timeline")

    assessments = signals.get("skill_assessment_scores") or {}
    if check_skill_assessment_mismatch(skills, assessments):
        reasons.append("skill assessment mismatch")

    if len(reasons) >= 2:
        return 0.0, reasons
    if len(reasons) == 1:
        return 0.05, reasons
    return 1.0, reasons
