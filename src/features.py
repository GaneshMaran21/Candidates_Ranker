"""Trap detection and role-fit feature extraction."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import date, datetime
from typing import Any

from src.constants import (
    CHATGPT_CURIOUS_PHRASE,
    CONSULTING_FIRMS,
    CV_ONLY_KEYWORDS,
    FICTION_EMPLOYERS,
    INDIA_LOCATIONS,
    IR_KEYWORDS,
    IR_TITLES,
    JD_RELEVANT_SKILLS,
    NON_ML_TITLES,
    PRODUCT_COMPANIES,
    PROFICIENCY_SCORES,
    RECYCLED_BLOCK_MARKERS,
)
from src.honeypot import honeypot_score
from src.text_utils import build_career_text


def _contains_any(text: str, items: set[str] | list[str]) -> bool:
    text_l = text.lower()
    return any(item in text_l for item in items)


def detect_recycled_blocks(career_history: list[dict[str, Any]]) -> bool:
    descriptions = [
        (role.get("description") or "").strip().lower()
        for role in career_history
        if role.get("description")
    ]
    if len(descriptions) < 2:
        return False

    marker_hits = sum(
        1 for desc in descriptions if any(marker in desc for marker in RECYCLED_BLOCK_MARKERS)
    )
    if marker_hits >= 2:
        return True

    from collections import Counter

    for desc, count in Counter(descriptions).items():
        if count >= 2 and any(marker in desc for marker in RECYCLED_BLOCK_MARKERS):
            return True
    return False


def detect_title_summary_mismatch(candidate: dict[str, Any]) -> bool:
    profile = candidate.get("profile", {})
    summary = (profile.get("summary") or "").lower()
    title = (profile.get("current_title") or "").lower()
    mismatch_pairs = [
        ("marketing manager", "mechanical engineer"),
        ("marketing manager", "customer support"),
        ("marketing manager", "operations manager"),
        ("marketing manager", "hr manager"),
        ("marketing manager", "accountant"),
    ]
    for summary_key, title_key in mismatch_pairs:
        if summary_key in summary and title_key in title:
            return True
    return False


def consulting_only_career(career_history: list[dict[str, Any]]) -> bool:
    companies = [(role.get("company") or "").lower() for role in career_history]
    if not companies:
        return False
    consulting_hits = sum(1 for c in companies if any(firm in c for firm in CONSULTING_FIRMS))
    product_hits = sum(1 for c in companies if any(prod in c for prod in PRODUCT_COMPANIES))
    return consulting_hits == len(companies) and product_hits == 0


def cv_only_without_ir(candidate: dict[str, Any]) -> bool:
    career = build_career_text(candidate)
    title = (candidate.get("profile", {}).get("current_title") or "").lower()
    has_cv = any(kw in title or kw in career for kw in CV_ONLY_KEYWORDS)
    has_ir = any(kw in career for kw in IR_KEYWORDS)
    return has_cv and not has_ir


def trap_multiplier(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    reasons: list[str] = []
    profile = candidate.get("profile", {})
    summary = profile.get("summary") or ""
    title = (profile.get("current_title") or "").lower()
    career = candidate.get("career_history", [])

    multiplier = 1.0

    if CHATGPT_CURIOUS_PHRASE in summary:
        multiplier *= 0.02
        reasons.append("ai-curious non-technical template")

    if detect_title_summary_mismatch(candidate):
        multiplier *= 0.03
        reasons.append("title/summary mismatch")

    if detect_recycled_blocks(career):
        multiplier *= 0.05
        reasons.append("recycled career descriptions")

    if consulting_only_career(career):
        multiplier *= 0.08
        reasons.append("consulting-only career")

    if cv_only_without_ir(candidate):
        multiplier *= 0.1
        reasons.append("cv/speech focus without IR")

    if title in NON_ML_TITLES:
        career_text = build_career_text(candidate)
        ir_hits = sum(1 for kw in IR_KEYWORDS if kw in career_text)
        if ir_hits < 2:
            multiplier *= 0.04
            reasons.append("non-ML title without IR evidence")

    hp_mult, hp_reasons = honeypot_score(candidate)
    if hp_mult == 0.0:
        return 0.0, reasons + hp_reasons
    multiplier *= hp_mult
    reasons.extend(hp_reasons)

    return max(multiplier, 0.0), reasons


def role_fit_score(candidate: dict[str, Any]) -> float:
    profile = candidate.get("profile", {})
    career_text = build_career_text(candidate)
    title = (profile.get("current_title") or "").lower()
    headline = (profile.get("headline") or "").lower()
    years = float(profile.get("years_of_experience") or 0)

    ir_hits = sum(1 for kw in IR_KEYWORDS if kw in career_text)
    ir_score = min(ir_hits / 8.0, 1.0)

    title_score = 0.0
    for ir_title in IR_TITLES:
        if ir_title in title or ir_title in headline:
            title_score = max(title_score, 1.0 if "senior" in ir_title or "lead" in ir_title else 0.75)
    if "search, ranking" in headline or "search & ranking" in headline:
        title_score = max(title_score, 0.95)
    if "intelligence layer" in career_text:
        title_score = max(title_score, 1.0)

    company_score = 0.0
    for role in candidate.get("career_history", []):
        company = (role.get("company") or "").lower()
        if any(prod in company for prod in PRODUCT_COMPANIES):
            company_score = max(company_score, 1.0)
        elif any(fic in company for fic in FICTION_EMPLOYERS):
            company_score = min(company_score, 0.2)

    if company_score == 0.0:
        company_score = 0.35

    exp_score = 1.0
    if years < 4:
        exp_score = 0.35
    elif years < 5:
        exp_score = 0.65
    elif years <= 9:
        exp_score = 1.0
    elif years <= 12:
        exp_score = 0.75
    else:
        exp_score = 0.55

    production_markers = [
        "production", "shipped", "deployed", "p95", "qps", "a/b",
        "revenue-per-search", "offline-online", "at scale",
    ]
    prod_hits = sum(1 for m in production_markers if m in career_text)
    production_score = min(prod_hits / 4.0, 1.0)

    return (
        0.30 * ir_score
        + 0.30 * title_score
        + 0.15 * company_score
        + 0.15 * exp_score
        + 0.10 * production_score
    )


def skills_trust_score(candidate: dict[str, Any]) -> float:
    skills = candidate.get("skills", [])
    assessments = candidate.get("redrob_signals", {}).get("skill_assessment_scores") or {}
    career_text = build_career_text(candidate)
    total = 0.0
    weight_sum = 0.0

    for skill in skills:
        name = (skill.get("name") or "").strip()
        name_l = name.lower()
        if name_l not in JD_RELEVANT_SKILLS and not any(j in name_l for j in JD_RELEVANT_SKILLS):
            continue
        prof = PROFICIENCY_SCORES.get((skill.get("proficiency") or "").lower(), 0.25)
        endorsements = skill.get("endorsements") or 0
        duration = skill.get("duration_months") or 0
        assessment = assessments.get(name)
        trust = prof * math.log1p(endorsements) * math.log1p(max(duration, 1))
        if prof >= 0.75 and endorsements == 0 and duration < 6:
            trust *= 0.15
        if assessment is not None:
            trust *= max(assessment / 100.0, 0.2)
        if name_l in career_text or any(part in career_text for part in name_l.split()):
            trust *= 1.2
        total += trust
        weight_sum += 1.0

    if weight_sum == 0:
        return 0.0
    return min(total / (weight_sum * 4.0), 1.0)


def experience_education_score(candidate: dict[str, Any]) -> float:
    profile = candidate.get("profile", {})
    years = float(profile.get("years_of_experience") or 0)
    edu = candidate.get("education", [])
    tier_scores = {"tier_1": 1.0, "tier_2": 0.85, "tier_3": 0.65, "tier_4": 0.45, "unknown": 0.5}
    best_tier = max((tier_scores.get(e.get("tier", "unknown"), 0.5) for e in edu), default=0.5)
    exp = 1.0 if 5 <= years <= 9 else (0.7 if 4 <= years <= 12 else 0.4)
    return 0.6 * exp + 0.4 * best_tier


def behavioral_multiplier(candidate: dict[str, Any]) -> float:
    signals = candidate.get("redrob_signals", {})
    profile = candidate.get("profile", {})
    location = (profile.get("location") or "").lower()
    country = (profile.get("country") or "").lower()

    mult = 1.0

    if not signals.get("open_to_work_flag", False):
        mult *= 0.88

    response_rate = signals.get("recruiter_response_rate")
    if response_rate is not None:
        if response_rate < 0.2:
            mult *= 0.85
        elif response_rate >= 0.6:
            mult *= 1.04

    notice = signals.get("notice_period_days")
    if notice is not None:
        if notice <= 30:
            mult *= 1.05
        elif notice > 60:
            mult *= 0.92

    last_active = signals.get("last_active_date")
    if last_active:
        try:
            active = datetime.strptime(last_active[:10], "%Y-%m-%d").date()
            days_stale = (date(2026, 6, 8) - active).days
            if days_stale > 120:
                mult *= 0.82
            elif days_stale <= 30:
                mult *= 1.03
        except ValueError:
            pass

    saved = signals.get("saved_by_recruiters_30d") or 0
    if saved >= 10:
        mult *= 1.04
    elif saved == 0:
        mult *= 0.97

    if country == "india" or _contains_any(location, INDIA_LOCATIONS):
        mult *= 1.03

    if not signals.get("verified_email", False):
        mult *= 0.96
    if not signals.get("verified_phone", False):
        mult *= 0.98

    github = signals.get("github_activity_score")
    if github is not None and github >= 30:
        mult *= 1.02
    elif github == -1:
        mult *= 0.98

    return max(min(mult, 1.12), 0.80)
