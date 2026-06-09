"""Hybrid scoring and ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.features import (
    behavioral_multiplier,
    experience_education_score,
    role_fit_score,
    skills_trust_score,
    trap_multiplier,
)


@dataclass
class ScoredCandidate:
    candidate_id: str
    score: float
    candidate: dict[str, Any]
    components: dict[str, float]
    trap_reasons: list[str]


def cosine_similarity(vec: np.ndarray, matrix: np.ndarray) -> float:
    dot = float(np.dot(matrix, vec))
    norm = float(np.linalg.norm(matrix) * np.linalg.norm(vec))
    if norm == 0:
        return 0.0
    return dot / norm


def normalize_bm25(raw_scores: np.ndarray) -> np.ndarray:
    if raw_scores.size == 0:
        return raw_scores
    min_s = float(raw_scores.min())
    max_s = float(raw_scores.max())
    if max_s - min_s < 1e-9:
        return np.zeros_like(raw_scores)
    return (raw_scores - min_s) / (max_s - min_s)


def compute_fit_score(
    role_fit: float,
    semantic: float,
    bm25: float,
    skills: float,
    exp_edu: float,
) -> float:
    hybrid_retrieval = 0.6 * semantic + 0.4 * bm25
    return (
        0.35 * role_fit
        + 0.25 * hybrid_retrieval
        + 0.20 * skills
        + 0.20 * exp_edu
    )


def score_candidate(
    candidate: dict[str, Any],
    semantic: float,
    bm25: float,
) -> ScoredCandidate:
    trap_mult, trap_reasons = trap_multiplier(candidate)
    role_fit = role_fit_score(candidate)
    skills = skills_trust_score(candidate)
    exp_edu = experience_education_score(candidate)
    fit = compute_fit_score(role_fit, semantic, bm25, skills, exp_edu)
    behavior = behavioral_multiplier(candidate)
    final = fit * behavior * trap_mult
    if role_fit < 0.25:
        final *= 0.08
    elif role_fit < 0.40:
        final *= 0.35

    return ScoredCandidate(
        candidate_id=candidate["candidate_id"],
        score=final,
        candidate=candidate,
        components={
            "role_fit": role_fit,
            "semantic": semantic,
            "bm25": bm25,
            "skills_trust": skills,
            "experience_education": exp_edu,
            "behavioral": behavior,
            "trap_multiplier": trap_mult,
            "fit": fit,
        },
        trap_reasons=trap_reasons,
    )


def assign_display_scores(ranked: list[ScoredCandidate]) -> list[tuple[ScoredCandidate, float]]:
    """Map raw scores to monotonic display scores for CSV output."""
    if not ranked:
        return []
    n = len(ranked)
    raw = np.array([item.score for item in ranked], dtype=np.float64)
    if raw.max() - raw.min() < 1e-9:
        display = np.linspace(0.99, 0.20, n)
    else:
        scaled = (raw - raw.min()) / (raw.max() - raw.min())
        display = 0.20 + 0.79 * scaled
    for i in range(1, n):
        if display[i] >= display[i - 1]:
            display[i] = display[i - 1] - 0.0080
    display = np.maximum(display, 0.20)
    display = np.round(display, 4)
    return list(zip(ranked, display.tolist()))
