"""Basic tests for trap detection and ranking helpers."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import role_fit_score, trap_multiplier
from src.load_candidates import load_candidates


def test_keyword_stuffer_penalized():
    sample_path = ROOT.parent / "India_runs_data_and_ai_challenge" / "sample_candidates.json"
    candidates = {c["candidate_id"]: c for c in load_candidates(sample_path)}
    trap_cand = candidates["CAND_0000002"]
    good_cand = candidates["CAND_0000031"]

    trap_mult, _ = trap_multiplier(trap_cand)
    good_mult, _ = trap_multiplier(good_cand)

    assert trap_mult < 0.2
    assert good_mult >= 0.5
    assert role_fit_score(good_cand) > role_fit_score(trap_cand)
