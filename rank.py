#!/usr/bin/env python3
"""Rank top-100 candidates for the Redrob Senior AI Engineer JD."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.constants import DEFAULT_ARTIFACTS_DIR, DEFAULT_JD_PATH
from src.load_candidates import iter_candidates
from src.reasoning import generate_reasoning
from src.scoring import ScoredCandidate, assign_display_scores, score_candidate


def load_artifacts(artifacts_dir: Path) -> dict:
    metadata_path = artifacts_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing artifacts in {artifacts_dir}. Run: python scripts/precompute.py"
        )
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(artifacts_dir / "bm25.pkl", "rb") as f:
        bm25_data = pickle.load(f)
    embeddings = np.memmap(
        artifacts_dir / "embeddings.npy",
        dtype=np.float32,
        mode="r",
        shape=(metadata["num_candidates"], metadata["embed_dim"]),
    )
    jd_embedding = np.load(artifacts_dir / "jd_embedding.npy")
    id_to_index = {cid: idx for idx, cid in enumerate(metadata["candidate_ids"])}
    return {
        "metadata": metadata,
        "embeddings": embeddings,
        "jd_embedding": jd_embedding,
        "bm25": bm25_data["bm25"],
        "jd_tokens": bm25_data["jd_tokens"],
        "id_to_index": id_to_index,
    }


def rank_candidates(
    candidates_path: Path,
    artifacts_dir: Path,
    top_k: int = 100,
) -> list[tuple[ScoredCandidate, float]]:
    artifacts = load_artifacts(artifacts_dir)
    embeddings = artifacts["embeddings"]
    jd_embedding = artifacts["jd_embedding"]
    bm25 = artifacts["bm25"]
    jd_tokens = artifacts["jd_tokens"]
    id_to_index = artifacts["id_to_index"]

    all_bm25 = bm25.get_scores(jd_tokens)
    bm25_max = float(np.max(np.abs(all_bm25))) + 1e-6

    heap: list[tuple[float, str, ScoredCandidate]] = []

    for candidate in iter_candidates(candidates_path):
        cid = candidate["candidate_id"]
        idx = id_to_index.get(cid)
        if idx is None:
            continue

        semantic = float(np.dot(embeddings[idx], jd_embedding))
        bm25_norm = float(all_bm25[idx]) / bm25_max

        scored = score_candidate(candidate, semantic, bm25_norm)
        cid_num = int(scored.candidate_id.split("_")[1])
        entry = (-scored.score, -cid_num, scored)

        if len(heap) < top_k:
            heapq.heappush(heap, entry)
        elif entry < heap[0]:
            heapq.heapreplace(heap, entry)

    ranked = sorted((item[2] for item in heap), key=lambda x: (-x.score, x.candidate_id))
    return assign_display_scores(ranked)


def write_submission(rows: list[tuple[ScoredCandidate, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (scored, display_score) in enumerate(rows, start=1):
            reasoning = generate_reasoning(scored.candidate, scored.components)
            writer.writerow([scored.candidate_id, rank, f"{display_score:.4f}", reasoning])


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank candidates for Redrob hackathon")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT.parent / "India_runs_data_and_ai_challenge" / "candidates.jsonl",
    )
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--out", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()

    start = time.time()
    ranked = rank_candidates(args.candidates, args.artifacts, args.top_k)
    write_submission(ranked, args.out)
    elapsed = time.time() - start
    print(f"Wrote {len(ranked)} rows to {args.out} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
