"""Offline artifact generation: embeddings, BM25 index, metadata."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.constants import DEFAULT_ARTIFACTS_DIR, DEFAULT_JD_PATH, EMBED_DIM, EMBED_MODEL
from src.load_candidates import count_candidates, iter_candidates, load_job_description
from src.text_utils import build_candidate_text, tokenize


def embed_batches(model: SentenceTransformer, texts: list[str], batch_size: int) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype(np.float32)


def run_precompute(
    candidates_path: Path,
    artifacts_dir: Path,
    jd_path: Path,
    batch_size: int = 256,
    limit: int | None = None,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    jd_text = load_job_description(jd_path)

    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    total = count_candidates(candidates_path) if limit is None else min(limit, count_candidates(candidates_path))
    print(f"Processing {total} candidates")

    candidate_ids: list[str] = []
    tokenized_corpus: list[list[str]] = []
    text_buffer: list[str] = []
    embedding_path = artifacts_dir / "embeddings.npy"

    embeddings_mmap = np.lib.format.open_memmap(
        embedding_path,
        mode="w+",
        dtype=np.float32,
        shape=(total, EMBED_DIM),
    )

    write_index = 0
    for candidate in iter_candidates(candidates_path):
        if limit is not None and write_index >= limit:
            break
        cid = candidate["candidate_id"]
        text = build_candidate_text(candidate)
        candidate_ids.append(cid)
        tokenized_corpus.append(tokenize(text))
        text_buffer.append(text)

        if len(text_buffer) >= batch_size:
            vectors = embed_batches(model, text_buffer, batch_size)
            end = write_index + len(text_buffer)
            embeddings_mmap[write_index:end] = vectors
            write_index = end
            text_buffer.clear()
            print(f"Embedded {write_index} candidates...")

    if text_buffer:
        vectors = embed_batches(model, text_buffer, batch_size)
        end = write_index + len(text_buffer)
        embeddings_mmap[write_index:end] = vectors
        write_index = end

    embeddings_mmap.flush()
    del embeddings_mmap

    if write_index != total:
        raise RuntimeError(f"Expected {total} candidates, embedded {write_index}")

    print("Building BM25 index...")
    bm25 = BM25Okapi(tokenized_corpus)
    jd_tokens = tokenize(jd_text)
    jd_embedding = model.encode([jd_text], normalize_embeddings=True)[0].astype(np.float32)

    metadata = {
        "candidate_ids": candidate_ids,
        "embed_dim": EMBED_DIM,
        "embed_model": EMBED_MODEL,
        "num_candidates": write_index,
    }

    with open(artifacts_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(artifacts_dir / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "tokenized_corpus": tokenized_corpus, "jd_tokens": jd_tokens}, f)
    np.save(artifacts_dir / "jd_embedding.npy", jd_embedding)

    print(f"Done. Saved {write_index} candidates to {artifacts_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute ranking artifacts")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT.parent / "India_runs_data_and_ai_challenge" / "candidates.jsonl",
    )
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--jd", type=Path, default=DEFAULT_JD_PATH)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick tests")
    args = parser.parse_args()
    run_precompute(args.candidates, args.artifacts, args.jd, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
