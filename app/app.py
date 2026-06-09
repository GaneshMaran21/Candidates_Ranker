"""Streamlit sandbox for HuggingFace Spaces."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rank import rank_candidates, write_submission

st.set_page_config(page_title="Redrob Ranker", layout="wide")
st.title("Redrob Intelligent Candidate Ranker")
st.caption("Hybrid retrieval + trap-aware ranking for the Senior AI Engineer JD")

uploaded = st.file_uploader("Upload candidates JSON or JSONL", type=["json", "jsonl"])
use_sample = st.checkbox("Use bundled sample (50 candidates)", value=uploaded is None)

if st.button("Run ranking", type="primary"):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        candidates_path = tmp_path / "candidates.jsonl"

        if uploaded is not None:
            content = uploaded.read()
            if uploaded.name.endswith(".json"):
                records = json.loads(content)
                with open(candidates_path, "w", encoding="utf-8") as f:
                    for record in records:
                        f.write(json.dumps(record) + "\n")
            else:
                candidates_path.write_bytes(content)
        elif use_sample:
            sample = ROOT.parent / "India_runs_data_and_ai_challenge" / "sample_candidates.json"
            records = json.loads(sample.read_text(encoding="utf-8"))
            with open(candidates_path, "w", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")
        else:
            st.error("Upload a candidate file or enable the bundled sample.")
            st.stop()

        out_path = tmp_path / "submission.csv"
        try:
            ranked = rank_candidates(candidates_path, ROOT / "artifacts", top_k=min(100, 50))
            write_submission(ranked, out_path)
            st.success(f"Ranked {len(ranked)} candidates.")
            st.dataframe(
                [
                    {
                        "rank": i + 1,
                        "candidate_id": row[0].candidate_id,
                        "score": row[1],
                        "title": row[0].candidate["profile"].get("current_title"),
                    }
                    for i, row in enumerate(ranked)
                ],
                use_container_width=True,
            )
            st.download_button(
                "Download submission.csv",
                data=out_path.read_text(encoding="utf-8"),
                file_name="submission.csv",
                mime="text/csv",
            )
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.info("Run `python scripts/precompute.py --limit 50` locally to create demo artifacts.")
