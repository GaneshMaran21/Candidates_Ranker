# Stage 5 Interview Prep

## Architecture walkthrough (5 minutes)

1. **Problem framing** — JD asks for meaning, not keywords; dataset is adversarial.
2. **Offline vs online split** — `scripts/precompute.py` builds embeddings/BM25 once; `rank.py` must stay under 5 minutes with no network.
3. **Scoring pipeline** — trap multiplier → role fit → hybrid retrieval → skills trust → behavioral modifier.
4. **Top-k selection** — single-pass heap over 100K streamed candidates with memmapped dot products.
5. **Reasoning** — template filled only with verified profile facts and honest concerns.

## Member responsibilities

| Member | Owns | Be ready to explain |
|--------|------|---------------------|
| ML Engineer | `src/features.py`, `src/honeypot.py` | Why title/career coherence beats skill count; honeypot patterns |
| Data Engineer | `scripts/precompute.py`, `artifacts/` | Batch embedding on 8 GB RAM; memmap layout; BM25 index |
| Platform | `app/app.py`, README, metadata | HuggingFace Space setup; reproduce command; compute declarations |
| Reviewer | reasoning + validation | Stage 4 checks; why sample_submission.csv is a trap |

## Likely interview questions

**Why not use GPT-4 to rank each candidate?**
Production scale and hackathon compute rules forbid per-candidate API calls. We precompute dense+sparse retrieval features and apply interpretable scoring.

**How do you avoid honeypots in the top 10?**
Timeline/skill/salary inconsistency checks plus trap penalties for recycled and incoherent profiles.

**How did you validate without a leaderboard?**
Manual audit of top 10 titles, honeypot rate, validator script, and spot-checking reasoning against profiles.

**What would you improve with more time?**
Learned re-ranker on engineered features, cross-validation on proxy labels, richer company/tier priors, and faster JSON parsing with pre-materialized feature parquet.

## Demo script

```bash
python scripts/precompute.py --limit 50 --candidates ../India_runs_data_and_ai_challenge/sample_candidates.json
python rank.py --candidates ../India_runs_data_and_ai_challenge/sample_candidates.json --out submission.csv
python ../India_runs_data_and_ai_challenge/validate_submission.py submission.csv
streamlit run app/app.py
```
