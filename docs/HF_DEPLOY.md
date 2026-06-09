# HuggingFace Spaces deployment

1. Create a new Space at https://huggingface.co/new-space
2. Choose **Streamlit** SDK
3. Upload or connect this repository
4. Set `app_file` to `app/app.py` in README metadata (see `README_HF.md`)
5. Ensure `artifacts/` is present (run `python scripts/precompute.py` first) or add a build step

## Files required in the Space

- `app/app.py`
- `rank.py`
- `src/`
- `artifacts/` (sample or full precompute)
- `requirements.txt`
- `data/job_description.txt`

## Local test before deploy

```bash
streamlit run app/app.py
```

Update `submission_metadata.yaml` with your real Space URL after deployment.
