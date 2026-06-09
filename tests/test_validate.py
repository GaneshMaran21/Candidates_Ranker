import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = ROOT.parent / "India_runs_data_and_ai_challenge" / "validate_submission.py"


def test_submission_validates():
    submission = ROOT / "submission.csv"
    if not submission.exists():
        return
    result = subprocess.run(
        [sys.executable, str(VALIDATOR), str(submission)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
