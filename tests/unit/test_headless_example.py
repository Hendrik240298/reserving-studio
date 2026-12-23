import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("policy", ["studio", "agent"])
def test_plain_script_calculates_selected_ultimates(tmp_path, policy):
    completed = subprocess.run(
        [sys.executable, str(ROOT / "examples/run_headless.py"), "--policy", policy],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, check=True,
    )
    assert f"Policy: {policy}" in completed.stdout
    assert "bf_ultimate" in completed.stdout
    assert "2025" in completed.stdout
    assert not list(tmp_path.iterdir())
