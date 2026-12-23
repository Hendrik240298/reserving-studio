# Run in an installed environment. CORE_SDIST_ROOT points at an unpacked source archive.
from pathlib import Path
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("policy", ["studio", "agent"])
def test_documented_script_runs_without_studio_or_dashboard(tmp_path, policy):
    root = Path(os.environ["CORE_SDIST_ROOT"])
    assert (root / "examples/run_headless.py").is_file()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(root / "examples/run_headless.py"), "--policy", policy],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=90,
    )
    assert f"Policy: {policy}" in result.stdout
    assert "bf_ultimate" in result.stdout
    assert "2025" in result.stdout
    assert not list(tmp_path.iterdir())
