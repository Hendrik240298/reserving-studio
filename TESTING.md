# Testing Guide

Use the [Studio environment](README.md#get-started) with Python 3.12+ and the pinned Dashboard release. Install Chromium for browser tests:

```bash
python -m pip install -r requirements.txt
python -m playwright install chromium --only-shell
```

## Run application tests

```bash
python -m pytest -q tests/unit tests/e2e
```

The suites use example/test data and temporary sessions. The unit suite includes exact raw result, emergence and triangle comparisons for baseline and changed quarterly assumptions. Browser tests cover the default module launcher and finalization, native controls, recalculation, stale-result handling, method selection, session restore and the annual CLRD example. The suite also exercises legacy browser compatibility.

For a focused browser run:

```bash
python -m pytest -q tests/e2e/test_dashboard_frontend_e2e.py
python -m pytest -q tests/e2e/test_dashboard_e2e.py
```

On failures involving the shared browser fixtures, inspect the screenshots or traces in `tests/artifacts/e2e/`:

```bash
python -m playwright show-trace tests/artifacts/e2e/<test_name>.zip
```

The default launcher subprocess also records `launcher.log` in its pytest temporary directory. If changing app plumbing or shared Python code, run the relevant unit and real-browser regressions before reporting results.

## Manual loopback checks

```bash
python -m source.app
python -m source.app --config examples/config_clrd.yml --session sessions/clrd-dashboard.yml
```

Run the commands one at a time (or give them different `--port` values). In **Results**, click **Finalize & Continue** and check for the finalized segment and numeric results preview. Relaunch with the same session file to confirm restore. See [the legacy launcher](README.md#legacy-gui) for the previous GUI and its examples.

Core installation contracts are separate from the application tests: they run against built artifacts in clean environments, not from an unqualified repository-root `pytest`. Follow the commands in [the Core distribution workflow](.github/workflows/core-release.yml).
