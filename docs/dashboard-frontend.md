# Quarterly Dashboard workspace

This opt-in frontend uses the **Reserving Studio Dashboard 0.4.0** toolkit to review the repository's quarterly example. The legacy `python -m source.app` and `python examples/run_quarterly_interactive.py` launchers are unchanged. This branch is not a GUI cutover.

## Run locally

Use Python 3.12 or newer. Download `reserving_studio_dashboard-0.4.0-py3-none-any.whl` from the standalone toolkit's v0.4.0 release, or build it from that tag with `python -m pip wheel --no-deps --wheel-dir dist .` in a separate toolkit checkout. Then, from the Studio checkout with your chosen Python environment active:

```sh
python -m pip install -r requirements-dashboard.txt /path/to/reserving_studio_dashboard-0.4.0-py3-none-any.whl
python -m source.dashboard_frontend --session sessions/quarterly-dashboard.yml
```

Open `http://127.0.0.1:8050`. Use `--port` for a different loopback port. Data shows the incurred or premium triangle on either basis. Chainladder supports cell and UWY exclusions, average, tail curve and projection choices, and fit/attachment ages. The Emergence chart retains the legacy Chainladder-ultimate denominator. BF allows editing expected loss ratios by UWY. Results can switch basis and which estimate is selected by UWY without fitting again. Amounts use the sample's native units; relative Results are divided by positive premium.

**Finalize & Continue** saves the applied assumptions and selected methods, returns a `FinalizePayload` with the raw numeric frames to `run_quarterly_session(...)`, and stops the local server. On restart, the given YAML file restores the finalized assumptions and refits the same quarterly sample. Unfinalized edits and presentation choices such as Results basis are not saved. Use distinct session paths for concurrent launcher processes; this is a single-user, single-process loopback tool, not a hosted service.

## Implementation boundary

- `source/dashboard_frontend.py`: Studio owns data preparation, the `Dashboard`/`Page` definitions, and the adapter from `LinkRatioDraft` to native Studio assumptions. The toolkit owns analytical controls, triangle editing, chart and Results rendering, and rejecting stale evidence. Studio's existing `build_reserving(...)` is the numerical seam; the frontend supplies an in-memory settings source so fits never write YAML.
- `source/dashboard_frontend_session.py`: Studio owns persistence and Python handoff. The v0.4.0 public API does not expose initial tail selections or a revision-aware approval event. The pinned bridge restores those initial selections and observes the toolkit's private draft/approved stores without modifying the toolkit. Finalization checks the browser's current revision and the matching server-owned snapshot; failed, pending and superseded fits cannot replace it. Method selection uses the two precomputed indications. The server keeps a bounded in-memory snapshot cache; an evicted fit must be rerun before handoff. Replace this bridge with supported toolkit hooks when available and run the same browser regressions before changing the pin.
- When the Core wheel is ready, replace the `fit_studio` adapter with the **Studio-policy** Core entry point and adapt its raw output to the same factors, emergence and per-UWY result inputs. Keep the existing assumptions mapping, persistence/approval checks and provider compositions in Studio. Run exact raw parity on the baseline and combined changed scenario before removing the old adapter; do not substitute the Agent calculation policy.

## Verify

```sh
python -m playwright install chromium --only-shell
python -m pytest -q tests/unit tests/e2e
```

The quarterly tests compare raw results, emergence and fitted triangle data to the legacy numerical path before and after changed assumptions. Chromium tests cover native rendering, factor edits, isolated browser contexts, pending/superseded/failed fit handling, method selection, finalization and restart. Windows, representative non-demo data, latency/batching benchmarks, additional legacy Data ratios, and legacy launcher replacement remain out of scope.
