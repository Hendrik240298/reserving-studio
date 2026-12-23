# Studio Dashboard workspace

This opt-in frontend uses the **Reserving Studio Dashboard 0.5.0** toolkit to review a configured portfolio. It opens the repository's quarterly example by default. The legacy `python -m source.app` and `python examples/run_quarterly_interactive.py` launchers are unchanged. This branch is not a GUI cutover.

## Run locally

Use Python 3.12 or newer. Install the candidate `reserving_studio_dashboard-0.5.0-py3-none-any.whl` built from the toolkit's publisher-hooks branch with `python -m pip wheel --no-deps --wheel-dir dist .` in a separate toolkit checkout. Then, from the Studio checkout with your chosen Python environment active:

```sh
python -m pip install -r requirements-dashboard.txt /path/to/reserving_studio_dashboard-0.5.0-py3-none-any.whl
python -m source.dashboard_frontend --session sessions/quarterly-dashboard.yml
```

Open `http://127.0.0.1:8050`. Use `--port` for a different loopback port. Data shows the incurred or premium triangle on either basis. Chainladder supports cell and UWY exclusions, average, tail curve and projection choices, and fit/attachment ages. The Emergence chart retains the legacy Chainladder-ultimate denominator. BF allows editing expected loss ratios by UWY. Results can switch basis and which estimate is selected by UWY without fitting again. Amounts use the sample's native units; relative Results are divided by positive premium.

**Finalize & Continue** saves the applied assumptions and selected methods, returns a `FinalizePayload` with the raw numeric frames to Python, and stops the local server. On restart, the given YAML file restores the finalized assumptions and refits the configured input. Unfinalized edits and presentation choices such as Results basis are not saved. Use a distinct session file per portfolio and valuation; the frontend refuses a saved session labeled for a different segment. Use distinct session paths for concurrent launcher processes. This is a single-user, single-process loopback tool, not a hosted service.

## Use another portfolio

Pass the same kind of input configuration as the legacy workflow, plus a separate Dashboard session file. For example, run the annual CLRD example:

```sh
python -m source.dashboard_frontend --config examples/config_clrd.yml --session sessions/clrd-dashboard.yml
```

Run from the Studio checkout. Relative input paths follow the existing Studio loader convention (relative to the project root). The launcher leaves the input configuration unchanged. `--amount-unit` labels the raw amounts without rescaling them. The workbench also accepts an already prepared Core triangle via `create_studio_app(triangle, config, ...)` or `run_studio_session(triangle, config, ...)`. Neither launch path requires a model provider.

## Implementation boundary

- `source/dashboard_frontend.py`: Studio owns data preparation, the `Dashboard`/`Page` definitions, and the adapter from `LinkRatioDraft` to native Studio assumptions. The toolkit owns analytical controls, triangle editing, chart and Results rendering, and rejecting stale evidence. Studio's existing `build_reserving(...)` is the numerical seam; the frontend supplies an in-memory settings source so fits never write YAML.
- `source/dashboard_frontend_session.py`: Studio owns persistence and Python handoff. It restores tail selections through `LinkRatioControls(initial_tail_fit_ages=..., initial_attachment_age=...)` and observes only the public `editor.state_id` store for the current draft, applied evidence/revision and method selection. Finalization checks that the applied revision and draft match the current state and uses a server-owned raw result snapshot keyed by the applied draft; failed, pending and superseded fits cannot replace it. Method selection uses the two precomputed indications. The server keeps a bounded in-memory snapshot cache; an evicted fit must be rerun before handoff.
- The frontend uses [Core](headless-core.md) for input loading, triangle construction, and the **Studio** calculation policy. `fit_studio` reuses the product's existing settings-to-fit mapping; the legacy UI is imported only by its own launcher. The frontend and legacy launcher retain the same raw results, including the combined changed scenario. Agent's policy is not used by either frontend.

## Verify

```sh
python -m playwright install chromium --only-shell
python -m pytest -q tests/unit tests/e2e
```

The quarterly tests compare raw results, emergence and fitted triangle data to the legacy numerical path before and after changed assumptions. Chromium tests cover native rendering, factor edits, isolated browser contexts, pending/superseded/failed fit handling, method selection, finalization and restart. The annual CLRD browser test also checks that the finalized raw results match the legacy numerical path and that the exclusion is restored after restart.

## Candidate integration (not the default pin)

This branch is a disposable integration candidate for the Dashboard 0.5.0 publisher state. It is not a GUI cutover.

## Before making this the default

1. Compare one approved representative snapshot with the legacy path using the same inputs and assumptions. Check raw results and displayed units/missing values, and measure click-to-mark versus click-to-current-fit before adding batching. Keep the older launcher as a fallback.
2. The disposable integration branch uses only the public 0.5.0 initial-fit and applied-state hooks. Keep the default product pinned to 0.4.0 until the candidate wheel and this integration are proven; then repeat the stale-result and finalization tests against the installed wheel.
3. Qualify the actual runtime. If the Python launcher runs on Windows, smoke-test installation, launch, file paths and session persistence there. If Windows is only a browser client, test the supported browser and layout; a separate Windows Python run is not a frontend release gate. A shared hosted service would be a separate deployment and session model, not an option on this loopback launcher.
