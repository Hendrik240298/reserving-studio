# Studio Dashboard workspace

`python -m source.app` opens the Studio workspace built with the **Reserving Studio Dashboard 0.6.0** toolkit. It loads the repository's quarterly example by default; `python -m source.dashboard_frontend` remains an alias with the same options.

## Run locally

Use Python 3.12 or newer. `requirements.txt` installs the Reserving Studio Dashboard 0.6.0 wheel from the [v0.6.0 release](https://github.com/Hendrik240298/reserving-studio-dashboard/releases/tag/v0.6.0). From the Studio checkout with your virtual environment active:

```sh
python -m pip install -r requirements.txt
python -m source.app
```

Open `http://127.0.0.1:8050`. Use `--port` for a different loopback port. Data shows the incurred or premium triangle on either basis. Chainladder supports cell and UWY exclusions, average, tail curve and projection choices, and fit/attachment ages. The Emergence chart retains the legacy Chainladder-ultimate denominator. BF allows editing expected loss ratios by UWY. Results can switch basis and which estimate is selected by UWY without fitting again. Amounts use the sample's native units; relative Results are divided by positive premium.

Primary evidence uses the available viewport height: a page containing one chart expands its chart, and a longer table grows to fit and scrolls internally with its header kept in view. Short tables keep their natural height; mixed or stacked pages remain compact.

**Finalize & Continue** saves the applied assumptions and selected methods, returns a `FinalizePayload` with a raw numeric `results_df` to Python, and stops the local server. The quarterly example uses `sessions/quarterly-dashboard.yml` unless you pass `--session`. On restart, that YAML restores the finalized assumptions and refits the configured input. Unfinalized edits and presentation choices such as Results basis are not saved. Use a distinct session file per portfolio, valuation and launcher process; the frontend refuses a saved session labeled for a different segment. This is a single-user, single-process loopback tool, not a hosted service.

## Use another portfolio

Pass the same kind of input configuration as the legacy workflow, plus a separate Dashboard session file. For example, run the annual CLRD example:

```sh
python -m source.app --config examples/config_clrd.yml --session sessions/clrd-dashboard.yml
```

Run from the Studio checkout. Relative input paths follow the existing Studio loader convention (relative to the project root). The launcher does not use `RESERVING_CONFIG`; it takes an explicit `--config` with a distinct `--session` and leaves the input YAML unchanged. `--amount-unit` labels the raw amounts without rescaling them. The workbench also accepts an already prepared Core triangle via `create_studio_app(triangle, config, ...)` or `run_studio_session(triangle, config, ...)`. Neither launch path requires a model provider.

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

## Validation and legacy fallback

The quarterly and CLRD checks cover example portfolios, not production data, deployment or full legacy feature parity. The legacy GUI is still available on the [`legacy` branch](../README.md#legacy-gui) for workflows such as its dedicated AvE tab. Do not share session files between the two GUIs.

Before relying on the workspace for a production workflow, validate an approved representative snapshot, its raw results and displayed units, and the actual browser and Python environment you plan to use. Repeat the stale-result and finalization tests against the installed wheel when updating the toolkit.
