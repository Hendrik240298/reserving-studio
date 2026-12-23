# reserving-studio

## Preview

The Data tab shows claims and premium triangles. You can toggle between incremental and cumulative triangles. Each triangle can also be viewed in relation to another one, for example incurred in relation to premium.

<img src=".github/images/data-tab.png" alt="Data tab preview" width="100%" />

The Chainladder tab displays link ratios, loss development factors, and fitted projections. Different weighting schemes can be applied, and selected link ratios can be dropped. For tail estimation, you can choose different methods, set the fitting interval, and define the starting point.

<img src=".github/images/chainladder-tab.png" alt="Chainladder tab preview" width="100%" />

<img src=".github/images/bornhuetter-tab.png" alt="Bornhuetter tab preview" width="100%" />

<img src=".github/images/results-tab.png" alt="Results tab preview" width="100%" />

<img src=".github/images/ave-tab.png" alt="AvE tab preview" width="100%" />

# Get started

## Documentation (actuary-first)

- [Run calculations without the GUI](docs/headless-core.md)
- Complete own-data onboarding: `docs/start-with-your-data.md`
- Integration contract: `docs/integration-contract.md`
- Quickstart: `docs/actuary-quickstart.md`
- Workflow guide: `docs/actuary-workflow.md`
- Config reference: `docs/config-practical-reference.md`
- Practical notes: `docs/practical-notes.md`
- Sync details: `docs/cross-tab-sync.md`
- Documentation plan: `docs/documentation-plan.md`

## Documentation (technical)

- Workflow map: `docs/workflow-technical-map.md`
- Results-tab impact map: `docs/results-tab-change-impact-map.md`
- Architecture guide: `docs/technical-architecture.md`
- Data handling deep dive: `docs/data-handling-deep-dive.md`
- API reference: `docs/api-reference.md`
- Troubleshooting index: `docs/troubleshooting-index.md`
- Architecture diagrams: `docs/architecture-diagram.md`
- Docs changelog: `docs/docs-changelog.md`

## Install (uv)

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Activate environment

```bash
source .venv/bin/activate
```

## Run server (Dash)

```bash
uv run python -m source.app
```

Open http://127.0.0.1:8050

For the opt-in quarterly frontend built with the standalone Dashboard toolkit, see the
[Dashboard workspace setup](docs/dashboard-frontend.md). The launch command above remains the legacy launcher.

## Default input workflow

- The app startup uses the chainladder quarterly sample claims data and the local premium file at `data/quarterly_premium.csv`.
- Inputs are normalized through `source/claims_collection.py` and `source/premium_repository.py` before building the reserving triangle.
- This keeps one consistent ingestion path for sample data now, and allows later extension to CSV/SQL adapters.

## Scripted custom input workflow

- The workflow boundary can be either normalized dataframes or initialized domain objects.
- If your own project already has validated `ConfigManager`, `ClaimsCollection`, and `PremiumRepository` objects, treat those as the reserving workflow input and call `source.app.build_workflow_from_collections(...)`.
- If claims and premium repositories are not already configured, initialize them first in your script, then pass the resulting objects into the workflow.
- Use `source.app.build_workflow_from_dataframes(...)` only when your integration point is still raw dataframes.
- Start the GUI from script with `source.app.run_interactive_session(...)`.
- In the Results tab, click **Finalize & Continue** to hand control back to your script with finalized parameters and results payload.
- A ready-to-run quarterly example is available at `examples/run_quarterly_interactive.py`.
- A CLRD portfolio-level example is available at `examples/run_clrd_interactive.py`.
- A SQL-template example runner is available at `examples/run_sql_interactive.py`.
- These example runners now follow the explicit flow `DataFrame -> ClaimsCollection/PremiumRepository -> build_workflow_from_collections(...)`.
- Both examples now load their own YAML config (`examples/config_quarterly.yml` and `examples/config_clrd.yml`).
- Use `granularity: quarterly|yearly` in the example config to control how claims and premium data are aggregated.
- The CLRD example still filters to `LOB = comauto` by default (`workflow.clrd_lob` in config).
- SQL templates live in `examples/sql/` and are referenced from `examples/config_sql_template.yml`.
- SQL connection settings are defined in YAML (`driver`, `server`, `database`, `trusted_connection`).
- You can configure source-to-canonical column mapping in YAML via `workflow.input.claims.column_map` and `workflow.input.premium.column_map`.

Example object-driven flow:

```python
from source.app import build_workflow_from_collections, run_interactive_session
from source.claims_collection import ClaimsCollection
from source.config_manager import ConfigManager
from source.premium_repository import PremiumRepository


config = ConfigManager.from_yaml("config.yml")

# Either create these from your own repository layer...
claims = ClaimsCollection(claims_df, values_are_cumulative=False)
premium = PremiumRepository.from_dataframe(config, premium_df)

# ...or use already initialized objects from your other project.
reserving = build_workflow_from_collections(claims, premium, config=config)
finalized = run_interactive_session(reserving, config=config)
```

```bash
uv run python examples/run_quarterly_interactive.py
uv run python examples/run_clrd_interactive.py
uv run python examples/run_sql_interactive.py
```

The script blocks until you click **Finalize & Continue** in the Results tab, then resumes with a finalized payload (`params_store`, `results_store`, and numeric `results_df`) for downstream ETL/reporting.

## Run dashboard E2E tests

The E2E suite uses Playwright to open the Dash app in a real Chromium browser and verify key user flows deterministically (drop selection recalculation and BF apriori-driven results updates).

```bash
uv run python -m playwright install chromium
uv run python -m pytest tests/e2e -m e2e -q
```

## Optional: custom config path

```bash
RESERVING_CONFIG=config.yml uv run python -m source.app
```
