# Actuary Workflow Guide

Use [Start with your own data](start-with-your-data.md) to prepare inputs and [the integration contract](integration-contract.md) to hand results to another Python project.

## Start a session

- **Try the quarterly example:** run `python -m source.app` from the Studio checkout. It opens the local workspace with example claims and premium.
- **Load your own CSV or SQL inputs:** define the two sources under `workflow.input` in YAML, using `column_map` where names differ. Launch with `--config` and a distinct `--session` file.
- **Bring data prepared in Python:** initialize `ConfigManager`, `ClaimsCollection`, and `PremiumRepository`, build a `Triangle`, and pass it to `run_studio_session(triangle, config)`. See [the Python example](integration-contract.md#recommended-flow) for the full handoff.

Claims should resolve to `id`, `uw_year`, `period`, `paid`, and `outstanding`; premium should use one of the [supported schemas](config-practical-reference.md). Choose `quarterly` or `yearly` before fitting, because the aggregation affects the estimates. Keep each portfolio, valuation and scenario in its own session file.

## Review and finalize

1. Check the triangle shape, valuation and units in **Data**.
2. In **Chainladder**, exclude non-representative link ratios and review average, tail fit and attachment assumptions.
3. Check actual versus expected development in **Emergence**.
4. Review the expected loss ratio by UWY in **Bornhuetter–Ferguson**.
5. In **Results**, compare model outcomes, select CL or BF by UWY and validate IBNR and loss ratios against your expectations.
6. Click **Finalize & Continue** to save the applied assumptions and stop the server. In Python the call returns a `FinalizePayload` for downstream work.

## Keep the run reproducible

Finalization saves the applied average, tail curve and projection, drops, attachment and fit ages, BF priors, and selected methods. Restarting restores and refits these assumptions; display choices and unfinalized edits are not saved. The default quarterly run writes `sessions/quarterly-dashboard.yml` without changing the input YAML.

Keep the input extract and configuration, finalized assumptions file, numeric `finalized.results_df`, and method metadata from `finalized.params_store` together for reproducibility. Use the [legacy GUI](../README.md#legacy-gui) for its dedicated AvE workflow and keep its session file separate.
