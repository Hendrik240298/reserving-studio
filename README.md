# Reserving Studio

Review a claims and premium triangle, adjust Chainladder and Bornhuetter–Ferguson assumptions, and select an ultimate method by underwriting year. The local workspace uses [Reserving Studio Dashboard 0.6.0](docs/dashboard-frontend.md) for the UI and the existing Studio calculation policy for the results.

## Preview

The workspace has five tabs: Data, Chainladder, Emergence, Bornhuetter–Ferguson, and Results. These captures use the bundled quarterly example.

![Data tab showing the incurred triangle](.github/images/data-tab.png)

![Chainladder tab showing link ratios, fitted LDFs, and tail settings](.github/images/chainladder-tab.png)

![Emergence tab showing cumulative development by origin year](.github/images/emergence-tab.png)

![Bornhuetter–Ferguson tab showing expected loss ratios](.github/images/bornhuetter-tab.png)

![Results tab showing selected ultimates and the finalization control](.github/images/results-tab.png)

## Get started

From the repository root with Python 3.12 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m source.app
```

Open <http://127.0.0.1:8050>. The app starts with the quarterly example. In **Results**, **Finalize & Continue** saves the applied assumptions to `sessions/quarterly-dashboard.yml`, prints a results preview, and stops the server. Restarting restores that session. This is a single-user, loopback workspace tested on example portfolios, not a production or hosted deployment.

To try the annual CLRD example with a separate session:

```bash
python -m source.app --config examples/config_clrd.yml --session sessions/clrd-dashboard.yml
```

Use `python -m source.app --help` for options, including `--port` and `--amount-unit`. Configure another portfolio with `--config` and `--session`; the launcher does not use `RESERVING_CONFIG` and does not modify the input YAML.

## Python workflows

- [Run calculations without a GUI](docs/headless-core.md) using the separately installable Core package.
- [Integrate with Python](docs/integration-contract.md) to prepare input, run the workspace, and receive a `FinalizePayload` with raw numeric results.
- See [Start with your own data](docs/start-with-your-data.md) for supported inputs, [Actuary quickstart](docs/actuary-quickstart.md) for the basic review flow, and [Testing](TESTING.md) to run the regression suites.

## Legacy GUI

The `legacy` branch keeps the previous GUI as its default. In a separate checkout (and virtual environment):

```bash
git fetch origin
git worktree add --detach ../reserving-studio-legacy origin/legacy
cd ../reserving-studio-legacy
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m source.app
```

For existing Python integrations, `source.app.launch_dashboard(...)`, `source.app.run_interactive_session(...)`, and the `examples/run_*_interactive.py` scripts still use the legacy renderer. The prior screenshots and workflow instructions are on the `legacy` branch. Use a new Dashboard session file rather than reusing a legacy one.
