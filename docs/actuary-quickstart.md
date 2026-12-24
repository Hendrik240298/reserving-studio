# Actuary Quickstart

Follow the [installation steps](../README.md#get-started) from the repository root, then start Studio:

```bash
python -m source.app
```

Open <http://127.0.0.1:8050>. The app loads chainladder's quarterly example claims and the repository's example premium from `data/quarterly_premium.csv`.

1. In **Data**, inspect incurred and premium on a cumulative or incremental basis.
2. In **Chainladder**, adjust link-ratio exclusions, the average and tail settings. Inspect the effect in **Emergence**.
3. In **Bornhuetter–Ferguson**, review expected loss ratios by UWY.
4. In **Results**, compare estimates, switch between absolute and relative views, and choose CL or BF by UWY. Click **Finalize & Continue** to save applied assumptions, print a numeric results preview and stop the server. Restarting restores `sessions/quarterly-dashboard.yml`.

Try a second example with different development ages and a separate session:

```bash
python -m source.app --config examples/config_clrd.yml --session sessions/clrd-dashboard.yml
```

Set `--port` if port 8050 is in use. For another portfolio, see [Start with your own data](start-with-your-data.md). For Python integration, see the [integration contract](integration-contract.md). The [legacy GUI](../README.md#legacy-gui) has a separate launcher and session files.
