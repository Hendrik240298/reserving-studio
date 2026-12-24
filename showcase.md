# Reserving Studio showcase

The showcase runs the real Chainladder editor and Dashboard frontend on the bundled synthetic quarterly example.

- Drop individual link ratios, change average/tail controls and fit ages on **Chainladder**.
- Change expected loss ratios on **Bornhuetter–Ferguson**.
- Inspect the updated ultimate selections and results on **Results** and **Emergence**.

It has no save, export or finalize action. It is a read-only, single-process demo and should only be used with synthetic data.

## Run locally

```sh
python -m pip install -r requirements-showcase.txt
python showcase_app.py
```

Open `http://127.0.0.1:8050`.

## Deploy on Render

Create a Render Blueprint from this repository or use the commands in `render.yaml` to configure an existing Web Service. Both the standard launcher and the hosted showcase use the same Studio GUI; only the local launcher offers session finalization. A single Gunicorn worker is intentional: Dashboard's result-context signer and snapshot cache are process-local.

For GitHub-connected services, **Settings → Auto-Deploy → On Commit** deploys pushes to the linked branch. To update manually, use **Deploys → Manual Deploy → Deploy latest commit**.
