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

Create a Render Blueprint from this repository and select the branch containing these files. Render reads `render.yaml` and starts one Gunicorn process. A single worker is intentional: Dashboard's result-context signer and snapshot cache are process-local.

The repository and host service must be connected once manually. Pushes update the deployment after that.
