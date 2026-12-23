# Reserving Studio Core 0.1.0

First standalone backend distribution. It contains the existing deterministic reserving calculations, triangle and input preparation, and the two explicit policies (`StudioReserving` / `Triangle` and `AgentReserving` / `AgentTriangle`). It does not include Dash, the Dashboard toolkit, the Studio frontend, the Agent harness, or a model provider.

Install the wheel from this release in a Python 3.10+ environment, for example:

```sh
python -m pip install reserving_studio_core-0.1.0-py3-none-any.whl
```

The policy split and regression contract are documented in [Headless Core](https://github.com/Hendrik240298/reserving-studio/blob/main/docs/headless-core.md). This release preserves both existing policies; it does not reconcile their differences.