# Reserving Studio Core

Use the `reserving-studio-core` wheel to build triangles and calculate reserves from ordinary Python without Dash, Dashboard or a Studio checkout. The Core source lives in the Studio repository; Agent installs the wheel and owns its CLI, candidate analysis and reports. The Studio application keeps its existing `source.*` imports.

## Build and run

Build from the Studio repository with Python 3.10 or later (verified on Python 3.14):

```sh
python -m pip install build
python -m pip install twine
python -m build --wheel
```

The `Core distribution` workflow builds the source archive and wheel on Python 3.10, 3.13 and 3.14, checks their contents, compares each package module with the exact source, runs the frozen calculation policies, and exercises the installed packages without a Studio checkout. Builds on pull requests and `main` are read-only. A `core-v*` tag runs the same checks and publishes the verified wheel and source archive in a GitHub Release.

In a separate virtual environment, install the resulting local wheel. Copy only [`examples/run_headless.py`](../examples/run_headless.py) to your working directory, then run:

```sh
python -m pip install /path/to/reserving_studio_core-0.1.0-py3-none-any.whl
python run_headless.py --policy studio
python run_headless.py --policy agent
```

The script builds a synthetic cumulative annual triangle and prints the Chainladder, Bornhuetter–Ferguson and selected ultimate by origin. It needs no config file, credentials, GUI or server. The optional `sql` extra adds `pyodbc` for existing SQL input adapters; it does not install a database driver or configure a connection.

## Use the classes

- Use `Triangle` with `StudioReserving` to retain the Studio calculation behavior, including the Studio tail correction, preview and actual-versus-expected accessors.
- Use `AgentTriangle` with `AgentReserving` to retain Agent behavior, including its monotone tail correction by default, stable Weibull fit, and existing averaging/curve aliases.
- For a canonical dataframe with `uw_year`, `period`, `incurred`, `paid`, `outstanding` and `Premium_selected`, construct the triangle directly and specify whether the values are cumulative. Alternatively, normalize claims and premium separately with `ClaimsCollection` and `PremiumRepository`, then call `Triangle.from_claims(...)` (or `AgentTriangle.from_claims(...)`). `ConfigManager` and `load_inputs_from_config` provide the existing YAML/CSV/SQL ingestion path, including legacy config/session conventions. A packaged synthetic premium CSV preserves the legacy quarterly sample fallback; pass explicit premiums for your own data.
- On the reserving object, call `set_development(...)`, `set_tail(...)`, `set_bornhuetter_ferguson(...)`, then `reserve()` and `get_results()`. The returned dataframe uses raw values; the classes do not select or approve a new booked basis on your behalf.

## Numerical regression contract

The two policies are deliberately separate. The frozen quarterly case uses the synthetic Agent example at `9425dbe`, summed by underwriting year and valuation date, with the cumulative input flag set. Premium is the identical quarterly CSV from both repositories. The 27 `(origin, age in months)` exclusions are frozen from Agent's drop review with candidate limit 5 (which retains high-priority candidates beyond the limit). For each policy, tests check the raw per-origin results and the incurred LDF and CDF vectors in both the no-drop and fixed-exclusion scenarios. Studio's snapshot was taken before extraction at `513f636d`; the Agent snapshot also matches its granular input within the test tolerance.

The original policies differed by more than 0.01 for 11 of 12 selected ultimates in both scenarios: maximum absolute differences were 376.99 without drops and 217.27 with the same exclusions. This is synthetic regression evidence, not a conclusion about which policy is more appropriate. Do not treat either as a drop-in numerical replacement for the other.

## Distribution

The package version is independent of an application release. A release attaches the tested wheel and source archive to a versioned tag; the exact downloaded artifacts must pass the clean-install checks before a consumer adopts them. `reserving-studio-core` is not yet published to a package index.
