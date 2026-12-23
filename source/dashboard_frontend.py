"""Quarterly Studio workspace composed from the standalone Dashboard toolkit."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from typing import SupportsFloat, cast

import pandas as pd
import reserving_studio_dashboard as rsd
import yaml
from werkzeug.serving import make_server

from source.app import build_reserving
from source.claims_collection import ClaimsCollection
from source.config_manager import ConfigManager
from source.dashboard_frontend_session import DashboardSession, METHOD, finalize_panel
from source.input_loader import load_inputs_from_config
from source.interactive_session import FinalizePayload, InteractiveSessionController
from source.premium_repository import PremiumRepository
from source.reserving import Reserving
from source.triangle import Triangle

REPO_ROOT = Path(__file__).resolve().parents[1]

AVERAGES = {"Volume": "volume", "Simple": "simple"}
CURVES = {"Weibull": "weibull", "Exponential": "exponential", "Inverse power": "inverse_power"}


def load_quarterly(session_path: Path) -> tuple[Triangle, ConfigManager]:
    with (REPO_ROOT / "examples/config_quarterly.yml").open() as stream:
        settings = yaml.safe_load(stream)
    settings["session"] = {"path": str(session_path)}
    config = ConfigManager(settings)
    claims_df, premium_df = load_inputs_from_config(config, repo_root=REPO_ROOT)
    claims = ClaimsCollection(
        claims_df, values_are_cumulative=bool(claims_df.attrs.get("values_are_cumulative", False)),
    )
    return Triangle.from_claims(claims, PremiumRepository.from_dataframe(config, premium_df)), config


@dataclass(frozen=True)
class _FitConfig:
    granularity: str
    settings: dict

    def load_session(self) -> dict:
        return self.settings

    def get_granularity(self) -> str:
        return self.granularity


def fit_studio(triangle: Triangle, granularity: str, settings: dict) -> Reserving:
    """Use exactly the legacy startup policy with isolated, in-memory assumptions."""
    # build_reserving currently annotates ConfigManager rather than its two-method seam.
    return build_reserving(triangle, _FitConfig(granularity, settings))  # type: ignore[arg-type]


def _number(value: object) -> float | None:
    if pd.isna(value):
        return None
    result = float(cast(SupportsFloat, value))
    return result if math.isfinite(result) else None


def _age(label: object) -> int:
    return int(str(label).split('-', 1)[0])


def _triangle(frame: pd.DataFrame, key: str, title: str, *, ratios: bool = False) -> rsd.TableSurface:
    ages = [_age(label) for label in frame.columns]
    columns = [rsd.TableColumn("uwy", "UWY")] + [
        rsd.TableColumn(str(age), f"{label} months", "number" if ratios else "amount")
        for age, label in zip(ages, frame.columns, strict=True)
    ]
    rows = [
        {"uwy": str(year)[:4], **{str(age): _number(value) for age, value in zip(ages, row, strict=True)}}
        for year, row in frame.iterrows()
    ]
    unavailable = tuple(
        (row["uwy"], str(age))
        for row in rows
        for i, age in enumerate(ages)
        if row[str(age)] is None and any(row[str(later)] is not None for later in ages[i + 1:])
    )
    return rsd.triangle(
        rsd.DataTable(key, title, columns, rows), number_decimals=3 if ratios else None,
        amount_unit="sample units" if not ratios else "", unavailable_cells=unavailable,
    )


def _data_view(triangle: Triangle) -> rsd.View:
    source = triangle.get_triangle()
    tables = {
        (measure, basis): _triangle(
            src[field].to_frame(), "observations", f"{measure} · {basis}",
        )
        for basis, src in (("Cumulative", source), ("Incremental", source.cum_to_incr()))
        for measure, field in (("Incurred", "incurred"), ("Premium", "Premium_selected"))
    }

    def provide(choices: dict, _context: dict) -> rsd.ViewResult:
        return rsd.ViewResult([tables[choices["measure"], choices["basis"]]])

    return rsd.View("data-view", "Observations", provide, controls=[
        rsd.Choice("measure", "Measure", ("Incurred", "Premium"), "Incurred"),
        rsd.Choice("basis", "Basis", ("Cumulative", "Incremental"), "Cumulative", presentation="segmented"),
    ])


def _results(frame: pd.DataFrame) -> tuple[rsd.DataTable, rsd.DataTable, dict]:
    fields = {"incurred": "Incurred", "cl_ultimate": "CL ultimate", "bf_ultimate": "BF ultimate",
              "ultimate": "Selected ultimate", "reserve": "Selected IBNR"}
    common = [rsd.TableColumn("uwy", "UWY"), rsd.TableColumn("method", "Selected method"),
              rsd.TableColumn("premium", "Premium · sample units", "amount")]
    absolute, relative, alternatives = [], [], {}
    for origin, record in frame.iterrows():
        year = str(origin)[:4]
        premium, incurred = float(record["Premium"]), float(record["incurred"])
        method = "BF" if record["selected_method"] == METHOD["BF"] else "CL"
        base = {"uwy": year, "method": method, "premium": _number(premium)}

        def ratio(amount: float) -> float | None:
            return _number(amount / premium) if premium > 0 else None

        alternatives[year] = {}
        for label, key in (("CL", "cl_ultimate"), ("BF", "bf_ultimate")):
            ultimate = float(record[key])
            reserve = ultimate - incurred
            alternatives[year][label] = {
                "ultimate": _number(ultimate), "reserve": _number(reserve),
                "share_ultimate": ratio(ultimate), "share_reserve": ratio(reserve),
            }
        selected = alternatives[year][method]
        absolute.append({**base, **{key: _number(record[key]) for key in fields if key in record},
                         "reserve": selected["reserve"]})
        relative.append({**base, **{f"share_{key}": ratio(float(record[key])) for key in fields if key in record},
                         "share_reserve": selected["share_reserve"]})
    abs_columns = common + [rsd.TableColumn(k, f"{v} · sample units", "amount") for k, v in fields.items()]
    rel_columns = common + [rsd.TableColumn(f"share_{k}", f"{v} / premium", "percent") for k, v in fields.items()]
    return (rsd.DataTable("reserves", "Reserving results", abs_columns, absolute),
            rsd.DataTable("relative-reserves", "Results as share of premium", rel_columns, relative), alternatives)


def _emergence(frame: pd.DataFrame) -> rsd.PlotlyFigure:
    def trace(name: str, series: pd.Series) -> dict:
        return {"type": "scatter", "mode": "lines", "name": name,
                "x": list(map(int, series.index)), "y": [_number(value) for value in series]}

    traces = [trace(str(origin)[:4], row) for origin, row in frame["Actual"].iterrows()]
    traces.append({**trace("Expected", frame["Expected"].iloc[0]), "line": {"dash": "dash"}})
    return rsd.PlotlyFigure("expected-emergence", "Incurred emergence", {
        "data": traces, "layout": {"xaxis": {"title": "Development (months)"},
                                     "yaxis": {"title": "Share of ultimate", "tickformat": ".0%"}},
    })


def _evidence(reserving: Reserving, observed_ages: list[int]) -> rsd.LinkRatioFit:
    if reserving.result is None:
        raise ValueError("Dashboard evidence requires a completed Studio fit")
    fitted = reserving.get_triangle_heatmap_data()["link_ratios"].loc[["LDF", "Tail"]].copy()
    fitted.columns = [_age(col) for col in fitted.columns]
    projected = [age for age in fitted if age > observed_ages[-1] and fitted[age].notna().any()]
    columns = [rsd.TableColumn(str(age), f"{age} months", "number") for age in projected]
    values = fitted.reindex(columns=observed_ages + projected)
    absolute, relative, alternatives = _results(reserving.get_results())
    multiplier = _number(reserving.result.named_steps.tail.tail_.iloc[0, 0])
    return rsd.LinkRatioFit(
        {label: tuple(map(_number, row)) for label, row in values.iterrows()}, multiplier,
        _emergence(reserving.get_emergence_pattern()), absolute, columns, relative, alternatives,
    )


def _choice(key: str, label: str, options: dict, value: str | int) -> rsd.Choice:
    default = next(name for name, mapped in options.items() if mapped == value)
    return rsd.Choice(key, label, tuple(options), default)


def create_quarterly_app(session_path: Path, *, controller: InteractiveSessionController | None = None):
    triangle, config = load_quarterly(session_path)
    session = DashboardSession(config, controller or InteractiveSessionController())
    settings = config.load_session()
    granularity = config.get_granularity()
    observed = triangle.get_triangle()["incurred"].link_ratio.to_frame()
    ages = [_age(col) for col in observed]
    surface = _triangle(observed, "link-ratios", "Observed link ratios", ratios=True)
    editable = [(row["uwy"], col.key) for row in surface.table.rows
                for col in surface.table.columns[1:] if row[col.key] is not None]
    baseline = fit_studio(triangle, granularity, settings)
    years = [str(year)[:4] for year in baseline.get_results().index]
    saved_priors = settings.get("bf_apriori_by_uwy", {})
    saved_projection = int(settings.get("tail_projection_months", 0))
    projected = {f"{m} months": m for m in sorted({0, 12, 24, 36, 60, saved_projection})}
    controls = rsd.LinkRatioControls([
        _choice("average", "Average", AVERAGES, settings.get("average", "volume")),
        _choice("curve", "Tail curve", CURVES, settings.get("tail_curve", "weibull")),
        _choice("projection", "Tail projection", projected, saved_projection),
    ], [str(age) for age in ages], {year: float(saved_priors.get(year, 0.6)) for year in years})

    def refit(draft: rsd.LinkRatioDraft) -> rsd.LinkRatioFit:
        updated = {
            "drops": [[year, int(age)] for year, age in draft.drops],
            "average": AVERAGES[draft.choices["average"]],
            "tail_curve": CURVES[draft.choices["curve"]],
            "tail_projection_months": projected[draft.choices["projection"]],
            "tail_attachment_age": int(draft.attachment_age) if draft.attachment_age else None,
            "tail_fit_period": list(map(int, draft.tail_fit_ages)),
            "bf_apriori_by_uwy": dict(draft.apriori),
            "selected_ultimate_by_uwy": settings.get("selected_ultimate_by_uwy", {}),
        }
        model = fit_studio(triangle, granularity, updated)
        return session.record(updated, model, _evidence(model, ages))

    editor = rsd.LinkRatioTriangle(
        surface, editable, session.record(settings, baseline, _evidence(baseline, ages), initial=True), refit,
        initial_drops=[(str(year), str(age)) for year, age in settings.get("drops", [])],
        controls=controls, separate_emergence=True,
    )
    app = rsd.create_app(rsd.Dashboard("Reserving Studio", "Quarterly example", [
        rsd.Page("data", "Data", [_data_view(triangle)]),
        rsd.Page("chainladder", "Chainladder", [editor]),
        rsd.Page("emergence", "Emergence", [editor.emergence_block()]),
        rsd.Page("bf", "Bornhuetter–Ferguson", [editor.apriori_block()]),
        rsd.Page("results", "Results", [editor.results_block()]),
    ], valuation=str(triangle.get_triangle().valuation_date.date())), page_panels={"results": finalize_panel()})
    session.connect(app, settings)
    return app


def run_quarterly_session(session_path: Path, *, port: int = 8050) -> FinalizePayload:
    """Serve locally until Studio hands the current, finalized snapshot to Python."""
    controller = InteractiveSessionController()
    app = create_quarterly_app(session_path, controller=controller)
    with make_server("127.0.0.1", port, app.server, threaded=True) as server:
        server.daemon_threads = False  # Let the final callback response finish before closing.
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            print(f"Dashboard running at http://127.0.0.1:{server.server_port}", flush=True)
            controller.done_event.wait()
        finally:
            server.shutdown()
            thread.join()
    assert controller.finalized_payload is not None
    return controller.finalized_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--session", type=Path, default=Path("sessions/quarterly-dashboard.yml"))
    args = parser.parse_args()
    finalized = run_quarterly_session(args.session, port=args.port)
    print(f"Finalized {finalized.segment}, fit revision {finalized.params_store.request_id}.")
    print(finalized.results_df.head())


if __name__ == "__main__":
    main()
