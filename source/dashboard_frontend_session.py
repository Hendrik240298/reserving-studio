"""Studio session handoff over Dashboard's public link-ratio state."""

from __future__ import annotations

import json
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, replace
from threading import Lock

import pandas as pd
import reserving_studio_dashboard as rsd
from dash import Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate

from source.config_manager import ConfigManager
from source.interactive_session import (
    FinalizePayload, InteractiveSessionController, ParamsStoreSnapshot, ResultsStoreSnapshot, utc_now,
)
from source.reserving import Reserving
from source.services.reserving_service import ReservingService

FINALIZE = "studio-finalize"
STATUS = "studio-finalize-status"
REQUEST = "studio-finalize-request"
METHOD = {"CL": "chainladder", "BF": "bornhuetter_ferguson"}


def finalize_panel():
    return html.Div([
        dcc.Store(id=REQUEST),
        html.Button("Finalize & Continue", id=FINALIZE, className="da-primary-button",
                    n_clicks=0, disabled=True),
        html.P(id=STATUS, role="status"),
    ], className="da-card")


@dataclass(frozen=True)
class _FitSnapshot:
    settings: dict
    results: pd.DataFrame
    triangle: pd.DataFrame
    emergence: pd.DataFrame
    evidence: rsd.LinkRatioFit


def _draft_key(draft) -> str:
    if isinstance(draft, rsd.LinkRatioDraft):
        draft = {
            "drops": [[year, age] for year, age in draft.drops],
            "choices": dict(draft.choices),
            "tail_fit_ages": list(draft.tail_fit_ages),
            "attachment_age": draft.attachment_age,
            "apriori": dict(draft.apriori),
        }
    if not isinstance(draft, dict):
        raise ValueError("Invalid draft state")
    return json.dumps({
        "drops": [list(cell) for cell in draft["drops"]],
        "choices": dict(draft["choices"]),
        "tail_fit_ages": list(draft["tail_fit_ages"]),
        "attachment_age": draft["attachment_age"],
        "apriori": dict(draft["apriori"]),
    }, sort_keys=True, separators=(",", ":"))


class DashboardSession:
    def __init__(self, config: ConfigManager, controller: InteractiveSessionController):
        self.config = config
        self.controller = controller
        self._lock = Lock()
        self._snapshots: OrderedDict[str, _FitSnapshot] = OrderedDict()
        self._initial_key = ""

    def record(self, settings: dict, model: Reserving, evidence: rsd.LinkRatioFit,
               *, draft, initial: bool = False) -> rsd.LinkRatioFit:
        """Keep the server-owned result snapshot for one applied draft."""
        key = _draft_key(draft)
        snapshot = _FitSnapshot(
            deepcopy(settings), model.get_results().copy(),
            model.get_triangle_heatmap_data()["link_ratios"].copy(),
            model.get_emergence_pattern().copy(), evidence,
        )
        with self._lock:
            if initial:
                self._initial_key = key
            self._snapshots[key] = snapshot
            while len(self._snapshots) > 65:
                del self._snapshots[next(key for key in self._snapshots if key != self._initial_key)]
        return evidence

    def _finalize(self, state: dict) -> None:
        with self._lock:
            if self.controller.done_event.is_set():
                raise ValueError("This session has already ended.")
            if not isinstance(state, dict):
                raise ValueError("Invalid session state.")
            draft, applied = state.get("draft"), state.get("applied")
            revision = applied.get("revision") if isinstance(applied, dict) else None
            if (
                not isinstance(draft, dict) or not isinstance(applied, dict)
                or type(state.get("revision")) is not int or state["revision"] != revision
                or type(revision) is not int or revision < 0 or draft != applied.get("draft")
            ):
                raise ValueError("Pending or superseded fit; nothing was saved.")
            selection = state.get("selection", {})
            if not isinstance(selection, dict):
                raise ValueError("Invalid method selection.")
            snapshot = self._snapshots.get(_draft_key(draft))
            if snapshot is None:
                raise ValueError("Current fit is no longer available. Refit before finalizing.")
            results = snapshot.results.copy()
            by_origin = {str(origin)[:4]: origin for origin in results.index}
            if set(selection) - set(by_origin) or any(value not in METHOD for value in selection.values()):
                raise ValueError("Invalid method selection.")
            for year, method in selection.items():
                origin = by_origin[year]
                results.loc[origin, "selected_method"] = METHOD[method]
                results.loc[origin, "ultimate"] = results.loc[origin, method.lower() + "_ultimate"]
            selected = {year: str(results.loc[origin, "selected_method"]) for year, origin in by_origin.items()}
            settings = {**snapshot.settings, "selected_ultimate_by_uwy": selected}
            series = {
                "drop_store": settings.get("drops", []),
                "average": settings.get("average", "volume"),
                "tail_curve": settings.get("tail_curve", "weibull"),
                "tail_attachment_age": settings.get("tail_attachment_age"),
                "tail_projection_months": settings.get("tail_projection_months", 0),
                "tail_fit_period_selection": settings.get("tail_fit_period", []),
                "bf_apriori_by_uwy": settings.get("bf_apriori_by_uwy", {}),
                "selected_ultimate_by_uwy": selected,
            }
            now = utc_now()
            # Prepare the complete handoff before writing the persisted assumptions.
            payload = FinalizePayload(
                now, self.config.get_segment(),
                ParamsStoreSnapshot.from_store_dict({
                    **series, "request_id": revision, "source": "dashboard-toolkit",
                }),
                ResultsStoreSnapshot.from_store_dict({
                    **series, "figure_version": revision,
                    "emergence_figure": snapshot.evidence.emergence.figure,
                    "results_table_rows": ReservingService._build_results_table_rows(results),
                    "last_updated": now.isoformat(),
                }),
                results, emergence_df=snapshot.emergence, triangle_df=snapshot.triangle,
                run_metadata={"frontend": "dashboard-toolkit", "fit_revision": revision},
            )
            sync_version = self.config.save_session_with_version(settings)
            self.controller.finalize(replace(
                payload, params_store=replace(payload.params_store, sync_version=sync_version),
                results_store=replace(payload.results_store, sync_version=sync_version),
            ))

    def connect(self, app, editor: rsd.LinkRatioTriangle) -> None:
        """Attach one product-owned action to the public applied-state store."""
        state_id = editor.state_id
        app.clientside_callback(
            f"""function(state, status) {{
                const applied = state?.applied;
                return !state || !applied || state.revision !== applied.revision ||
                    JSON.stringify(state.draft) !== JSON.stringify(applied.draft) || !!status;
            }}""",
            Output(FINALIZE, "disabled"), Input(state_id, "data"), State(STATUS, "children"),
        )
        app.clientside_callback(
            f"""function(clicks, state) {{
                const applied = state?.applied;
                if (!clicks || !state || !applied || state.revision !== applied.revision ||
                    JSON.stringify(state.draft) !== JSON.stringify(applied.draft))
                    return window.dash_clientside.no_update;
                window.dash_clientside.set_props({json.dumps(FINALIZE)}, {{disabled: true}});
                return {{clicks, state}};
            }}""",
            Output(REQUEST, "data"), Input(FINALIZE, "n_clicks"), State(state_id, "data"),
            prevent_initial_call=True,
        )

        @app.callback(Output(STATUS, "children"), Input(REQUEST, "data"), prevent_initial_call=True)
        def finish(request):
            if not request:
                raise PreventUpdate
            try:
                self._finalize(request["state"])
            except (KeyError, TypeError, ValueError, OSError):
                app.logger.exception("Studio session handoff failed")
                return "Finalization refused; nothing was saved. Reload or restart to retry."
            return "Finalized. You can close this tab."
