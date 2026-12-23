"""Studio session handoff for Dashboard 0.4.0's link-ratio stores.

This is the only module that knows the toolkit's private revision/store contract.
The toolkit still renders the editor, dispatches edits and rejects stale evidence.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, replace
from importlib.metadata import version
from threading import Lock
from uuid import uuid4

import pandas as pd
import reserving_studio_dashboard as rsd
from dash import Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate

from source.config_manager import ConfigManager
from source.interactive_session import (
    FinalizePayload, InteractiveSessionController, ParamsStoreSnapshot, ResultsStoreSnapshot, utc_now,
)
from source.reserving import Reserving
from source.services.reserving_service import ReservingService

PREFIX = "da-link-ratio-link-ratios--"
FINALIZE = "studio-finalize"
STATUS = "studio-finalize-status"
RECEIPT = "studio-fit-receipt"
REQUEST = "studio-finalize-request"
METHOD = {"CL": "chainladder", "BF": "bornhuetter_ferguson"}


def finalize_panel():
    return html.Div([
        dcc.Store(id=RECEIPT), dcc.Store(id=REQUEST),
        html.Button("Finalize & Continue", id=FINALIZE, className="da-primary-button",
                    n_clicks=0, disabled=True),
        html.P(id=STATUS, role="status"),
    ], className="da-card")


@dataclass(frozen=True)
class _FitSnapshot:
    revision: int
    draft: dict | None
    settings: dict
    results: pd.DataFrame
    triangle: pd.DataFrame
    emergence: pd.DataFrame
    evidence: rsd.LinkRatioFit


class DashboardSession:
    def __init__(self, config: ConfigManager, controller: InteractiveSessionController):
        if version("reserving-studio-dashboard") != "0.4.0":
            raise RuntimeError("The Studio session bridge requires Dashboard 0.4.0")
        self.config = config
        self.controller = controller
        self._lock = Lock()
        self._snapshots: OrderedDict[str, _FitSnapshot] = OrderedDict()
        self._initial = ""

    def record(self, settings: dict, model: Reserving, evidence: rsd.LinkRatioFit, *, initial=False):
        draft = None if initial else deepcopy(ctx.inputs[PREFIX + "draft.data"])
        revision = 0 if draft is None else draft["revision"]
        token = uuid4().hex
        figure = evidence.emergence.figure
        marked = replace(evidence, emergence=replace(evidence.emergence, figure={
            **figure, "layout": {**figure["layout"], "meta": {"studio_fit": token}},
        }))
        snapshot = _FitSnapshot(
            revision, draft, deepcopy(settings), model.get_results().copy(),
            model.get_triangle_heatmap_data()["link_ratios"].copy(),
            model.get_emergence_pattern().copy(), marked,
        )
        with self._lock:
            if initial:
                self._initial = token
            self._snapshots[token] = snapshot
            while len(self._snapshots) > 65:
                del self._snapshots[next(key for key in self._snapshots if key != self._initial)]
        return marked

    def _finalize(self, receipt: dict, selection: dict, draft: dict) -> None:
        with self._lock:
            if self.controller.done_event.is_set():
                raise ValueError("This session has already ended.")
            snapshot = self._snapshots.get(receipt["token"])
            if snapshot is None or snapshot.revision != receipt["revision"]:
                raise ValueError("Current fit is no longer available. Refit before finalizing.")
            if snapshot.draft != draft:
                raise ValueError("The fit does not match the current draft.")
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
                    **series, "request_id": snapshot.revision, "source": "dashboard-toolkit",
                }),
                ResultsStoreSnapshot.from_store_dict({
                    **series, "figure_version": snapshot.revision,
                    "emergence_figure": snapshot.evidence.emergence.figure,
                    "results_table_rows": ReservingService._build_results_table_rows(results),
                    "last_updated": now.isoformat(),
                }),
                results, emergence_df=snapshot.emergence, triangle_df=snapshot.triangle,
                run_metadata={"frontend": "dashboard-toolkit", "fit_revision": snapshot.revision},
            )
            sync_version = self.config.save_session_with_version(settings)
            self.controller.finalize(replace(
                payload, params_store=replace(payload.params_store, sync_version=sync_version),
                results_store=replace(payload.results_store, sync_version=sync_version),
            ))

    def connect(self, app, settings: dict) -> None:
        """Restore unsupported tail defaults and attach one product-owned action."""
        layout = app.layout

        def restored_layout():
            root = layout()
            components = list(_descendants(root))
            by_id = {node.id: node for node in components if isinstance(getattr(node, "id", None), str)}
            editor = by_id[PREFIX + "editor"]
            configuration = json.loads(getattr(editor, "data-link-ratio"))
            ages = [str(x) for x in settings.get("tail_fit_period", [])]
            attached = settings.get("tail_attachment_age")
            attachment = str(attached) if attached is not None else None
            configuration["initial"].update(tail_fit_ages=ages, attachment_age=attachment)
            with self._lock:
                self._snapshots[self._initial] = replace(
                    self._snapshots[self._initial], draft=deepcopy(configuration["initial"]),
                )
            setattr(editor, "data-link-ratio", json.dumps(configuration))
            by_id[PREFIX + "draft"].data = configuration["initial"]
            for node in components:
                edit = getattr(node, "data-edit", None)
                if edit in {"fit", "attach"}:
                    age = getattr(node, "data-age")
                    active = age in ages if edit == "fit" else age == attachment
                    setattr(node, "aria-pressed", str(active).lower())
                if hasattr(node, "data-fit-range") and ages:
                    button = node.children
                    if getattr(button, "data-edit", None) == "fit":
                        low, high = min(map(int, ages)), max(map(int, ages))
                        age = int(getattr(button, "data-age"))
                        setattr(node, "data-fit-range", str(low <= age <= high).lower())
            by_id[RECEIPT].data = {"token": self._initial, "revision": 0}
            return root

        app.layout = restored_layout
        editor_id = json.dumps(PREFIX + "editor")
        app.clientside_callback(
            f"""function(approved, response, status) {{
                const revision = window.daLinkRatio.revision({editor_id});
                const token = response?.figure?.layout?.meta?.studio_fit;
                if (!approved || !token || status || response.error || response.revision !== revision)
                    return window.dash_clientside.no_update;
                window.dash_clientside.set_props({json.dumps(FINALIZE)}, {{disabled: false}});
                return {{revision, token}};
            }}""",
            Output(RECEIPT, "data"), Input(PREFIX + "approved", "data"), State(PREFIX + "response", "data"),
            State(STATUS, "children"), prevent_initial_call=True,
        )
        app.clientside_callback(
            f"""function(draft, receipt, status) {{
                const revision = window.daLinkRatio?.revision({editor_id});
                return !receipt || receipt.revision !== draft?.revision || receipt.revision !== revision || !!status;
            }}""",
            Output(FINALIZE, "disabled"), Input(PREFIX + "draft", "data"),
            State(RECEIPT, "data"), State(STATUS, "children"),
        )
        app.clientside_callback(
            f"""function(clicks, receipt, selection) {{
                if (!clicks || receipt?.revision !== window.daLinkRatio.revision({editor_id}))
                    return window.dash_clientside.no_update;
                window.dash_clientside.set_props({json.dumps(FINALIZE)}, {{disabled: true}});
                return {{clicks, receipt, selection}};
            }}""",
            Output(REQUEST, "data"), Input(FINALIZE, "n_clicks"), State(RECEIPT, "data"),
            State(PREFIX + "presentation", "data"), prevent_initial_call=True,
        )

        @app.callback(Output(STATUS, "children"), Input(REQUEST, "data"),
                      State(PREFIX + "draft", "data"), prevent_initial_call=True)
        def finish(request, draft):
            if not request:
                raise PreventUpdate
            try:
                receipt = request["receipt"]
                if receipt["revision"] != draft["revision"]:
                    raise ValueError("Pending or superseded fit; nothing was saved.")
                self._finalize(receipt, request["selection"], draft)
            except (KeyError, TypeError, ValueError, OSError):
                app.logger.exception("Studio session handoff failed")
                return "Finalization refused; nothing was saved. Reload or restart to retry."
            return "Finalized. You can close this tab."


def _descendants(component):
    if not hasattr(component, "to_plotly_json"):
        return
    yield component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else (children,):
        yield from _descendants(child)
