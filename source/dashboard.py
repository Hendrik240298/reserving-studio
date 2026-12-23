import json
import logging
import time
from pathlib import Path
from typing import Optional, List, Tuple, TYPE_CHECKING

import pandas as pd
from source.config_manager import ConfigManager
from source.presentation import (
    build_heatmap_core,
    build_heatmap_core_cache_key,
    plot_ave_by_origin,
    plot_ave_by_valuation,
    plot_data_triangle_table,
    plot_emergence,
    plot_triangle_heatmap_clean,
)
from source.interactive_session import (
    FinalizePayload,
    ParamsStoreSnapshot,
    ResultsStoreSnapshot,
    utc_now,
)
from source.reserving import Reserving
from source.services import (
    BackgroundRecalcService,
    CacheService,
    ParamsService,
    ReservingService,
    SessionSyncService,
)

if TYPE_CHECKING:
    from source.interactive_session import InteractiveSessionController
from dash import (
    Dash,
    dcc,
    html,
    Input,
    Output,
    State,
    callback_context,
    clientside_callback,
    no_update,
    dash_table,
)


_LIVE_RESULTS_BY_SEGMENT: dict[str, dict] = {}
_LIVE_SESSION_STATE_BY_SEGMENT: dict[str, dict] = {}

FONT_FAMILY = '"Manrope", "Segoe UI", "Helvetica Neue", Arial, sans-serif'
FIGURE_FONT_SIZE = 12
FIGURE_TITLE_FONT_SIZE = 16
TABLE_HEADER_FONT_SIZE = 13
TABLE_CELL_FONT_SIZE = 12
HEATMAP_TEXT_FONT_SIZE = 10
ALERT_ANNOTATION_FONT_SIZE = 14
COLOR_BG = "#f7f8fa"
COLOR_SURFACE = "#ffffff"
COLOR_BORDER = "#e3e7ee"
COLOR_TEXT = "#1f2a37"
COLOR_MUTED = "#5b6b7b"
COLOR_ACCENT = "#2b6cb0"
COLOR_ACCENT_SOFT = "#e8f1fb"
SHADOW_SOFT = "0 8px 24px rgba(15, 23, 42, 0.06)"
RADIUS_LG = "14px"
RADIUS_MD = "10px"
SIDEBAR_EXPANDED_WIDTH = "240px"
SIDEBAR_COLLAPSED_WIDTH = "0px"


class Dashboard:
    def __init__(
        self,
        reserving: Reserving,
        config: Optional[ConfigManager] = None,
        controller: "InteractiveSessionController | None" = None,
    ):
        """
        Initialize Dashboard with reserving results and configuration.

        Args:
            reserving: Reserving object for the triangle
            config: ConfigManager with paths and settings
        """
        self._reserving = reserving
        self._config = config
        self._controller = controller
        assets_folder = Path(__file__).resolve().parent.parent / "assets"
        self.app = Dash(
            __name__,
            assets_folder=str(assets_folder),
            suppress_callback_exceptions=True,
            external_stylesheets=[
                "https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&display=swap",
            ],
        )
        self._default_average = "volume"
        self._default_tail_curve = "weibull"
        self._default_tail_projection_months = 0
        self._default_drop_text = ""
        self._default_drop_store: List[List[str | int]] = []
        self._default_tail_attachment_age: Optional[int] = None
        self._default_tail_fit_period_selection: List[int] = []
        self._default_bf_apriori = 0.6
        self._default_bf_apriori_rows: List[dict[str, object]] = []
        self._default_selected_ultimate_by_uwy: dict[str, str] = {}
        self._granularity = (
            self._config.get_granularity() if self._config is not None else "quarterly"
        )
        self._payload_cache: dict[str, dict] = {}
        self._triangle_figure_cache: dict[str, dict] = {}
        self._emergence_figure_cache: dict[str, dict] = {}
        self._ave_payload_cache: dict[str, dict] = {}
        self._heatmap_core_cache: dict[str, dict] = {}
        self._cache_max_entries = 32
        self._recalc_request_seq = 0
        self._cache_service = CacheService(max_entries=self._cache_max_entries)
        self._params_service = ParamsService(
            default_average=self._default_average,
            default_tail_curve=self._default_tail_curve,
            default_tail_projection_months=self._default_tail_projection_months,
            default_bf_apriori=self._default_bf_apriori,
            get_uwy_labels=self._get_uwy_labels,
            load_session=self._load_latest_session_payload,
            get_sync_version=(
                self._config.get_sync_version if self._config is not None else None
            ),
        )

        self._load_session_defaults()

        # Extract data from domain objects
        self._extract_data()

        self._reserving_service = ReservingService(
            reserving=self._reserving,
            params_service=self._params_service,
            cache_service=self._cache_service,
            default_average=self._default_average,
            default_tail_curve=self._default_tail_curve,
            default_bf_apriori=self._default_bf_apriori,
            fallback_months_per_dev=self._tail_projection_step_months(),
            segment_key_provider=self._get_segment_key,
            extract_data=self._extract_data,
            get_triangle=lambda: self.triangle,
            get_emergence=lambda: self.emergence_pattern,
            get_ave=lambda selected_by_uwy=None: self._reserving.get_ave_triangle(
                selected_ultimate_by_uwy=selected_by_uwy
            ),
            get_results=lambda: self.results,
            build_triangle_figure=lambda triangle_data,
            title,
            attachment,
            fit_selection: (
                self._build_triangle_figure_dict(
                    triangle_data,
                    title,
                    attachment,
                    fit_selection,
                )
            ),
            build_emergence_figure=lambda emergence_data, title: plot_emergence(
                emergence_pattern=emergence_data,
                title=title,
                font_family=FONT_FAMILY,
                figure_font_size=FIGURE_FONT_SIZE,
                figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
                alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
                color_text=COLOR_TEXT,
                color_surface=COLOR_SURFACE,
                color_border=COLOR_BORDER,
            ).to_dict(),
            payload_cache=self._payload_cache,
            triangle_cache=self._triangle_figure_cache,
            emergence_cache=self._emergence_figure_cache,
            ave_cache=self._ave_payload_cache,
        )
        self._session_sync_service = SessionSyncService(
            config=self._config,
            segment_key_provider=self._get_segment_key,
            live_results_store=_LIVE_RESULTS_BY_SEGMENT,
            live_session_store=_LIVE_SESSION_STATE_BY_SEGMENT,
        )
        self._background_recalc_service = BackgroundRecalcService(
            worker=self._run_background_recalculation
        )

        self._register_callbacks()
        logging.info("Dashboard initialized successfully")

    def _build_triangle_figure_dict(
        self,
        triangle_data: Optional[pd.DataFrame],
        title: str,
        tail_attachment_age: Optional[int],
        tail_fit_period_selection: Optional[List[int]],
    ) -> dict:
        if triangle_data is None:
            triangle_data = self.triangle
        return self._build_triangle_figure_from_snapshot(
            triangle_data=triangle_data,
            incurred_data=self.incurred,
            premium_data=self.premium,
            reserving=self._reserving,
            title=title,
            tail_attachment_age=tail_attachment_age,
            tail_fit_period_selection=tail_fit_period_selection,
            use_cache=True,
        )

    def _build_triangle_figure_from_snapshot(
        self,
        *,
        triangle_data: Optional[pd.DataFrame],
        incurred_data: Optional[pd.DataFrame],
        premium_data: Optional[pd.DataFrame],
        reserving: Reserving,
        title: str,
        tail_attachment_age: Optional[int],
        tail_fit_period_selection: Optional[List[int]],
        use_cache: bool,
    ) -> dict:
        core_payload = None
        if use_cache and triangle_data is not None:
            core_cache_key = build_heatmap_core_cache_key(
                segment_key=self._get_segment_key(),
                triangle_data=triangle_data,
                incurred_data=incurred_data,
                premium_data=premium_data,
            )
            core_payload = self._cache_service.get(
                self._heatmap_core_cache,
                core_cache_key,
                copy_mode="none",
                label="Heatmap core",
            )
            if core_payload is None:
                core_payload = build_heatmap_core(
                    triangle_data=triangle_data,
                    incurred_data=incurred_data,
                    premium_data=premium_data,
                    reserving=reserving,
                )
                self._cache_service.set(
                    self._heatmap_core_cache,
                    core_cache_key,
                    core_payload,
                    copy_mode="none",
                    label="Heatmap core",
                )

        figure, _ = plot_triangle_heatmap_clean(
            triangle_data=triangle_data,
            incurred_data=incurred_data,
            premium_data=premium_data,
            reserving=reserving,
            title=title,
            tail_attachment_age=tail_attachment_age,
            tail_fit_period_selection=tail_fit_period_selection,
            parse_dev_label=self._params_service.parse_dev_label,
            derive_tail_fit_period=self._params_service.derive_tail_fit_period,
            core_payload=core_payload,
            font_family=FONT_FAMILY,
            figure_font_size=FIGURE_FONT_SIZE,
            figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
            heatmap_text_font_size=HEATMAP_TEXT_FONT_SIZE,
            color_text=COLOR_TEXT,
            color_surface=COLOR_SURFACE,
            color_border=COLOR_BORDER,
        )
        return figure.to_dict()

    def _build_triangle_preview_payload(
        self,
        *,
        triangle_data: Optional[pd.DataFrame],
        incurred_data: Optional[pd.DataFrame],
        premium_data: Optional[pd.DataFrame],
        reserving: Reserving,
        request_id: int,
    ) -> dict:
        if triangle_data is None:
            triangle_data = self.triangle
        core_payload = build_heatmap_core(
            triangle_data=triangle_data,
            incurred_data=incurred_data,
            premium_data=premium_data,
            reserving=reserving,
        )
        return {
            "request_id": request_id,
            "z_data": core_payload["z_data"].tolist(),
            "text_values": core_payload["text_values"].tolist(),
        }

    def _load_latest_session_payload(self) -> dict:
        segment_key = self._get_segment_key()
        live_state = _LIVE_SESSION_STATE_BY_SEGMENT.get(segment_key)
        if isinstance(live_state, dict):
            session_payload = live_state.get("session_payload")
            if isinstance(session_payload, dict):
                return session_payload.copy()
        if self._config is None:
            return {}
        return self._config.load_session()

    def _normalize_request_context(self, params: dict) -> dict:
        drop_store = params.get("drop_store") or []
        average = params.get("average") or self._default_average
        tail_attachment_age = params.get("tail_attachment_age")
        tail_projection_months = self._normalize_tail_projection_months_for_ui(
            params.get("tail_projection_months", self._default_tail_projection_months)
        )
        tail_curve = params.get("tail_curve") or self._default_tail_curve
        tail_fit_period_selection = params.get("tail_fit_period_selection") or []
        bf_apriori_by_uwy = params.get("bf_apriori_by_uwy") or {}
        selected_ultimate_by_uwy = self._params_service.build_selected_ultimate_by_uwy(
            params.get("selected_ultimate_by_uwy")
        )
        request_id = params.get("request_id", "n/a")
        force_recalc = bool(params.get("force_recalc"))
        model_cache_key = self._cache_service.build_model_cache_key(
            segment=self._get_segment_key(),
            default_average=self._default_average,
            default_tail_curve=self._default_tail_curve,
            drop_store=drop_store,
            average=average,
            tail_attachment_age=tail_attachment_age,
            tail_projection_months=tail_projection_months,
            tail_curve=tail_curve,
            tail_fit_period_selection=tail_fit_period_selection,
            bf_apriori_by_uwy=bf_apriori_by_uwy,
        )
        return {
            "request_id": request_id,
            "drop_store": drop_store,
            "average": average,
            "tail_attachment_age": tail_attachment_age,
            "tail_projection_months": tail_projection_months,
            "tail_curve": tail_curve,
            "tail_fit_period_selection": tail_fit_period_selection,
            "bf_apriori_by_uwy": bf_apriori_by_uwy,
            "selected_ultimate_by_uwy": selected_ultimate_by_uwy,
            "force_recalc": force_recalc,
            "model_cache_key": model_cache_key,
            "source": params.get("source"),
            "params": params,
        }

    def _run_background_recalculation(self, job: dict) -> dict:
        request_id = int(job.get("request_id", 0))
        temp_reserving = Reserving(self._reserving._triangle)
        temp_service = ReservingService(
            reserving=temp_reserving,
            params_service=self._params_service,
            cache_service=self._cache_service,
            default_average=self._default_average,
            default_tail_curve=self._default_tail_curve,
            default_bf_apriori=self._default_bf_apriori,
            fallback_months_per_dev=self._tail_projection_step_months(),
            segment_key_provider=lambda: str(
                job.get("segment_key", self._get_segment_key())
            ),
            extract_data=lambda: None,
            get_triangle=lambda: None,
            get_emergence=lambda: None,
            get_ave=lambda selected_by_uwy=None: temp_reserving.get_ave_triangle(
                selected_ultimate_by_uwy=selected_by_uwy
            ),
            get_results=lambda: temp_reserving.get_results(),
            build_triangle_figure=lambda *_args: {},
            build_emergence_figure=lambda *_args: {},
            payload_cache={},
            triangle_cache={},
            emergence_cache={},
            ave_cache={},
        )
        fit_period = self._params_service.derive_tail_fit_period(
            job.get("tail_fit_period_selection") or []
        )
        temp_service.apply_recalculation(
            str(job.get("average") or self._default_average),
            self._params_service.drops_to_tuples(job.get("drop_store") or []),
            job.get("tail_attachment_age"),
            int(job.get("tail_projection_months", 0)),
            str(job.get("tail_curve") or self._default_tail_curve),
            fit_period,
            job.get("bf_apriori_by_uwy") or {},
            None,
        )
        emergence_pattern = temp_reserving.get_emergence_pattern()
        triangle_data = temp_reserving.get_triangle_heatmap_data()
        triangle_figure = self._build_triangle_figure_from_snapshot(
            triangle_data=triangle_data.get("link_ratios"),
            incurred_data=triangle_data.get("incurred"),
            premium_data=triangle_data.get("premium"),
            reserving=temp_reserving,
            title="Triangle - Link Ratios",
            tail_attachment_age=job.get("tail_attachment_age"),
            tail_fit_period_selection=job.get("tail_fit_period_selection") or [],
            use_cache=False,
        )
        emergence_figure = plot_emergence(
            emergence_pattern=emergence_pattern,
            title="Emergence Pattern",
            font_family=FONT_FAMILY,
            figure_font_size=FIGURE_FONT_SIZE,
            figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
            alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
            color_text=COLOR_TEXT,
            color_surface=COLOR_SURFACE,
            color_border=COLOR_BORDER,
        ).to_dict()
        results_payload = temp_service.build_results_payload(
            drop_store=job.get("drop_store") or [],
            average=job.get("average"),
            tail_attachment_age=job.get("tail_attachment_age"),
            tail_projection_months=int(job.get("tail_projection_months", 0)),
            tail_curve=job.get("tail_curve"),
            tail_fit_period_selection=job.get("tail_fit_period_selection") or [],
            bf_apriori_by_uwy=job.get("bf_apriori_by_uwy") or {},
            selected_ultimate_by_uwy=job.get("selected_ultimate_by_uwy") or {},
        )
        return {
            "request_id": request_id,
            "reserving": temp_reserving,
            "emergence_pattern": emergence_pattern,
            "triangle": triangle_data.get("link_ratios"),
            "incurred": triangle_data.get("incurred"),
            "premium": triangle_data.get("premium"),
            "results": temp_reserving.get_results(),
            "results_payload": results_payload,
            "triangle_figure": triangle_figure,
            "emergence_figure": emergence_figure,
            "job": job,
        }

    def _run_preview_recalculation(self, job: dict) -> dict:
        request_id = int(job.get("request_id", 0))
        temp_reserving = Reserving(self._reserving._triangle)
        temp_service = ReservingService(
            reserving=temp_reserving,
            params_service=self._params_service,
            cache_service=self._cache_service,
            default_average=self._default_average,
            default_tail_curve=self._default_tail_curve,
            default_bf_apriori=self._default_bf_apriori,
            fallback_months_per_dev=self._tail_projection_step_months(),
            segment_key_provider=lambda: str(
                job.get("segment_key", self._get_segment_key())
            ),
            extract_data=lambda: None,
            get_triangle=lambda: None,
            get_emergence=lambda: None,
            get_ave=lambda selected_by_uwy=None: temp_reserving.get_ave_triangle(
                selected_ultimate_by_uwy=selected_by_uwy
            ),
            get_results=lambda: temp_reserving.get_results(),
            build_triangle_figure=lambda *_args: {},
            build_emergence_figure=lambda *_args: {},
            payload_cache={},
            triangle_cache={},
            emergence_cache={},
            ave_cache={},
        )
        fit_period = self._params_service.derive_tail_fit_period(
            job.get("tail_fit_period_selection") or []
        )
        temp_service.apply_preview_recalculation(
            str(job.get("average") or self._default_average),
            self._params_service.drops_to_tuples(job.get("drop_store") or []),
            job.get("tail_attachment_age"),
            int(job.get("tail_projection_months", 0)),
            str(job.get("tail_curve") or self._default_tail_curve),
            fit_period,
        )
        emergence_pattern = temp_reserving.get_emergence_preview_pattern()
        triangle_data = temp_reserving.get_triangle_heatmap_preview_data()
        triangle_figure = self._build_triangle_figure_from_snapshot(
            triangle_data=triangle_data.get("link_ratios"),
            incurred_data=triangle_data.get("incurred"),
            premium_data=triangle_data.get("premium"),
            reserving=temp_reserving,
            title="Triangle - Link Ratios",
            tail_attachment_age=job.get("tail_attachment_age"),
            tail_fit_period_selection=job.get("tail_fit_period_selection") or [],
            use_cache=True,
        )
        emergence_figure = plot_emergence(
            emergence_pattern=emergence_pattern,
            title="Emergence Pattern",
            font_family=FONT_FAMILY,
            figure_font_size=FIGURE_FONT_SIZE,
            figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
            alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
            color_text=COLOR_TEXT,
            color_surface=COLOR_SURFACE,
            color_border=COLOR_BORDER,
        ).to_dict()
        return {
            "request_id": request_id,
            "triangle_figure": triangle_figure,
            "emergence_figure": emergence_figure,
        }

    def _run_triangle_preview_recalculation(self, job: dict) -> dict:
        request_id = int(job.get("request_id", 0))
        temp_reserving = Reserving(self._reserving._triangle)
        temp_service = ReservingService(
            reserving=temp_reserving,
            params_service=self._params_service,
            cache_service=self._cache_service,
            default_average=self._default_average,
            default_tail_curve=self._default_tail_curve,
            default_bf_apriori=self._default_bf_apriori,
            fallback_months_per_dev=self._tail_projection_step_months(),
            segment_key_provider=lambda: str(
                job.get("segment_key", self._get_segment_key())
            ),
            extract_data=lambda: None,
            get_triangle=lambda: None,
            get_emergence=lambda: None,
            get_ave=lambda selected_by_uwy=None: temp_reserving.get_ave_triangle(
                selected_ultimate_by_uwy=selected_by_uwy
            ),
            get_results=lambda: temp_reserving.get_results(),
            build_triangle_figure=lambda *_args: {},
            build_emergence_figure=lambda *_args: {},
            payload_cache={},
            triangle_cache={},
            emergence_cache={},
            ave_cache={},
        )
        fit_period = self._params_service.derive_tail_fit_period(
            job.get("tail_fit_period_selection") or []
        )
        temp_service.apply_triangle_preview_recalculation(
            str(job.get("average") or self._default_average),
            self._params_service.drops_to_tuples(job.get("drop_store") or []),
            job.get("tail_attachment_age"),
            int(job.get("tail_projection_months", 0)),
            str(job.get("tail_curve") or self._default_tail_curve),
            fit_period,
        )
        triangle_data = temp_reserving.get_triangle_heatmap_preview_data()
        triangle_preview = self._build_triangle_preview_payload(
            triangle_data=triangle_data.get("link_ratios"),
            incurred_data=triangle_data.get("incurred"),
            premium_data=triangle_data.get("premium"),
            reserving=temp_reserving,
            request_id=request_id,
        )
        return {
            "request_id": request_id,
            "triangle_preview": triangle_preview,
        }

    def _finalize_results_update(
        self,
        *,
        results_payload: dict,
        params: dict,
        current_payload: dict | None,
        sync_ready: bool,
        request_id: object,
        model_changed: bool,
        prefetched_triangle_figure: dict | None = None,
        prefetched_emergence_figure: dict | None = None,
    ) -> tuple[object, object, object, object, object, object, object, object]:
        results_table_rows = results_payload.get("results_table_rows", [])
        results_store_payload = results_payload.copy()
        results_store_payload.pop("results_table_rows", None)

        triangle_output = no_update
        emergence_output = no_update
        if model_changed:
            if (
                prefetched_triangle_figure is not None
                and prefetched_emergence_figure is not None
            ):
                triangle_figure = prefetched_triangle_figure
                emergence_figure = prefetched_emergence_figure
            else:
                triangle_figure, emergence_figure = (
                    self._reserving_service.get_or_build_visual_payload(
                        drop_store=params.get("drop_store") or [],
                        average=params.get("average"),
                        tail_attachment_age=params.get("tail_attachment_age"),
                        tail_projection_months=int(
                            params.get("tail_projection_months", 0)
                        ),
                        tail_curve=params.get("tail_curve"),
                        tail_fit_period_selection=params.get(
                            "tail_fit_period_selection"
                        )
                        or [],
                    )
                )
            try:
                figure_version = int(request_id)
            except (TypeError, ValueError):
                figure_version = 0
            triangle_output = {
                "figure": triangle_figure,
                "figure_version": figure_version,
            }
            emergence_output = emergence_figure

        if self._controller is not None:
            try:
                self._controller.publish_latest(
                    params_store=ParamsStoreSnapshot.from_store_dict(params),
                    results_store=ResultsStoreSnapshot.from_store_dict(
                        results_store_payload
                    ),
                )
            except Exception:
                logging.exception("Failed to publish latest interactive session state")

        try:
            results_store_payload["figure_version"] = int(request_id)
        except (TypeError, ValueError):
            results_store_payload["figure_version"] = 0

        source = params.get("source")
        if source == "sync":
            results_store_payload, _, _ = (
                self._session_sync_service.apply_sync_source_payload(
                    results_payload=results_store_payload,
                    params=params,
                )
            )
            return (
                results_store_payload,
                results_table_rows,
                triangle_output,
                no_update,
                emergence_output,
                no_update,
                no_update,
                no_update,
            )

        results_store_payload, publish_message, save_request = (
            self._session_sync_service.apply_local_source_payload(
                results_payload=results_store_payload,
                params=params,
                current_payload=current_payload
                if isinstance(current_payload, dict)
                else None,
                sync_ready=bool(sync_ready),
            )
        )
        return (
            results_store_payload,
            results_table_rows,
            triangle_output,
            no_update,
            emergence_output,
            publish_message if publish_message is not None else no_update,
            save_request,
            False if save_request else no_update,
        )

    def _load_session_defaults(self) -> None:
        if self._config is None:
            self._default_bf_apriori_rows = self._params_service.build_bf_apriori_rows()
            self._default_selected_ultimate_by_uwy = (
                self._params_service.build_selected_ultimate_by_uwy()
            )
            return
        session = self._load_latest_session_payload()
        self._default_average = session.get("average", self._default_average)
        self._default_tail_curve = session.get(
            "tail_curve",
            self._default_tail_curve,
        )
        self._default_drop_store = self._params_service.normalize_drop_store(
            session.get("drops")
        )
        tail_attachment_age = session.get("tail_attachment_age")
        if tail_attachment_age is not None:
            try:
                self._default_tail_attachment_age = int(tail_attachment_age)
            except (TypeError, ValueError):
                self._default_tail_attachment_age = None
        self._default_tail_projection_months = (
            self._normalize_tail_projection_months_for_ui(
                session.get(
                    "tail_projection_months", self._default_tail_projection_months
                )
            )
        )
        self._default_tail_fit_period_selection = (
            self._params_service.normalize_tail_fit_selection(
                session.get("tail_fit_period")
            )
        )
        self._default_bf_apriori_rows = self._params_service.build_bf_apriori_rows(
            session.get("bf_apriori_by_uwy")
        )
        self._default_selected_ultimate_by_uwy = (
            self._params_service.build_selected_ultimate_by_uwy(
                session.get("selected_ultimate_by_uwy")
            )
        )

    def _build_results_table_rows(
        self, results_df: Optional[pd.DataFrame]
    ) -> List[dict]:
        if results_df is None or len(results_df) == 0:
            return []

        rows: List[dict] = []
        for idx, row in results_df.iterrows():
            if hasattr(idx, "year"):
                uwy = str(idx.year)
            else:
                uwy_text = str(idx)
                uwy = uwy_text[:4] if len(uwy_text) >= 4 else uwy_text

            incurred = float(row.get("incurred", 0.0))
            premium = float(row.get("Premium", 0.0))
            cl_ultimate = float(row.get("cl_ultimate", 0.0))
            bf_ultimate = float(row.get("bf_ultimate", 0.0))
            selected_ultimate = float(row.get("ultimate", 0.0))
            ibnr = selected_ultimate - incurred

            if premium > 0:
                incurred_lr_display = f"{(incurred / premium):.2%}"
                cl_lr_display = f"{(cl_ultimate / premium):.2%}"
                bf_lr_display = f"{(bf_ultimate / premium):.2%}"
                selected_lr_display = f"{(selected_ultimate / premium):.2%}"
            else:
                incurred_lr_display = "N/A"
                cl_lr_display = "N/A"
                bf_lr_display = "N/A"
                selected_lr_display = "N/A"

            rows.append(
                {
                    "uwy": uwy,
                    "incurred_display": f"{incurred:,.0f}",
                    "premium_display": "N/A" if pd.isna(premium) else f"{premium:,.0f}",
                    "incurred_loss_ratio_display": incurred_lr_display,
                    "cl_ultimate_display": f"{cl_ultimate:,.2f}",
                    "cl_loss_ratio_display": cl_lr_display,
                    "bf_ultimate_display": f"{bf_ultimate:,.2f}",
                    "bf_loss_ratio_display": bf_lr_display,
                    "ultimate_display": f"{selected_ultimate:,.2f}",
                    "selected_loss_ratio_display": selected_lr_display,
                    "ibnr_display": f"{ibnr:,.2f}",
                }
            )
        return rows

    def _build_results_table_columns(self, results_view_mode: str) -> List[dict]:
        normalized_mode = (results_view_mode or "absolute").lower()
        base_columns = [
            {
                "name": "UWY",
                "id": "uwy",
            },
            {
                "name": "Incurred (EUR)",
                "id": "incurred_display",
            },
            {
                "name": "Premium (EUR)",
                "id": "premium_display",
            },
            {
                "name": "Incurred Loss Ratio",
                "id": "incurred_loss_ratio_display",
            },
        ]
        if normalized_mode == "relative":
            method_columns = [
                {
                    "name": "CL Loss Ratio",
                    "id": "cl_loss_ratio_display",
                },
                {
                    "name": "BF Loss Ratio",
                    "id": "bf_loss_ratio_display",
                },
                {
                    "name": "Selected Loss Ratio",
                    "id": "selected_loss_ratio_display",
                },
            ]
        else:
            method_columns = [
                {
                    "name": "CL Ultimate (EUR)",
                    "id": "cl_ultimate_display",
                },
                {
                    "name": "BF Ultimate (EUR)",
                    "id": "bf_ultimate_display",
                },
                {
                    "name": "Selected Ultimate (EUR)",
                    "id": "ultimate_display",
                },
            ]
        return (
            base_columns
            + method_columns
            + [
                {
                    "name": "IBNR (EUR)",
                    "id": "ibnr_display",
                }
            ]
        )

    @staticmethod
    def _estimate_results_column_width_px(values: List[str], headers: List[str]) -> int:
        all_values = [str(value) for value in values] + [
            str(header) for header in headers
        ]
        longest = max((len(value) for value in all_values), default=0)
        return max(70, min(260, (longest * 9) + 32))

    def _build_results_style_cell_conditional(
        self,
        rows: List[dict],
    ) -> List[dict]:
        def _column_values(column_id: str) -> List[str]:
            return [
                str(row.get(column_id, "")) for row in rows if isinstance(row, dict)
            ]

        uwy_width = self._estimate_results_column_width_px(
            _column_values("uwy"), ["UWY"]
        )
        incurred_width = self._estimate_results_column_width_px(
            _column_values("incurred_display"),
            ["Incurred (EUR)"],
        )
        premium_width = self._estimate_results_column_width_px(
            _column_values("premium_display"),
            ["Premium (EUR)"],
        )
        incurred_lr_width = self._estimate_results_column_width_px(
            _column_values("incurred_loss_ratio_display"),
            ["Incurred Loss Ratio"],
        )
        cl_method_width = self._estimate_results_column_width_px(
            _column_values("cl_ultimate_display")
            + _column_values("cl_loss_ratio_display"),
            ["CL Ultimate (EUR)", "CL Loss Ratio"],
        )
        bf_method_width = self._estimate_results_column_width_px(
            _column_values("bf_ultimate_display")
            + _column_values("bf_loss_ratio_display"),
            ["BF Ultimate (EUR)", "BF Loss Ratio"],
        )
        selected_width = self._estimate_results_column_width_px(
            _column_values("ultimate_display")
            + _column_values("selected_loss_ratio_display"),
            ["Selected Ultimate (EUR)", "Selected Loss Ratio"],
        )
        ibnr_width = self._estimate_results_column_width_px(
            _column_values("ibnr_display"),
            ["IBNR (EUR)"],
        )

        column_widths = {
            "uwy": uwy_width,
            "incurred_display": incurred_width,
            "premium_display": premium_width,
            "incurred_loss_ratio_display": incurred_lr_width,
            "cl_ultimate_display": cl_method_width,
            "cl_loss_ratio_display": cl_method_width,
            "bf_ultimate_display": bf_method_width,
            "bf_loss_ratio_display": bf_method_width,
            "ultimate_display": selected_width,
            "selected_loss_ratio_display": selected_width,
            "ibnr_display": ibnr_width,
        }

        conditional_styles: List[dict] = []
        for column_id, width_px in column_widths.items():
            width = f"{width_px}px"
            conditional_styles.append(
                {
                    "if": {"column_id": column_id},
                    "width": width,
                    "minWidth": width,
                    "maxWidth": width,
                }
            )

        conditional_styles.extend(
            [
                {
                    "if": {"column_id": "uwy"},
                    "textAlign": "center",
                },
                {
                    "if": {"column_id": "incurred_loss_ratio_display"},
                    "textAlign": "center",
                },
                {
                    "if": {"column_id": "cl_loss_ratio_display"},
                    "textAlign": "center",
                },
                {
                    "if": {"column_id": "bf_loss_ratio_display"},
                    "textAlign": "center",
                },
                {
                    "if": {"column_id": "selected_loss_ratio_display"},
                    "textAlign": "center",
                },
            ]
        )
        return conditional_styles

    def _build_results_selection_styles(
        self,
        selected_ultimate_by_uwy: dict[str, str],
        results_view_mode: str,
    ) -> List[dict]:
        normalized_mode = (results_view_mode or "absolute").lower()
        styles: List[dict] = []
        for uwy, method in selected_ultimate_by_uwy.items():
            if method == "chainladder":
                if normalized_mode == "relative":
                    target_column = "cl_loss_ratio_display"
                else:
                    target_column = "cl_ultimate_display"
            elif method == "bornhuetter_ferguson":
                if normalized_mode == "relative":
                    target_column = "bf_loss_ratio_display"
                else:
                    target_column = "bf_ultimate_display"
            else:
                continue

            safe_uwy = str(uwy).replace("'", "\\'")
            styles.append(
                {
                    "if": {
                        "filter_query": "{uwy} = '" + safe_uwy + "'",
                        "column_id": target_column,
                    },
                    "borderTop": "2px solid black",
                    "borderRight": "2px solid black",
                    "borderBottom": "2px solid black",
                    "borderLeft": "2px solid black",
                    "boxShadow": "none",
                }
            )
        return styles

    def _get_segment_key(self) -> str:
        if self._config is None:
            return "default"
        return self._config.get_segment()

    def _tail_projection_step_months(self) -> int:
        return 12

    def _normalize_tail_projection_months_for_ui(self, raw: object) -> int:
        value = self._params_service.normalize_tail_projection_months(raw)
        step = self._tail_projection_step_months()
        return (value // step) * step

    def _build_tail_projection_options(self) -> list[dict[str, int | str]]:
        step = self._tail_projection_step_months()
        max_observed_age = 0
        if isinstance(self.triangle, pd.DataFrame):
            for col in self.triangle.columns:
                age = self._params_service.parse_dev_label(col)
                if age is None:
                    continue
                max_observed_age = max(max_observed_age, age)

        extension_buffer = step * 20
        max_value = max(max_observed_age + extension_buffer, step * 20)
        options: list[dict[str, int | str]] = [{"label": "0", "value": 0}]
        for value in range(step, max_value + step, step):
            options.append({"label": str(value), "value": value})
        return options

    def _parse_sync_payload(self, raw_payload: object) -> Optional[dict[str, object]]:
        if not raw_payload:
            return None
        if isinstance(raw_payload, dict):
            payload = raw_payload
        else:
            try:
                payload = json.loads(str(raw_payload))
            except (TypeError, ValueError, json.JSONDecodeError):
                return None
        if not isinstance(payload, dict):
            return None
        return payload

    def _apply_selected_ultimate_to_results_df(
        self,
        results_df: Optional[pd.DataFrame],
        selected_ultimate_by_uwy: dict[str, str],
    ) -> pd.DataFrame:
        if results_df is None or len(results_df) == 0:
            return pd.DataFrame()

        next_results = results_df.copy()
        if (
            "cl_ultimate" not in next_results.columns
            or "bf_ultimate" not in next_results.columns
        ):
            return next_results

        selected_methods: list[str] = []
        selected_ultimate_values: list[float] = []
        for idx, row in next_results.iterrows():
            if hasattr(idx, "year"):
                uwy = str(idx.year)
            else:
                uwy_text = str(idx)
                uwy = uwy_text[:4] if len(uwy_text) >= 4 else uwy_text

            method = selected_ultimate_by_uwy.get(uwy, "chainladder")
            if method not in {"chainladder", "bornhuetter_ferguson"}:
                method = "chainladder"

            cl_ultimate = float(row.get("cl_ultimate", 0.0))
            bf_ultimate = float(row.get("bf_ultimate", 0.0))
            selected_methods.append(method)
            if method == "bornhuetter_ferguson":
                selected_ultimate_values.append(bf_ultimate)
            else:
                selected_ultimate_values.append(cl_ultimate)

        next_results["ultimate"] = selected_ultimate_values
        next_results["selected_method"] = selected_methods
        return next_results

    def _build_finalize_payload(
        self,
        params_store_data: object,
        results_store_data: object,
    ) -> FinalizePayload:
        params_snapshot = ParamsStoreSnapshot.from_store_dict(params_store_data)
        results_snapshot = ResultsStoreSnapshot.from_store_dict(results_store_data)
        selected_mapping = self._params_service.build_selected_ultimate_by_uwy(
            params_snapshot.selected_ultimate_by_uwy
        )
        selected_results_df = self._apply_selected_ultimate_to_results_df(
            self.results,
            selected_mapping,
        )

        run_metadata: dict[str, str | int | float | bool] = {
            "cache_key": results_snapshot.cache_key or "",
            "model_cache_key": results_snapshot.model_cache_key or "",
            "last_updated": results_snapshot.last_updated,
            "figure_version": results_snapshot.figure_version or 0,
            "sync_version": results_snapshot.sync_version or 0,
        }

        return FinalizePayload(
            finalized_at_utc=utc_now(),
            segment=self._get_segment_key(),
            params_store=params_snapshot,
            results_store=results_snapshot,
            results_df=selected_results_df.copy(),
            emergence_df=(
                self.emergence_pattern.copy()
                if isinstance(self.emergence_pattern, pd.DataFrame)
                else None
            ),
            triangle_df=(
                self.triangle.copy()
                if isinstance(self.triangle, pd.DataFrame)
                else None
            ),
            run_metadata=run_metadata,
        )

    def _extract_data(self):
        """Extract data from domain objects and store as instance variables."""
        try:
            self.emergence_pattern = self._reserving.get_emergence_pattern()
            logging.info(f"Emergence pattern loaded: {self.emergence_pattern.shape}")

            triangle_data = self._reserving.get_triangle_heatmap_data()
            self.triangle = triangle_data["link_ratios"]
            self.incurred = triangle_data["incurred"]
            self.premium = triangle_data["premium"]
            logging.info(f"Triangle data loaded: {self.triangle.shape}")

            self.results = self._reserving.get_results()
            if self.results is not None:
                logging.info(f"Reserving results loaded: {len(self.results)} UWYs")
        except Exception as e:
            logging.error(f"Error extracting data: {e}", exc_info=True)
            self.emergence_pattern = None
            self.triangle = None
            self.incurred = None
            self.premium = None
            self.results = None
            raise  # Re-raise to see the actual error

    def _get_data_tab_triangle(
        self,
        metric: str,
        triangle_view: str = "cumulative",
    ) -> pd.DataFrame:
        triangle_obj = self._reserving._triangle
        normalized_view = (triangle_view or "cumulative").lower()

        incurred_triangle = triangle_obj.get_triangle("incurred")
        paid_triangle = triangle_obj.get_triangle("paid")
        if normalized_view == "incremental":
            incurred_triangle = incurred_triangle.cum_to_incr()
            paid_triangle = paid_triangle.cum_to_incr()

        incurred_df = incurred_triangle["incurred"].to_frame()

        metric = (metric or "incurred").lower()
        if metric == "incurred":
            return incurred_df

        if metric == "paid":
            return paid_triangle["paid"].to_frame()

        if metric == "premium":
            return (
                incurred_triangle["Premium_selected"]
                .to_frame()
                .rename(columns={"Premium_selected": "premium"})
            )

        if metric == "outstanding":
            paid_df = paid_triangle["paid"].to_frame()
            incurred_aligned, paid_aligned = incurred_df.align(paid_df, join="outer")
            outstanding = incurred_aligned - paid_aligned
            return outstanding

        return incurred_df

    def _build_data_tab_display(
        self,
        metric: str,
        triangle_view: str,
        divisor: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
        metric_value = (metric or "incurred").lower()
        divisor_value = (divisor or "none").lower()

        numerator_df = self._get_data_tab_triangle(metric_value, triangle_view)
        if divisor_value == "none":
            weights_df = self._get_data_tab_triangle("premium", triangle_view)
            return numerator_df, weights_df, False

        denominator_df = self._get_data_tab_triangle(divisor_value, "cumulative")
        num_aligned, den_aligned = numerator_df.align(denominator_df, join="outer")
        safe_denominator = den_aligned.where(den_aligned > 0)
        divided_df = num_aligned.div(safe_denominator)
        weights_df = den_aligned
        return divided_df, weights_df, True

    def _parse_drop_text(self, text: str) -> List[Tuple[str, int]]:
        if not text:
            return []
        drops: List[Tuple[str, int]] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2:
                continue
            origin, dev = parts
            if not origin:
                continue
            try:
                dev_value = int(dev)
            except ValueError:
                continue
            drops.append((str(origin), dev_value))
        return drops

    def _get_uwy_labels(self) -> List[str]:
        triangle = self._reserving._triangle.get_triangle("incurred")["incurred"]
        labels: List[str] = []
        for origin in triangle.origin:
            if hasattr(origin, "year"):
                label = str(origin.year)
            else:
                origin_text = str(origin)
                if len(origin_text) >= 4 and origin_text[:4].isdigit():
                    label = origin_text[:4]
                else:
                    label = origin_text
            if label not in labels:
                labels.append(label)
        return labels

    def _get_valid_drop_devs_for_origin(self, origin_label: object) -> List[int]:
        raw_link_ratio = self._reserving._triangle.get_triangle().link_ratio["incurred"]
        target_origin = str(origin_label)
        valid_devs: List[int] = []
        for origin in raw_link_ratio.origin:
            if self._reserving._origin_to_uwy_label(origin) != target_origin:
                continue
            row = raw_link_ratio[raw_link_ratio.origin == origin].to_frame().iloc[0]
            for dev_label, value in row.items():
                if pd.isna(value):
                    continue
                dev = self._params_service.parse_dev_label(dev_label)
                if dev is None or dev in valid_devs:
                    continue
                valid_devs.append(dev)
            break
        return valid_devs

    def _register_callbacks(self) -> None:
        clientside_callback(
            """
            function(userKey) {
                if (!userKey) {
                    return false;
                }
                return Boolean(window.ReservingTabSync);
            }
            """,
            Output("sync-ready", "data"),
            Input("sync-user-key", "data"),
        )

        clientside_callback(
            """
            function(userKey, tabId) {
                if (!window.ReservingTabSync) {
                    return tabId || "";
                }
                return window.ReservingTabSync.configure(userKey || "default", tabId || null);
            }
            """,
            Output("sync-tab-id", "data"),
            Input("sync-user-key", "data"),
            State("sync-tab-id", "data"),
        )

        clientside_callback(
            """
            function(message, userKey, tabId) {
                if (!message || !window.ReservingTabSync) {
                    return window.dash_clientside.no_update;
                }
                window.ReservingTabSync.configure(userKey || "default", tabId || null);
                window.ReservingTabSync.publish(message);
                return window.dash_clientside.no_update;
            }
            """,
            Output("sync-publish-signal", "children"),
            Input("sync-publish-message", "data"),
            State("sync-user-key", "data"),
            State("sync-tab-id", "data"),
            prevent_initial_call=True,
        )

        clientside_callback(
            """
            function(paramsState, basePayload, previewPayload, currentOverlaySignature) {
                if (!basePayload || typeof basePayload !== "object") {
                    return [window.dash_clientside.no_update, window.dash_clientside.no_update];
                }

                var baseFigure = basePayload.figure;
                var figureVersion = String(basePayload.figure_version || "0");
                if (!baseFigure || !baseFigure.data || !Array.isArray(baseFigure.data)) {
                    return [window.dash_clientside.no_update, window.dash_clientside.no_update];
                }

                function normalizeDropStore(items) {
                    if (!Array.isArray(items)) {
                        return [];
                    }
                    var normalized = [];
                    for (var i = 0; i < items.length; i += 1) {
                        var item = items[i];
                        if (!Array.isArray(item) || item.length !== 2) {
                            continue;
                        }
                        var origin = String(item[0]);
                        var dev = parseInt(item[1], 10);
                        if (!origin || Number.isNaN(dev)) {
                            continue;
                        }
                        normalized.push([origin, dev]);
                    }
                    normalized.sort(function(a, b) {
                        if (a[0] < b[0]) {
                            return -1;
                        }
                        if (a[0] > b[0]) {
                            return 1;
                        }
                        return a[1] - b[1];
                    });
                    var deduped = [];
                    for (var j = 0; j < normalized.length; j += 1) {
                        if (j === 0 || normalized[j][0] !== normalized[j - 1][0] || normalized[j][1] !== normalized[j - 1][1]) {
                            deduped.push(normalized[j]);
                        }
                    }
                    return deduped;
                }

                var normalizedDropStore = normalizeDropStore(
                    paramsState && paramsState.drop_store
                );
                function normalizeTailFitSelection(items) {
                    if (!Array.isArray(items)) {
                        return [];
                    }
                    var normalized = [];
                    for (var k = 0; k < items.length; k += 1) {
                        var parsed = parseInt(items[k], 10);
                        if (!Number.isNaN(parsed) && normalized.indexOf(parsed) < 0) {
                            normalized.push(parsed);
                        }
                    }
                    normalized.sort(function(a, b) { return a - b; });
                    return normalized;
                }

                var tailAttachmentAge = paramsState && paramsState.tail_attachment_age != null
                    ? parseInt(paramsState.tail_attachment_age, 10)
                    : null;
                if (Number.isNaN(tailAttachmentAge)) {
                    tailAttachmentAge = null;
                }
                var tailFitSelection = normalizeTailFitSelection(
                    paramsState && paramsState.tail_fit_period_selection
                );

                var nextSignature = JSON.stringify({
                    figure_version: figureVersion,
                    drop_store: normalizedDropStore,
                    tail_attachment_age: tailAttachmentAge,
                    tail_fit_period_selection: tailFitSelection,
                });
                if (currentOverlaySignature === nextSignature) {
                    return [window.dash_clientside.no_update, window.dash_clientside.no_update];
                }

                var cloned = JSON.parse(JSON.stringify(baseFigure));
                if (!cloned.layout) {
                    cloned.layout = {};
                }

                var heatmap = null;
                for (var i = 0; i < cloned.data.length; i += 1) {
                    if (cloned.data[i] && cloned.data[i].type === "heatmap") {
                        heatmap = cloned.data[i];
                        break;
                    }
                }
                if (!heatmap || !Array.isArray(heatmap.x) || !Array.isArray(heatmap.y)) {
                    return window.dash_clientside.no_update;
                }

                var previewRequestId = previewPayload && previewPayload.request_id != null
                    ? String(previewPayload.request_id)
                    : null;
                var paramsRequestId = paramsState && paramsState.request_id != null
                    ? String(paramsState.request_id)
                    : null;
                if (
                    previewPayload
                    && previewRequestId
                    && paramsRequestId
                    && previewRequestId === paramsRequestId
                    && Array.isArray(previewPayload.z_data)
                    && Array.isArray(previewPayload.text_values)
                ) {
                    var zRows = previewPayload.z_data;
                    var textRows = previewPayload.text_values;
                    var rowCount = Array.isArray(textRows) ? textRows.length : 0;
                    var colCount = rowCount > 0 && Array.isArray(textRows[0]) ? textRows[0].length : 0;
                    if (rowCount > 0 && colCount > 0) {
                        var zWithHeaders = [];
                        var textWithHeaders = [];
                        zWithHeaders.push([]);
                        textWithHeaders.push([]);
                        zWithHeaders[0].push(-0.2);
                        textWithHeaders[0].push("<b>UWY</b>");
                        for (var headerCol = 0; headerCol < colCount; headerCol += 1) {
                            zWithHeaders[0].push(-0.2);
                            textWithHeaders[0].push("<b>" + String(heatmap.x[headerCol + 1]) + "</b>");
                        }
                        for (var rowIndexPreview = 0; rowIndexPreview < rowCount; rowIndexPreview += 1) {
                            var zRow = [-0.2];
                            var textRow = ["<b>" + String(heatmap.y[rowIndexPreview + 1]) + "</b>"];
                            for (var colIndexPreview = 0; colIndexPreview < colCount; colIndexPreview += 1) {
                                zRow.push(zRows[rowIndexPreview][colIndexPreview]);
                                textRow.push(textRows[rowIndexPreview][colIndexPreview]);
                            }
                            zWithHeaders.push(zRow);
                            textWithHeaders.push(textRow);
                        }
                        heatmap.z = zWithHeaders;
                        heatmap.text = textWithHeaders;
                    }
                }

                var xValues = heatmap.x.map(function (value) { return String(value); });
                var yValues = heatmap.y.map(function (value) { return String(value); });

                function parseDevStart(label) {
                    if (typeof label !== "string" || label === "UWY") {
                        return null;
                    }
                    var split = label.split("-");
                    var value = parseInt(split[0], 10);
                    return Number.isNaN(value) ? null : value;
                }

                function buildDropLines(rowIndex, colIndex) {
                    return [
                        {
                            type: "line",
                            x0: colIndex - 0.5,
                            y0: rowIndex - 0.5,
                            x1: colIndex + 0.5,
                            y1: rowIndex + 0.5,
                            line: { color: "black", width: 2 },
                            xref: "x",
                            yref: "y"
                        },
                        {
                            type: "line",
                            x0: colIndex - 0.5,
                            y0: rowIndex + 0.5,
                            x1: colIndex + 0.5,
                            y1: rowIndex - 0.5,
                            line: { color: "black", width: 2 },
                            xref: "x",
                            yref: "y"
                        }
                    ];
                }

                function buildOutlineRect(rowIndex, startColIndex, endColIndex, width) {
                    return {
                        type: "rect",
                        x0: startColIndex - 0.5,
                        y0: rowIndex - 0.5,
                        x1: endColIndex + 0.5,
                        y1: rowIndex + 0.5,
                        line: { color: "black", width: width || 2 },
                        fillcolor: "rgba(0,0,0,0)",
                        xref: "x",
                        yref: "y"
                    };
                }

                var existingShapes = Array.isArray(cloned.layout.shapes)
                    ? cloned.layout.shapes
                    : [];
                var preservedShapes = existingShapes.filter(function (shape) {
                    return !shape || (shape.type !== "line" && shape.type !== "rect");
                });
                var dropShapes = [];

                normalizedDropStore.forEach(function (item) {
                    if (!Array.isArray(item) || item.length !== 2) {
                        return;
                    }
                    var origin = String(item[0]);
                    var dev = parseInt(item[1], 10);
                    if (!origin || Number.isNaN(dev)) {
                        return;
                    }

                    var rowIndex = yValues.indexOf(origin);
                    if (rowIndex < 0) {
                        return;
                    }

                    var colIndex = -1;
                    for (var col = 0; col < xValues.length; col += 1) {
                        var start = parseDevStart(xValues[col]);
                        if (start === dev) {
                            colIndex = col;
                            break;
                        }
                    }
                    if (colIndex < 0) {
                        return;
                    }

                    var lines = buildDropLines(rowIndex, colIndex);
                    for (var shapeIndex = 0; shapeIndex < lines.length; shapeIndex += 1) {
                        lines[shapeIndex].meta = "draft-overlay";
                        dropShapes.push(lines[shapeIndex]);
                    }
                });

                var tailRowIndex = yValues.indexOf("Tail");
                if (tailRowIndex >= 0 && tailAttachmentAge !== null) {
                    for (var tailCol = 0; tailCol < xValues.length; tailCol += 1) {
                        if (parseDevStart(xValues[tailCol]) === tailAttachmentAge) {
                            var tailShape = buildOutlineRect(tailRowIndex, tailCol, tailCol, 2);
                            tailShape.meta = "draft-overlay";
                            dropShapes.push(tailShape);
                            break;
                        }
                    }
                }

                var ldfRowIndex = yValues.indexOf("LDF");
                if (ldfRowIndex >= 0 && tailFitSelection.length > 0) {
                    var startIndex = -1;
                    var endIndex = -1;
                    var lowerAge = tailFitSelection[0];
                    var upperAge = tailFitSelection.length > 1
                        ? tailFitSelection[tailFitSelection.length - 1]
                        : null;
                    for (var ldfCol = 0; ldfCol < xValues.length; ldfCol += 1) {
                        var devStart = parseDevStart(xValues[ldfCol]);
                        if (devStart === lowerAge) {
                            startIndex = ldfCol;
                        }
                        if (upperAge !== null && devStart === upperAge) {
                            endIndex = ldfCol;
                        }
                    }
                    if (startIndex >= 0) {
                        if (endIndex < 0) {
                            endIndex = startIndex;
                        }
                        var rangeShape = buildOutlineRect(
                            ldfRowIndex,
                            Math.min(startIndex, endIndex),
                            Math.max(startIndex, endIndex),
                            2
                        );
                        rangeShape.meta = "draft-overlay";
                        dropShapes.push(rangeShape);

                        var startShape = buildOutlineRect(ldfRowIndex, startIndex, startIndex, 3);
                        startShape.meta = "draft-overlay";
                        dropShapes.push(startShape);
                        if (endIndex !== startIndex) {
                            var endShape = buildOutlineRect(ldfRowIndex, endIndex, endIndex, 3);
                            endShape.meta = "draft-overlay";
                            dropShapes.push(endShape);
                        }
                    }
                }

                cloned.layout.shapes = preservedShapes.concat(dropShapes);
                return [cloned, nextSignature];
            }
            """,
            Output("triangle-heatmap", "figure"),
            Output("triangle-overlay-signature", "data"),
            Input("params-store", "data"),
            Input("triangle-base-figure", "data"),
            Input("triangle-preview-store", "data"),
            State("triangle-overlay-signature", "data"),
        )

        @self.app.callback(
            Output("active-tab", "data"),
            Input("nav-data", "n_clicks"),
            Input("nav-chainladder", "n_clicks"),
            Input("nav-ave", "n_clicks"),
            Input("nav-bf", "n_clicks"),
            Input("nav-results", "n_clicks"),
            State("active-tab", "data"),
        )
        def _set_active_tab(
            data_clicks,
            chainladder_clicks,
            ave_clicks,
            bf_clicks,
            results_clicks,
            current_tab,
        ):
            ctx = callback_context
            if not ctx.triggered:
                return current_tab
            trigger = ctx.triggered[0]["prop_id"].split(".")[0]
            mapping = {
                "nav-data": "data",
                "nav-chainladder": "chainladder",
                "nav-ave": "ave",
                "nav-bf": "bornhuetter_ferguson",
                "nav-results": "results",
            }
            return mapping.get(trigger, current_tab)

        @self.app.callback(
            Output("recalc-status-banner", "children"),
            Output("recalc-status-banner", "style"),
            Input("recalc-status-store", "data"),
            Input("active-tab", "data"),
        )
        def _render_recalc_status_banner(status_payload, active_tab):
            style = {
                "display": "none",
                "marginBottom": "14px",
                "padding": "10px 14px",
                "border": f"1px solid {COLOR_BORDER}",
                "background": COLOR_ACCENT_SOFT,
                "color": COLOR_TEXT,
                "borderRadius": RADIUS_MD,
                "fontSize": "13px",
                "fontWeight": 600,
            }
            state = (
                status_payload.get("state")
                if isinstance(status_payload, dict)
                else None
            )
            if active_tab == "chainladder":
                return "", style
            if state not in {"editing", "queued", "running", "error"}:
                return "", style

            style["display"] = "block"
            if state == "editing":
                return (
                    "Draft changes are pending. Other tabs update after recalculation finishes.",
                    style,
                )
            if state in {"queued", "running"}:
                return (
                    "Showing the last applied result while reserving recalculates in the background.",
                    style,
                )

            style["background"] = "#fff4e5"
            return (
                "Background recalculation failed. The last applied result is still shown.",
                style,
            )

        @self.app.callback(
            Output("sidebar-collapsed", "data"),
            Input("sidebar-toggle", "n_clicks"),
            State("sidebar-collapsed", "data"),
        )
        def _toggle_sidebar(collapse_clicks, collapsed):
            if not collapse_clicks:
                return collapsed
            return not bool(collapsed)

        @self.app.callback(
            Output("sidebar", "style"),
            Output("sidebar-title", "style"),
            Output("nav-stack", "style"),
            Output("nav-data", "style"),
            Output("nav-chainladder", "style"),
            Output("nav-ave", "style"),
            Output("nav-bf", "style"),
            Output("nav-results", "style"),
            Output("nav-data", "children"),
            Output("nav-chainladder", "children"),
            Output("nav-ave", "children"),
            Output("nav-bf", "children"),
            Output("nav-results", "children"),
            Output("sidebar-toggle", "children"),
            Output("sidebar-toggle", "style"),
            Input("active-tab", "data"),
            Input("sidebar-collapsed", "data"),
        )
        def _style_sidebar(active_tab, collapsed):
            is_collapsed = bool(collapsed)
            sidebar_style = {
                "width": SIDEBAR_COLLAPSED_WIDTH
                if is_collapsed
                else SIDEBAR_EXPANDED_WIDTH,
                "transition": "width 0.2s ease",
                "background": "#f2f5f9",
                "padding": "0" if is_collapsed else "20px 16px",
                "display": "flex",
                "flexDirection": "column",
                "justifyContent": "flex-start",
                "borderRight": "none" if is_collapsed else f"1px solid {COLOR_BORDER}",
                "position": "relative",
                "minHeight": "100vh",
                "height": "100vh",
                "alignSelf": "flex-start",
                "fontFamily": FONT_FAMILY,
                "overflow": "visible",
            }
            title_style = {
                "display": "none" if is_collapsed else "block",
                "textAlign": "left",
                "marginBottom": "20px",
                "color": COLOR_TEXT,
                "letterSpacing": "0.3px",
                "fontSize": "18px",
                "fontWeight": 700,
                "fontFamily": '"JetBrainsMono Nerd Font", "FiraCode Nerd Font", "Hack Nerd Font", monospace',
            }
            nav_stack_style = {
                "display": "none" if is_collapsed else "flex",
                "flexDirection": "column",
                "gap": "8px",
            }
            base_button_style = {
                "width": "100%",
                "textAlign": "left",
                "padding": "10px 12px",
                "border": "1px solid transparent",
                "borderRadius": RADIUS_MD,
                "background": "transparent",
                "cursor": "pointer",
                "fontSize": "14px",
                "marginBottom": "8px",
                "color": COLOR_TEXT,
                "fontFamily": FONT_FAMILY,
                "whiteSpace": "nowrap",
            }
            active_style = {
                **base_button_style,
                "background": COLOR_SURFACE,
                "border": f"1px solid {COLOR_BORDER}",
                "fontWeight": 600,
                "boxShadow": "0 2px 8px rgba(15, 23, 42, 0.06)",
            }
            inactive_style = {
                **base_button_style,
                "color": COLOR_MUTED,
            }
            collapsed_button_style = {
                "display": "none",
            }
            labels_full = {
                "data": "Data",
                "chainladder": "Chainladder",
                "ave": "Actual vs Expected",
                "bornhuetter_ferguson": "Bornhuetter-Ferguson",
                "results": "Results",
            }
            labels = labels_full if not is_collapsed else {}
            toggle_label = ">" if is_collapsed else "<"
            toggle_style = {
                "width": "20px",
                "height": "20px",
                "borderRadius": "50%",
                "border": f"1px solid {COLOR_BORDER}",
                "background": COLOR_SURFACE,
                "cursor": "pointer",
                "display": "flex",
                "alignItems": "center",
                "justifyContent": "center",
                "position": "absolute",
                "right": "-10px",
                "top": "50%",
                "transform": "translateY(-50%)",
                "boxShadow": "0 6px 16px rgba(15, 23, 42, 0.12)",
                "padding": "0",
                "color": COLOR_MUTED,
            }
            return (
                sidebar_style,
                title_style,
                nav_stack_style,
                collapsed_button_style
                if is_collapsed
                else (active_style if active_tab == "data" else inactive_style),
                collapsed_button_style
                if is_collapsed
                else (active_style if active_tab == "chainladder" else inactive_style),
                collapsed_button_style
                if is_collapsed
                else (active_style if active_tab == "ave" else inactive_style),
                collapsed_button_style
                if is_collapsed
                else (
                    active_style
                    if active_tab == "bornhuetter_ferguson"
                    else inactive_style
                ),
                collapsed_button_style
                if is_collapsed
                else (active_style if active_tab == "results" else inactive_style),
                labels.get("data", ""),
                labels.get("chainladder", ""),
                labels.get("ave", ""),
                labels.get("bornhuetter_ferguson", ""),
                labels.get("results", ""),
                toggle_label,
                toggle_style,
            )

        @self.app.callback(
            Output("tab-data", "style"),
            Output("tab-chainladder", "style"),
            Output("tab-ave", "style"),
            Output("tab-bf", "style"),
            Output("tab-results", "style"),
            Input("active-tab", "data"),
        )
        def _toggle_tab_visibility(active_tab):
            data_style = {
                "display": "block",
                "background": COLOR_SURFACE,
                "border": f"1px solid {COLOR_BORDER}",
                "borderRadius": RADIUS_LG,
                "padding": "16px",
                "boxShadow": SHADOW_SOFT,
                "minHeight": "70vh",
                "boxSizing": "border-box",
                "width": "100%",
                "maxWidth": "100%",
                "overflowX": "hidden",
            }
            data_hidden = {
                **data_style,
                "display": "none",
            }
            chainladder_style = {
                "display": "block",
                "minHeight": "70vh",
                "boxSizing": "border-box",
                "width": "100%",
                "maxWidth": "100%",
                "overflowX": "hidden",
            }
            chainladder_hidden = {
                **chainladder_style,
                "display": "none",
            }
            bf_style = {
                "display": "block",
                "background": COLOR_SURFACE,
                "border": f"1px solid {COLOR_BORDER}",
                "borderRadius": RADIUS_LG,
                "padding": "16px",
                "boxShadow": SHADOW_SOFT,
                "minHeight": "70vh",
                "boxSizing": "border-box",
                "width": "100%",
                "maxWidth": "100%",
                "overflowX": "hidden",
            }
            bf_hidden = {
                **bf_style,
                "display": "none",
            }
            ave_style = {
                "display": "block",
                "background": COLOR_SURFACE,
                "border": f"1px solid {COLOR_BORDER}",
                "borderRadius": RADIUS_LG,
                "padding": "16px",
                "boxShadow": SHADOW_SOFT,
                "minHeight": "70vh",
                "boxSizing": "border-box",
                "width": "100%",
                "maxWidth": "100%",
                "overflowX": "hidden",
            }
            ave_hidden = {
                **ave_style,
                "display": "none",
            }
            results_style = {
                "display": "block",
                "width": "100%",
                "background": COLOR_SURFACE,
                "border": f"1px solid {COLOR_BORDER}",
                "borderRadius": RADIUS_LG,
                "padding": "12px",
                "boxShadow": SHADOW_SOFT,
                "minHeight": "70vh",
                "boxSizing": "border-box",
                "maxWidth": "100%",
                "overflowX": "hidden",
            }
            results_hidden = {
                **results_style,
                "display": "none",
            }

            return (
                data_style if active_tab == "data" else data_hidden,
                chainladder_style
                if active_tab == "chainladder"
                else chainladder_hidden,
                ave_style if active_tab == "ave" else ave_hidden,
                bf_style if active_tab == "bornhuetter_ferguson" else bf_hidden,
                results_style if active_tab == "results" else results_hidden,
            )

        @self.app.callback(
            Output("params-store", "data"),
            Input("triangle-heatmap", "clickData"),
            Input("average-method", "value"),
            Input("tail-method", "value"),
            Input("tail-projection-months", "value"),
            Input("bf-apriori-table", "data"),
            Input("results-table", "active_cell"),
            Input("sync-inbox", "value"),
            Input("page-location", "pathname"),
            State("params-store", "data"),
            State("results-store", "data"),
            State("results-table", "data"),
        )
        def _reduce_params(
            click,
            average,
            tail_curve,
            tail_projection_months,
            bf_apriori_rows,
            results_active_cell,
            sync_inbox,
            _pathname,
            current_params,
            current_results,
            results_rows,
        ):
            ctx = callback_context
            trigger = "page-location"
            if ctx.triggered:
                trigger = ctx.triggered[0]["prop_id"].split(".")[0]

            current_request_id = 0
            if isinstance(current_params, dict):
                try:
                    current_request_id = int(current_params.get("request_id", 0))
                except (TypeError, ValueError):
                    current_request_id = 0

            if trigger == "page-location" or not isinstance(current_params, dict):
                next_params = self._params_service.load_session_params_state(
                    request_id=current_request_id + 1,
                    force_recalc=True,
                    default_drop_store=self._default_drop_store,
                    default_average=self._default_average,
                    default_tail_attachment_age=self._default_tail_attachment_age,
                    default_tail_projection_months=self._default_tail_projection_months,
                    default_tail_curve=self._default_tail_curve,
                    default_tail_fit_period_selection=self._default_tail_fit_period_selection,
                    default_bf_apriori_rows=self._default_bf_apriori_rows,
                )
                logging.info(
                    "[params-reducer] load request=%s force_recalc=%s",
                    next_params.get("request_id"),
                    next_params.get("force_recalc"),
                )
                return next_params

            working_params = self._params_service.build_params_state(
                drop_store=current_params.get("drop_store"),
                average=current_params.get("average"),
                tail_attachment_age=current_params.get("tail_attachment_age"),
                tail_projection_months=current_params.get("tail_projection_months"),
                tail_curve=current_params.get("tail_curve"),
                tail_fit_period_selection=current_params.get(
                    "tail_fit_period_selection"
                ),
                bf_apriori_by_uwy=current_params.get("bf_apriori_by_uwy"),
                selected_ultimate_by_uwy=current_params.get("selected_ultimate_by_uwy"),
                request_id=current_request_id,
                source="local",
                force_recalc=False,
                sync_version=None,
            )
            changed = False

            if trigger == "triangle-heatmap":
                if not click or "points" not in click or not click["points"]:
                    return no_update
                point = click["points"][0]
                origin = point.get("y")
                dev_label = point.get("x")
                if dev_label == "UWY" and origin not in {None, "LDF", "Tail"}:
                    updated_drops = self._params_service.toggle_origin_drops(
                        working_params["drop_store"],
                        str(origin),
                        self._get_valid_drop_devs_for_origin(origin),
                    )
                    if updated_drops != working_params["drop_store"]:
                        working_params["drop_store"] = updated_drops
                        changed = True
                else:
                    dev = self._params_service.parse_dev_label(dev_label)
                    if dev is None:
                        return no_update
                    if origin == "Tail":
                        next_tail = (
                            None
                            if working_params["tail_attachment_age"] == dev
                            else dev
                        )
                        if working_params["tail_attachment_age"] != next_tail:
                            working_params["tail_attachment_age"] = next_tail
                            changed = True
                    elif origin == "LDF":
                        updated_fit = self._params_service.toggle_tail_fit_selection(
                            working_params["tail_fit_period_selection"],
                            dev,
                        )
                        if updated_fit != working_params["tail_fit_period_selection"]:
                            working_params["tail_fit_period_selection"] = updated_fit
                            changed = True
                    elif dev_label is not None:
                        updated_drops = self._params_service.toggle_drop(
                            working_params["drop_store"],
                            str(origin),
                            dev,
                        )
                        if updated_drops != working_params["drop_store"]:
                            working_params["drop_store"] = updated_drops
                            changed = True

            elif trigger == "average-method":
                next_average = average or self._default_average
                if next_average != working_params["average"]:
                    working_params["average"] = next_average
                    changed = True

            elif trigger == "tail-method":
                next_tail_curve = tail_curve or self._default_tail_curve
                if next_tail_curve != working_params["tail_curve"]:
                    working_params["tail_curve"] = next_tail_curve
                    changed = True

            elif trigger == "tail-projection-months":
                next_tail_projection_months = (
                    self._normalize_tail_projection_months_for_ui(
                        tail_projection_months
                    )
                )
                if (
                    next_tail_projection_months
                    != working_params["tail_projection_months"]
                ):
                    working_params["tail_projection_months"] = (
                        next_tail_projection_months
                    )
                    changed = True

            elif trigger == "bf-apriori-table":
                next_bf = self._params_service.bf_rows_to_mapping(bf_apriori_rows)
                if next_bf != working_params["bf_apriori_by_uwy"]:
                    working_params["bf_apriori_by_uwy"] = next_bf
                    changed = True

            elif trigger == "results-table":
                if not isinstance(results_active_cell, dict):
                    return no_update
                column_id = results_active_cell.get("column_id")
                row_index = results_active_cell.get("row")
                if not isinstance(row_index, int):
                    return no_update
                if not isinstance(results_rows, list) or row_index >= len(results_rows):
                    return no_update
                row_payload = results_rows[row_index]
                if not isinstance(row_payload, dict):
                    return no_update
                uwy = str(row_payload.get("uwy", "")).strip()
                if not uwy:
                    return no_update

                selected_method = None
                if column_id in {"cl_ultimate_display", "cl_loss_ratio_display"}:
                    selected_method = "chainladder"
                elif column_id in {"bf_ultimate_display", "bf_loss_ratio_display"}:
                    selected_method = "bornhuetter_ferguson"
                if selected_method is None:
                    return no_update

                next_selected = self._params_service.set_selected_ultimate_method(
                    working_params.get("selected_ultimate_by_uwy"),
                    uwy,
                    selected_method,
                )
                if next_selected != working_params["selected_ultimate_by_uwy"]:
                    working_params["selected_ultimate_by_uwy"] = next_selected
                    changed = True

            elif trigger == "sync-inbox":
                message = self._parse_sync_payload(sync_inbox)
                if not message:
                    return no_update
                if message.get("type") != "session_changed":
                    return no_update
                if message.get("user_key") != self._get_segment_key():
                    return no_update
                incoming_raw = message.get("sync_version", 0)
                try:
                    incoming_version = int(incoming_raw)
                except (TypeError, ValueError):
                    return no_update

                current_sync_version = 0
                if isinstance(current_results, dict):
                    try:
                        current_sync_version = int(
                            current_results.get("sync_version", 0)
                        )
                    except (TypeError, ValueError):
                        current_sync_version = 0
                if incoming_version <= current_sync_version:
                    return no_update
                if self._config is None and not isinstance(
                    message.get("session_payload"), dict
                ):
                    return no_update

                session_payload = message.get("session_payload")
                session = (
                    session_payload
                    if isinstance(session_payload, dict)
                    else self._load_latest_session_payload()
                )
                synced_params = self._params_service.build_params_state(
                    drop_store=session.get("drops"),
                    average=session.get("average", self._default_average),
                    tail_attachment_age=session.get("tail_attachment_age"),
                    tail_projection_months=session.get(
                        "tail_projection_months",
                        self._default_tail_projection_months,
                    ),
                    tail_curve=session.get("tail_curve", self._default_tail_curve),
                    tail_fit_period_selection=session.get("tail_fit_period"),
                    bf_apriori_by_uwy=session.get("bf_apriori_by_uwy"),
                    selected_ultimate_by_uwy=session.get("selected_ultimate_by_uwy"),
                    request_id=current_request_id + 1,
                    source="sync",
                    force_recalc=False,
                    sync_version=incoming_version,
                )
                logging.info(
                    "[params-reducer] sync request=%s sync_version=%s",
                    synced_params.get("request_id"),
                    incoming_version,
                )
                return synced_params

            if not changed:
                return no_update

            working_params["request_id"] = current_request_id + 1
            working_params["source"] = "local"
            working_params["force_recalc"] = False
            working_params["sync_version"] = None
            logging.info(
                "[params-reducer] local request=%s trigger=%s",
                working_params.get("request_id"),
                trigger,
            )
            return working_params

        @self.app.callback(
            Output("triangle-heatmap", "clickData"),
            Input("params-store", "data"),
            prevent_initial_call=True,
        )
        def _clear_clicks(_params):
            return None

        @self.app.callback(
            Output("results-store", "data"),
            Output("results-table-store", "data"),
            Output("triangle-base-figure", "data"),
            Output("triangle-preview-store", "data"),
            Output("emergence-plot", "figure"),
            Output("sync-publish-message", "data"),
            Output("session-save-store", "data"),
            Output("session-save-interval", "disabled"),
            Output("recalc-debounce-store", "data"),
            Output("recalc-debounce-interval", "disabled"),
            Output("recalc-status-store", "data"),
            Output("recalc-poll-interval", "disabled"),
            Input("params-store", "data"),
            State("results-store", "data"),
            State("sync-ready", "data"),
        )
        def _update_results(params, current_payload, sync_ready):
            if not params or not isinstance(params, dict):
                return (
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                )

            callback_started = time.perf_counter()
            context = self._normalize_request_context(params)
            request_id = context["request_id"]
            selected_ultimate_by_uwy = context["selected_ultimate_by_uwy"]
            force_recalc = bool(context["force_recalc"])
            model_cache_key = context["model_cache_key"]

            if (
                not force_recalc
                and isinstance(current_payload, dict)
                and current_payload.get("model_cache_key") == model_cache_key
                and self._params_service.build_selected_ultimate_by_uwy(
                    current_payload.get("selected_ultimate_by_uwy")
                )
                == selected_ultimate_by_uwy
            ):
                logging.info(
                    "[recalc] skip unchanged request=%s model_cache_key=%s",
                    request_id,
                    model_cache_key,
                )
                total_elapsed_ms = (time.perf_counter() - callback_started) * 1000
                logging.info("Callback total completed in %.0f ms", total_elapsed_ms)
                return (
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    True,
                )

            model_changed = (
                force_recalc
                or not isinstance(current_payload, dict)
                or current_payload.get("model_cache_key") != model_cache_key
            )
            if context["source"] == "load":
                try:
                    results_payload = (
                        self._reserving_service.get_or_build_results_payload(
                            drop_store=context["drop_store"],
                            average=context["average"],
                            tail_attachment_age=context["tail_attachment_age"],
                            tail_projection_months=context["tail_projection_months"],
                            tail_curve=context["tail_curve"],
                            tail_fit_period_selection=context[
                                "tail_fit_period_selection"
                            ],
                            bf_apriori_by_uwy=context["bf_apriori_by_uwy"],
                            selected_ultimate_by_uwy=context[
                                "selected_ultimate_by_uwy"
                            ],
                            force_recalc=force_recalc,
                        )
                    )
                except Exception as exc:
                    logging.error(
                        f"Failed to recalculate reserving on load: {exc}",
                        exc_info=True,
                    )
                    return (
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        {"state": "error", "request_id": request_id, "error": str(exc)},
                        True,
                    )
                outputs = self._finalize_results_update(
                    results_payload=results_payload,
                    params=params,
                    current_payload=current_payload
                    if isinstance(current_payload, dict)
                    else None,
                    sync_ready=bool(sync_ready),
                    request_id=request_id,
                    model_changed=model_changed,
                )
                total_elapsed_ms = (time.perf_counter() - callback_started) * 1000
                logging.info("Callback total completed in %.0f ms", total_elapsed_ms)
                return (
                    *outputs,
                    None,
                    True,
                    {"state": "idle", "request_id": request_id},
                    True,
                )

            if not model_changed:
                if not bool(sync_ready) and context["source"] != "sync":
                    logging.warning(
                        "Tab sync bridge unavailable; update applied only in current tab"
                    )
                logging.info(
                    "[recalc] using selection fast path request=%s source=%s",
                    request_id,
                    context["source"],
                )
                try:
                    results_payload = (
                        self._reserving_service.get_or_build_results_payload(
                            drop_store=context["drop_store"],
                            average=context["average"],
                            tail_attachment_age=context["tail_attachment_age"],
                            tail_projection_months=context["tail_projection_months"],
                            tail_curve=context["tail_curve"],
                            tail_fit_period_selection=context[
                                "tail_fit_period_selection"
                            ],
                            bf_apriori_by_uwy=context["bf_apriori_by_uwy"],
                            selected_ultimate_by_uwy=context[
                                "selected_ultimate_by_uwy"
                            ],
                            force_recalc=False,
                        )
                    )
                except Exception as exc:
                    logging.error(
                        f"Failed to update reserving selection state: {exc}",
                        exc_info=True,
                    )
                    return (
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        no_update,
                        {"state": "error", "request_id": request_id, "error": str(exc)},
                        True,
                    )
                outputs = self._finalize_results_update(
                    results_payload=results_payload,
                    params=params,
                    current_payload=current_payload
                    if isinstance(current_payload, dict)
                    else None,
                    sync_ready=bool(sync_ready),
                    request_id=request_id,
                    model_changed=False,
                )
                total_elapsed_ms = (time.perf_counter() - callback_started) * 1000
                logging.info("Callback total completed in %.0f ms", total_elapsed_ms)
                return (
                    *outputs,
                    None,
                    True,
                    {"state": "idle", "request_id": request_id},
                    True,
                )

            debounce_seconds = 0.4 if context["source"] == "local" else 0.0
            debounce_request = {
                "request_id": int(request_id),
                "segment_key": self._get_segment_key(),
                "drop_store": context["drop_store"],
                "average": context["average"],
                "tail_attachment_age": context["tail_attachment_age"],
                "tail_projection_months": context["tail_projection_months"],
                "tail_curve": context["tail_curve"],
                "tail_fit_period_selection": context["tail_fit_period_selection"],
                "bf_apriori_by_uwy": context["bf_apriori_by_uwy"],
                "selected_ultimate_by_uwy": context["selected_ultimate_by_uwy"],
                "params": params,
                "due_at": time.time() + debounce_seconds,
            }
            triangle_output = no_update
            triangle_preview_output = no_update
            emergence_output = no_update
            status_payload = {"state": "editing", "request_id": request_id}
            if context["source"] == "local":
                try:
                    preview_result = self._run_triangle_preview_recalculation(
                        debounce_request
                    )
                    triangle_preview_output = preview_result.get("triangle_preview")
                except Exception as exc:
                    logging.error(
                        f"Failed to build chainladder preview: {exc}",
                        exc_info=True,
                    )
                    status_payload = {
                        "state": "error",
                        "request_id": request_id,
                        "error": str(exc),
                    }
            logging.info(
                "[recalc] scheduled background request=%s debounce_ms=%.0f",
                request_id,
                debounce_seconds * 1000,
            )
            total_elapsed_ms = (time.perf_counter() - callback_started) * 1000
            logging.info("Callback total completed in %.0f ms", total_elapsed_ms)
            return (
                no_update,
                no_update,
                triangle_output,
                triangle_preview_output,
                emergence_output,
                no_update,
                no_update,
                no_update,
                debounce_request,
                False,
                status_payload,
                True,
            )

        @self.app.callback(
            Output("recalc-debounce-store", "data", allow_duplicate=True),
            Output("recalc-debounce-interval", "disabled", allow_duplicate=True),
            Output("recalc-status-store", "data", allow_duplicate=True),
            Output("recalc-poll-interval", "disabled", allow_duplicate=True),
            Input("recalc-debounce-interval", "n_intervals"),
            State("recalc-debounce-store", "data"),
            prevent_initial_call=True,
        )
        def _queue_debounced_recalc(_n_intervals, debounce_request):
            if not isinstance(debounce_request, dict):
                return None, True, no_update, True

            try:
                due_at = float(debounce_request.get("due_at", 0.0))
            except (TypeError, ValueError):
                due_at = 0.0
            if time.time() < due_at:
                return no_update, False, no_update, True

            queue_status = self._background_recalc_service.submit(debounce_request)
            logging.info(
                "[recalc] queued background request=%s state=%s",
                debounce_request.get("request_id"),
                queue_status.get("state"),
            )
            return None, True, queue_status, False

        @self.app.callback(
            Output("results-store", "data", allow_duplicate=True),
            Output("results-table-store", "data", allow_duplicate=True),
            Output("triangle-base-figure", "data", allow_duplicate=True),
            Output("triangle-preview-store", "data", allow_duplicate=True),
            Output("emergence-plot", "figure", allow_duplicate=True),
            Output("sync-publish-message", "data", allow_duplicate=True),
            Output("session-save-store", "data", allow_duplicate=True),
            Output("session-save-interval", "disabled", allow_duplicate=True),
            Output("recalc-debounce-store", "data", allow_duplicate=True),
            Output("recalc-debounce-interval", "disabled", allow_duplicate=True),
            Output("recalc-status-store", "data", allow_duplicate=True),
            Output("recalc-poll-interval", "disabled", allow_duplicate=True),
            Input("recalc-poll-interval", "n_intervals"),
            State("results-store", "data"),
            State("sync-ready", "data"),
            prevent_initial_call=True,
        )
        def _poll_background_results(_n_intervals, current_payload, sync_ready):
            poll_state = self._background_recalc_service.poll()
            state = poll_state.get("state")
            if state in {"running", "queued"}:
                return (
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    poll_state,
                    False,
                )
            if state == "error":
                return (
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    poll_state,
                    True,
                )
            if state != "completed":
                return (
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    True,
                )

            job_result = poll_state.get("result") or {}
            job = job_result.get("job") or {}
            params = job.get("params") or {}
            request_id = job_result.get("request_id", job.get("request_id", 0))

            self._reserving = job_result["reserving"]
            self._reserving_service.set_reserving(self._reserving)
            self.emergence_pattern = job_result.get("emergence_pattern")
            self.triangle = job_result.get("triangle")
            self.incurred = job_result.get("incurred")
            self.premium = job_result.get("premium")
            self.results = job_result.get("results")

            outputs = self._finalize_results_update(
                results_payload=job_result.get("results_payload") or {},
                params=params,
                current_payload=current_payload
                if isinstance(current_payload, dict)
                else None,
                sync_ready=bool(sync_ready),
                request_id=request_id,
                model_changed=True,
                prefetched_triangle_figure=job_result.get("triangle_figure"),
                prefetched_emergence_figure=job_result.get("emergence_figure"),
            )
            return (
                *outputs,
                None,
                True,
                {"state": "idle", "request_id": request_id},
                True,
            )

        @self.app.callback(
            Output("session-save-store", "data", allow_duplicate=True),
            Output("session-save-interval", "disabled", allow_duplicate=True),
            Input("session-save-interval", "n_intervals"),
            State("session-save-store", "data"),
            prevent_initial_call=True,
        )
        def _flush_pending_session_save(_n_intervals, save_request):
            if not isinstance(save_request, dict):
                return None, True

            try:
                due_at = float(save_request.get("due_at", 0.0))
            except (TypeError, ValueError):
                due_at = 0.0
            if time.time() < due_at:
                return no_update, False

            self._session_sync_service.flush_pending_session_save(save_request)
            return None, True

        @self.app.callback(
            Output("average-method", "value"),
            Output("tail-method", "value"),
            Output("tail-projection-months", "value"),
            Output("bf-apriori-table", "data"),
            Input("params-store", "data"),
        )
        def _hydrate_controls(params):
            if not isinstance(params, dict):
                return (
                    self._default_average,
                    self._default_tail_curve,
                    self._default_tail_projection_months,
                    self._params_service.build_bf_apriori_rows(
                        self._default_bf_apriori_rows
                    ),
                )
            bf_rows = self._params_service.build_bf_apriori_rows(
                params.get("bf_apriori_by_uwy")
            )
            return (
                params.get("average", self._default_average),
                params.get("tail_curve", self._default_tail_curve),
                self._normalize_tail_projection_months_for_ui(
                    params.get(
                        "tail_projection_months",
                        self._default_tail_projection_months,
                    )
                ),
                bf_rows,
            )

        @self.app.callback(
            Output("results-view-store", "data"),
            Input("results-view-toggle", "n_clicks"),
            State("results-view-store", "data"),
            prevent_initial_call=True,
        )
        def _toggle_results_view(_n_clicks, current_mode):
            if current_mode == "relative":
                return "absolute"
            return "relative"

        @self.app.callback(
            Output("results-view-toggle-track", "style"),
            Output("results-view-toggle-knob", "style"),
            Output("results-view-mode-label", "children"),
            Input("results-view-store", "data"),
        )
        def _hydrate_results_view_toggle(mode):
            is_relative = mode == "relative"
            track_style = {
                "width": "42px",
                "height": "24px",
                "borderRadius": "999px",
                "backgroundColor": COLOR_ACCENT if is_relative else "#cbd5e1",
                "position": "relative",
                "transition": "background-color 0.2s ease",
                "display": "inline-block",
            }
            knob_style = {
                "width": "18px",
                "height": "18px",
                "borderRadius": "50%",
                "backgroundColor": "#ffffff",
                "position": "absolute",
                "top": "3px",
                "left": "21px" if is_relative else "3px",
                "boxShadow": "0 1px 4px rgba(0,0,0,0.22)",
                "transition": "left 0.2s ease",
            }
            mode_label = "Relative" if is_relative else "Absolute"
            return track_style, knob_style, mode_label

        @self.app.callback(
            Output("results-table", "columns"),
            Output("results-table", "data"),
            Output("results-table", "style_cell_conditional"),
            Output("results-table", "style_data_conditional"),
            Input("results-table-store", "data"),
            Input("results-store", "data"),
            Input("results-view-store", "data"),
        )
        def _hydrate_results_table(
            results_rows_store, results_payload, results_view_mode
        ):
            normalized_mode = (results_view_mode or "absolute").lower()
            rows = []
            if isinstance(results_rows_store, list):
                rows = results_rows_store
            if not rows:
                rows = self._build_results_table_rows(self.results)
            columns = self._build_results_table_columns(normalized_mode)
            cell_styles = self._build_results_style_cell_conditional(rows)
            base_styles = [
                {
                    "if": {"state": "active"},
                    "backgroundColor": "#ffffff",
                    "color": COLOR_TEXT,
                    "boxShadow": "none",
                    "outline": "none",
                },
                {
                    "if": {"state": "selected"},
                    "backgroundColor": "#ffffff",
                    "color": COLOR_TEXT,
                    "boxShadow": "none",
                    "outline": "none",
                },
            ]
            selected_mapping = self._default_selected_ultimate_by_uwy
            if isinstance(results_payload, dict):
                selected_mapping = self._params_service.build_selected_ultimate_by_uwy(
                    results_payload.get("selected_ultimate_by_uwy")
                )
            selection_styles = self._build_results_selection_styles(
                selected_mapping,
                normalized_mode,
            )
            return columns, rows, cell_styles, base_styles + selection_styles

        @self.app.callback(
            Output("results-table", "active_cell"),
            Input("params-store", "data"),
            prevent_initial_call=True,
        )
        def _clear_results_active_cell(_params):
            return None

        @self.app.callback(
            Output("finalize-status", "children"),
            Output("finalize-continue-button", "disabled"),
            Input("finalize-continue-button", "n_clicks"),
            State("params-store", "data"),
            State("results-store", "data"),
            prevent_initial_call=True,
        )
        def _finalize_and_continue(n_clicks, params_store_data, results_store_data):
            if not n_clicks:
                return no_update, no_update
            if self._controller is None:
                return "No interactive session controller configured.", False

            try:
                payload = self._build_finalize_payload(
                    params_store_data=params_store_data,
                    results_store_data=results_store_data,
                )
            except Exception as exc:
                logging.exception("Failed to finalize interactive session")
                self._controller.fail(str(exc))
                return f"Finalize failed: {exc}", False

            self._controller.finalize(payload)
            return "Finalized. You can continue in your Python script.", True

        @self.app.callback(
            Output("ave-data-store", "data"),
            Input("results-store", "data"),
            Input("active-tab", "data"),
            State("ave-data-store", "data"),
        )
        def _hydrate_ave_data(results_payload, active_tab, current_ave_data):
            if active_tab != "ave":
                return no_update
            if not isinstance(results_payload, dict):
                return self._reserving_service.build_empty_ave_payload()

            results_cache_key = results_payload.get("cache_key")
            if not results_cache_key:
                return self._reserving_service.build_empty_ave_payload()
            if (
                isinstance(current_ave_data, dict)
                and current_ave_data.get("cache_key") == results_cache_key
            ):
                return no_update

            return self._reserving_service.get_or_build_ave_payload(
                results_cache_key=str(results_cache_key),
                selected_ultimate_by_uwy=self._params_service.build_selected_ultimate_by_uwy(
                    results_payload.get("selected_ultimate_by_uwy")
                ),
            )

        @self.app.callback(
            Output("ave-valuation-selector", "options"),
            Output("ave-valuation-selector", "value"),
            Input("ave-data-store", "data"),
            State("ave-valuation-selector", "value"),
        )
        def _hydrate_ave_controls(ave_data, current_valuation):
            ave_data = ave_data or {}
            options = ave_data.get("options", [])
            valid_values = {option.get("value") for option in options}
            if current_valuation in valid_values:
                return options, current_valuation
            return options, ave_data.get("default_valuation")

        @self.app.callback(
            Output("ave-kpi-diff", "children"),
            Output("ave-kpi-expected", "children"),
            Output("ave-kpi-actual", "children"),
            Output("ave-origin-plot", "figure"),
            Output("ave-valuation-plot", "figure"),
            Input("ave-data-store", "data"),
            Input("ave-valuation-selector", "value"),
        )
        def _hydrate_ave_tab(ave_data, selected_valuation):
            ave_data = ave_data or {}
            origin_views = ave_data.get("origin_views", {})
            valuation_key = selected_valuation or ave_data.get("default_valuation")
            selected_view = origin_views.get(valuation_key, {})
            kpis = selected_view.get("kpis", {})

            diff_value = f"{float(kpis.get('diff_total', 0.0)):,.0f}"
            expected_value = f"{float(kpis.get('expected_total', 0.0)):,.0f}"
            actual_value = f"{float(kpis.get('actual_total', 0.0)):,.0f}"

            origin_figure = plot_ave_by_origin(
                ave_view=selected_view,
                title="Actual vs Expected by Underwriting Year",
                font_family=FONT_FAMILY,
                figure_font_size=FIGURE_FONT_SIZE,
                figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
                alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
                color_text=COLOR_TEXT,
                color_surface=COLOR_SURFACE,
                color_border=COLOR_BORDER,
            )
            valuation_figure = plot_ave_by_valuation(
                series_data=ave_data.get("series"),
                title="Actual vs Expected by Valuation Quarter",
                font_family=FONT_FAMILY,
                figure_font_size=FIGURE_FONT_SIZE,
                figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
                alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
                color_text=COLOR_TEXT,
                color_surface=COLOR_SURFACE,
                color_border=COLOR_BORDER,
            )
            return (
                diff_value,
                expected_value,
                actual_value,
                origin_figure,
                valuation_figure,
            )

        @self.app.callback(
            Output("data-view-store", "data"),
            Input("data-view-toggle", "n_clicks"),
            State("data-view-store", "data"),
            prevent_initial_call=True,
        )
        def _toggle_data_view(_n_clicks, current_mode):
            if current_mode == "incremental":
                return "cumulative"
            return "incremental"

        @self.app.callback(
            Output("data-view-toggle-track", "style"),
            Output("data-view-toggle-knob", "style"),
            Output("data-view-mode-label", "children"),
            Input("data-view-store", "data"),
        )
        def _hydrate_data_view_toggle(mode):
            is_incremental = mode == "incremental"
            track_style = {
                "width": "42px",
                "height": "24px",
                "borderRadius": "999px",
                "backgroundColor": COLOR_ACCENT if is_incremental else "#cbd5e1",
                "position": "relative",
                "transition": "background-color 0.2s ease",
                "display": "inline-block",
            }
            knob_style = {
                "width": "18px",
                "height": "18px",
                "borderRadius": "50%",
                "backgroundColor": "#ffffff",
                "position": "absolute",
                "top": "3px",
                "left": "21px" if is_incremental else "3px",
                "boxShadow": "0 1px 4px rgba(0,0,0,0.22)",
                "transition": "left 0.2s ease",
            }
            mode_label = "Incremental" if is_incremental else "Cumulative"
            return track_style, knob_style, mode_label

        @self.app.callback(
            Output("data-triangle-view", "figure"),
            Input("data-metric-selector", "value"),
            Input("data-divisor-selector", "value"),
            Input("data-view-store", "data"),
        )
        def _update_data_triangle(metric, divisor, triangle_view):
            metric_value = metric or "incurred"
            divisor_value = divisor or "none"
            view_value = triangle_view or "cumulative"
            triangle_df, weights_df, ratio_mode = self._build_data_tab_display(
                metric_value,
                view_value,
                divisor_value,
            )
            title_map = {
                "incurred": "Data Triangle - Incurred",
                "paid": "Data Triangle - Paid",
                "outstanding": "Data Triangle - Outstanding (Incurred - Paid)",
                "premium": "Data Triangle - Premium",
            }
            divisor_map = {
                "incurred": "Incurred",
                "paid": "Paid",
                "outstanding": "Outstanding",
                "premium": "Premium",
                "none": "None",
            }
            view_label = "Incremental" if view_value == "incremental" else "Cumulative"
            base_title = title_map.get(metric_value, "Data Triangle - Incurred")
            if divisor_value != "none":
                base_title = (
                    f"{base_title} / {divisor_map.get(divisor_value, 'Unknown')}"
                )
            return plot_data_triangle_table(
                triangle_df=triangle_df,
                title=f"{base_title} ({view_label})",
                weights_df=weights_df,
                ratio_mode=ratio_mode,
                font_family=FONT_FAMILY,
                figure_font_size=FIGURE_FONT_SIZE,
                figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
                table_header_font_size=TABLE_HEADER_FONT_SIZE,
                table_cell_font_size=TABLE_CELL_FONT_SIZE,
                alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
                color_text=COLOR_TEXT,
                color_surface=COLOR_SURFACE,
                color_border=COLOR_BORDER,
            )

    def _create_layout(self):
        """
        Create the Dash layout for the dashboard with tabbed interface.
        Tab 1: Triangle heatmap
        Tab 2: Emergence pattern

        Returns:
            Dash html.Div component
        """
        self._load_session_defaults()
        tail_projection_options = self._build_tail_projection_options()
        results_payload = self._reserving_service.build_results_payload(
            drop_store=self._default_drop_store,
            average=self._default_average,
            tail_attachment_age=self._default_tail_attachment_age,
            tail_projection_months=self._default_tail_projection_months,
            tail_curve=self._default_tail_curve,
            tail_fit_period_selection=self._default_tail_fit_period_selection,
            bf_apriori_by_uwy=self._params_service.bf_rows_to_mapping(
                self._default_bf_apriori_rows
            ),
            selected_ultimate_by_uwy=self._default_selected_ultimate_by_uwy,
        )
        initial_triangle_figure, initial_emergence_figure = (
            self._reserving_service.get_or_build_visual_payload(
                drop_store=self._default_drop_store,
                average=self._default_average,
                tail_attachment_age=self._default_tail_attachment_age,
                tail_projection_months=self._default_tail_projection_months,
                tail_curve=self._default_tail_curve,
                tail_fit_period_selection=self._default_tail_fit_period_selection,
            )
        )
        results_payload["figure_version"] = 0
        initial_sync_version = 0
        if self._config is not None:
            initial_sync_version = self._config.get_sync_version()
        results_payload["sync_version"] = initial_sync_version
        initial_results_rows = results_payload.get("results_table_rows", [])
        initial_results_store = results_payload.copy()
        initial_results_store.pop("results_table_rows", None)
        segment_key = self._get_segment_key()
        existing_payload = _LIVE_RESULTS_BY_SEGMENT.get(segment_key)
        if existing_payload:
            initial_results_store = existing_payload
        _LIVE_RESULTS_BY_SEGMENT[segment_key] = initial_results_store
        initial_data_triangle, initial_data_weights, initial_ratio_mode = (
            self._build_data_tab_display(
                "incurred",
                "cumulative",
                "none",
            )
        )
        initial_bf_apriori_rows = self._params_service.build_bf_apriori_rows(
            self._default_bf_apriori_rows
        )
        initial_results_cache_key = initial_results_store.get("cache_key")
        try:
            if initial_results_cache_key:
                initial_ave_data = self._reserving_service.get_or_build_ave_payload(
                    results_cache_key=str(initial_results_cache_key),
                    selected_ultimate_by_uwy=self._params_service.build_selected_ultimate_by_uwy(
                        initial_results_store.get("selected_ultimate_by_uwy")
                    ),
                )
            else:
                initial_ave_data = self._reserving_service.build_empty_ave_payload()
        except Exception:
            logging.exception("Failed to prebuild AvE payload for initial layout")
            initial_ave_data = self._reserving_service.build_empty_ave_payload()
        initial_ave_valuation = initial_ave_data.get("default_valuation")
        initial_ave_view = initial_ave_data.get("origin_views", {}).get(
            initial_ave_valuation,
            {},
        )
        return html.Div(
            [
                dcc.Location(id="page-location", refresh=False),
                dcc.Store(id="params-store", data=None),
                dcc.Store(id="results-store", data=initial_results_store),
                dcc.Store(
                    id="results-table-store",
                    data=initial_results_rows,
                ),
                dcc.Store(id="ave-data-store", data=initial_ave_data),
                dcc.Store(id="triangle-preview-store", data=None),
                dcc.Store(
                    id="triangle-base-figure",
                    data={
                        "figure": initial_triangle_figure,
                        "figure_version": initial_results_store.get(
                            "figure_version", 0
                        ),
                    },
                ),
                dcc.Store(id="triangle-overlay-signature", data=None),
                dcc.Store(id="data-view-store", data="cumulative"),
                dcc.Store(id="results-view-store", data="absolute"),
                dcc.Store(id="active-tab", data="data"),
                dcc.Store(id="sidebar-collapsed", data=False),
                dcc.Store(id="sync-user-key", data=segment_key),
                dcc.Store(id="sync-tab-id", data=""),
                dcc.Store(id="sync-ready", data=False),
                dcc.Store(id="sync-publish-message", data=None),
                dcc.Store(id="session-save-store", data=None),
                dcc.Store(id="recalc-debounce-store", data=None),
                dcc.Store(id="recalc-status-store", data={"state": "idle"}),
                dcc.Interval(
                    id="session-save-interval",
                    interval=250,
                    disabled=True,
                    n_intervals=0,
                ),
                dcc.Interval(
                    id="recalc-debounce-interval",
                    interval=100,
                    disabled=True,
                    n_intervals=0,
                ),
                dcc.Interval(
                    id="recalc-poll-interval",
                    interval=250,
                    disabled=True,
                    n_intervals=0,
                ),
                dcc.Input(
                    id="sync-inbox",
                    type="text",
                    value="",
                    style={"display": "none"},
                ),
                html.Div(id="sync-publish-signal", style={"display": "none"}),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    "reserving-studio",
                                    id="sidebar-title",
                                    style={
                                        "fontWeight": 700,
                                        "fontSize": "18px",
                                        "marginBottom": "20px",
                                        "textAlign": "left",
                                        "color": COLOR_TEXT,
                                        "letterSpacing": "0.3px",
                                        "fontFamily": '"JetBrainsMono Nerd Font", "FiraCode Nerd Font", "Hack Nerd Font", monospace',
                                    },
                                ),
                                html.Div(
                                    [
                                        html.Button(id="nav-data", n_clicks=0),
                                        html.Button(id="nav-chainladder", n_clicks=0),
                                        html.Button(id="nav-ave", n_clicks=0),
                                        html.Button(id="nav-bf", n_clicks=0),
                                        html.Button(id="nav-results", n_clicks=0),
                                    ],
                                    id="nav-stack",
                                ),
                                html.Button(
                                    id="sidebar-toggle",
                                    n_clicks=0,
                                ),
                            ],
                            id="sidebar",
                        ),
                        html.Div(
                            [
                                html.Div(
                                    id="recalc-status-banner",
                                    style={
                                        "display": "none",
                                        "marginBottom": "14px",
                                        "padding": "10px 14px",
                                        "border": f"1px solid {COLOR_BORDER}",
                                        "background": COLOR_ACCENT_SOFT,
                                        "color": COLOR_TEXT,
                                        "borderRadius": RADIUS_MD,
                                        "fontSize": "13px",
                                        "fontWeight": 600,
                                    },
                                ),
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Label(
                                                                    "Triangle metric",
                                                                    style={
                                                                        "fontWeight": 600,
                                                                        "marginBottom": "6px",
                                                                        "display": "block",
                                                                    },
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="data-metric-selector",
                                                                    options=[
                                                                        {
                                                                            "label": "Incurred",
                                                                            "value": "incurred",
                                                                        },
                                                                        {
                                                                            "label": "Paid",
                                                                            "value": "paid",
                                                                        },
                                                                        {
                                                                            "label": "Outstanding",
                                                                            "value": "outstanding",
                                                                        },
                                                                        {
                                                                            "label": "Premium",
                                                                            "value": "premium",
                                                                        },
                                                                    ],
                                                                    value="incurred",
                                                                    clearable=False,
                                                                    style={
                                                                        "width": "260px"
                                                                    },
                                                                ),
                                                            ]
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Label(
                                                                    "Triangle view",
                                                                    style={
                                                                        "fontWeight": 600,
                                                                        "marginBottom": "6px",
                                                                        "display": "block",
                                                                    },
                                                                ),
                                                                html.Div(
                                                                    [
                                                                        html.Button(
                                                                            html.Div(
                                                                                id="data-view-toggle-track",
                                                                                children=[
                                                                                    html.Div(
                                                                                        id="data-view-toggle-knob"
                                                                                    )
                                                                                ],
                                                                                style={
                                                                                    "width": "42px",
                                                                                    "height": "24px",
                                                                                    "borderRadius": "999px",
                                                                                    "backgroundColor": "#cbd5e1",
                                                                                    "position": "relative",
                                                                                    "display": "inline-block",
                                                                                },
                                                                            ),
                                                                            id="data-view-toggle",
                                                                            n_clicks=0,
                                                                            style={
                                                                                "border": "none",
                                                                                "background": "transparent",
                                                                                "padding": "0",
                                                                                "cursor": "pointer",
                                                                            },
                                                                        ),
                                                                        html.Span(
                                                                            "Cumulative",
                                                                            id="data-view-mode-label",
                                                                            style={
                                                                                "color": COLOR_TEXT,
                                                                                "fontSize": "14px",
                                                                            },
                                                                        ),
                                                                    ],
                                                                    style={
                                                                        "display": "flex",
                                                                        "alignItems": "center",
                                                                        "gap": "10px",
                                                                        "marginTop": "4px",
                                                                    },
                                                                ),
                                                            ]
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Label(
                                                                    "In relation to",
                                                                    style={
                                                                        "fontWeight": 600,
                                                                        "marginBottom": "6px",
                                                                        "display": "block",
                                                                    },
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="data-divisor-selector",
                                                                    options=[
                                                                        {
                                                                            "label": "None",
                                                                            "value": "none",
                                                                        },
                                                                        {
                                                                            "label": "Incurred",
                                                                            "value": "incurred",
                                                                        },
                                                                        {
                                                                            "label": "Paid",
                                                                            "value": "paid",
                                                                        },
                                                                        {
                                                                            "label": "Outstanding",
                                                                            "value": "outstanding",
                                                                        },
                                                                        {
                                                                            "label": "Premium",
                                                                            "value": "premium",
                                                                        },
                                                                    ],
                                                                    value="none",
                                                                    clearable=False,
                                                                    style={
                                                                        "width": "200px"
                                                                    },
                                                                ),
                                                            ]
                                                        ),
                                                    ],
                                                    style={
                                                        "marginTop": "14px",
                                                        "display": "flex",
                                                        "gap": "24px",
                                                        "alignItems": "flex-end",
                                                        "flexWrap": "wrap",
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        dcc.Graph(
                                                            id="data-triangle-view",
                                                            figure=plot_data_triangle_table(
                                                                triangle_df=initial_data_triangle,
                                                                title="Data Triangle - Incurred (Cumulative)",
                                                                weights_df=initial_data_weights,
                                                                ratio_mode=initial_ratio_mode,
                                                                font_family=FONT_FAMILY,
                                                                figure_font_size=FIGURE_FONT_SIZE,
                                                                figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
                                                                table_header_font_size=TABLE_HEADER_FONT_SIZE,
                                                                table_cell_font_size=TABLE_CELL_FONT_SIZE,
                                                                alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
                                                                color_text=COLOR_TEXT,
                                                                color_surface=COLOR_SURFACE,
                                                                color_border=COLOR_BORDER,
                                                            ),
                                                            config={
                                                                "displayModeBar": False,
                                                                "responsive": False,
                                                            },
                                                            style={"width": "100%"},
                                                        )
                                                    ],
                                                    style={
                                                        "marginTop": "16px",
                                                        "background": COLOR_SURFACE,
                                                        "border": f"1px solid {COLOR_BORDER}",
                                                        "borderRadius": RADIUS_LG,
                                                        "padding": "8px",
                                                        "boxShadow": SHADOW_SOFT,
                                                        "overflowX": "auto",
                                                    },
                                                ),
                                            ],
                                            id="tab-data",
                                            style={
                                                "display": "block",
                                                "background": COLOR_SURFACE,
                                                "border": f"1px solid {COLOR_BORDER}",
                                                "borderRadius": RADIUS_LG,
                                                "padding": "16px",
                                                "boxShadow": SHADOW_SOFT,
                                            },
                                        ),
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Label(
                                                                    "Average method"
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="average-method",
                                                                    options=[
                                                                        {
                                                                            "label": "Volume",
                                                                            "value": "volume",
                                                                        },
                                                                        {
                                                                            "label": "Simple",
                                                                            "value": "simple",
                                                                        },
                                                                    ],
                                                                    value=self._default_average,
                                                                    clearable=False,
                                                                    style={
                                                                        "width": "100%"
                                                                    },
                                                                ),
                                                            ],
                                                            style={"minWidth": "200px"},
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Label(
                                                                    "Tail method"
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="tail-method",
                                                                    options=[
                                                                        {
                                                                            "label": "Weibull",
                                                                            "value": "weibull",
                                                                        },
                                                                        {
                                                                            "label": "Exponential",
                                                                            "value": "exponential",
                                                                        },
                                                                        {
                                                                            "label": "Inverse power",
                                                                            "value": "inverse_power",
                                                                        },
                                                                    ],
                                                                    value=self._default_tail_curve,
                                                                    clearable=False,
                                                                    style={
                                                                        "width": "100%"
                                                                    },
                                                                ),
                                                            ],
                                                            style={"minWidth": "200px"},
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Label(
                                                                    "Tail length (months)"
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="tail-projection-months",
                                                                    options=tail_projection_options,
                                                                    value=self._default_tail_projection_months,
                                                                    clearable=False,
                                                                    style={
                                                                        "width": "100%"
                                                                    },
                                                                ),
                                                            ],
                                                            style={"minWidth": "200px"},
                                                        ),
                                                    ],
                                                    style={
                                                        "display": "grid",
                                                        "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))",
                                                        "gap": "16px",
                                                        "marginBottom": "16px",
                                                        "background": COLOR_SURFACE,
                                                        "border": f"1px solid {COLOR_BORDER}",
                                                        "borderRadius": RADIUS_LG,
                                                        "padding": "16px",
                                                        "boxShadow": SHADOW_SOFT,
                                                        "width": "100%",
                                                        "maxWidth": "100%",
                                                        "boxSizing": "border-box",
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                dcc.Graph(
                                                                    id="triangle-heatmap",
                                                                    figure=initial_triangle_figure,
                                                                    config={
                                                                        "scrollZoom": False,
                                                                        "doubleClick": False,
                                                                        "displayModeBar": False,
                                                                        "responsive": False,
                                                                    },
                                                                    style={
                                                                        "width": "100%",
                                                                        "overflowX": "scroll",
                                                                        "overflowY": "hidden",
                                                                    },
                                                                )
                                                            ],
                                                            style={
                                                                "width": "100%",
                                                                "overflowX": "auto",
                                                                "background": COLOR_SURFACE,
                                                                "border": f"1px solid {COLOR_BORDER}",
                                                                "borderRadius": RADIUS_LG,
                                                                "padding": "8px",
                                                                "boxShadow": SHADOW_SOFT,
                                                                "maxWidth": "100%",
                                                                "boxSizing": "border-box",
                                                            },
                                                        ),
                                                        html.Div(
                                                            [
                                                                dcc.Graph(
                                                                    id="emergence-plot",
                                                                    figure=initial_emergence_figure,
                                                                    config={
                                                                        "responsive": False
                                                                    },
                                                                    style={
                                                                        "width": "100%"
                                                                    },
                                                                )
                                                            ],
                                                            style={
                                                                "width": "100%",
                                                                "background": COLOR_SURFACE,
                                                                "border": f"1px solid {COLOR_BORDER}",
                                                                "borderRadius": RADIUS_LG,
                                                                "padding": "8px",
                                                                "boxShadow": SHADOW_SOFT,
                                                                "marginTop": "16px",
                                                                "maxWidth": "100%",
                                                                "boxSizing": "border-box",
                                                            },
                                                        ),
                                                    ],
                                                ),
                                            ],
                                            id="tab-chainladder",
                                            style={"display": "none"},
                                        ),
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Label(
                                                                    "Valuation quarter",
                                                                    style={
                                                                        "fontWeight": 600,
                                                                        "marginBottom": "6px",
                                                                        "display": "block",
                                                                    },
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="ave-valuation-selector",
                                                                    options=initial_ave_data.get(
                                                                        "options", []
                                                                    ),
                                                                    value=initial_ave_valuation,
                                                                    clearable=False,
                                                                    style={
                                                                        "width": "220px"
                                                                    },
                                                                ),
                                                            ]
                                                        ),
                                                    ],
                                                    style={
                                                        "display": "flex",
                                                        "gap": "16px",
                                                        "marginBottom": "16px",
                                                        "flexWrap": "wrap",
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Div(
                                                                    "AvE overall",
                                                                    style={
                                                                        "fontSize": "13px",
                                                                        "color": COLOR_MUTED,
                                                                    },
                                                                ),
                                                                html.Div(
                                                                    f"{float(initial_ave_view.get('kpis', {}).get('diff_total', 0.0)):,.0f}",
                                                                    id="ave-kpi-diff",
                                                                    style={
                                                                        "fontSize": "28px",
                                                                        "fontWeight": 700,
                                                                        "marginTop": "6px",
                                                                    },
                                                                ),
                                                            ],
                                                            style={
                                                                "background": COLOR_SURFACE,
                                                                "border": f"1px solid {COLOR_BORDER}",
                                                                "borderRadius": RADIUS_MD,
                                                                "padding": "16px",
                                                                "boxShadow": SHADOW_SOFT,
                                                            },
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Div(
                                                                    "Expected total",
                                                                    style={
                                                                        "fontSize": "13px",
                                                                        "color": COLOR_MUTED,
                                                                    },
                                                                ),
                                                                html.Div(
                                                                    f"{float(initial_ave_view.get('kpis', {}).get('expected_total', 0.0)):,.0f}",
                                                                    id="ave-kpi-expected",
                                                                    style={
                                                                        "fontSize": "28px",
                                                                        "fontWeight": 700,
                                                                        "marginTop": "6px",
                                                                    },
                                                                ),
                                                            ],
                                                            style={
                                                                "background": COLOR_SURFACE,
                                                                "border": f"1px solid {COLOR_BORDER}",
                                                                "borderRadius": RADIUS_MD,
                                                                "padding": "16px",
                                                                "boxShadow": SHADOW_SOFT,
                                                            },
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Div(
                                                                    "Actual total",
                                                                    style={
                                                                        "fontSize": "13px",
                                                                        "color": COLOR_MUTED,
                                                                    },
                                                                ),
                                                                html.Div(
                                                                    f"{float(initial_ave_view.get('kpis', {}).get('actual_total', 0.0)):,.0f}",
                                                                    id="ave-kpi-actual",
                                                                    style={
                                                                        "fontSize": "28px",
                                                                        "fontWeight": 700,
                                                                        "marginTop": "6px",
                                                                    },
                                                                ),
                                                            ],
                                                            style={
                                                                "background": COLOR_SURFACE,
                                                                "border": f"1px solid {COLOR_BORDER}",
                                                                "borderRadius": RADIUS_MD,
                                                                "padding": "16px",
                                                                "boxShadow": SHADOW_SOFT,
                                                            },
                                                        ),
                                                    ],
                                                    style={
                                                        "display": "grid",
                                                        "gridTemplateColumns": "repeat(auto-fit, minmax(200px, 1fr))",
                                                        "gap": "12px",
                                                        "marginBottom": "16px",
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        dcc.Graph(
                                                            id="ave-origin-plot",
                                                            figure=plot_ave_by_origin(
                                                                ave_view=initial_ave_view,
                                                                title="Actual vs Expected by Underwriting Year",
                                                                font_family=FONT_FAMILY,
                                                                figure_font_size=FIGURE_FONT_SIZE,
                                                                figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
                                                                alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
                                                                color_text=COLOR_TEXT,
                                                                color_surface=COLOR_SURFACE,
                                                                color_border=COLOR_BORDER,
                                                            ),
                                                            config={
                                                                "displayModeBar": False,
                                                                "responsive": False,
                                                            },
                                                            style={"width": "100%"},
                                                        )
                                                    ],
                                                    style={
                                                        "background": COLOR_SURFACE,
                                                        "border": f"1px solid {COLOR_BORDER}",
                                                        "borderRadius": RADIUS_LG,
                                                        "padding": "8px",
                                                        "boxShadow": SHADOW_SOFT,
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        dcc.Graph(
                                                            id="ave-valuation-plot",
                                                            figure=plot_ave_by_valuation(
                                                                series_data=initial_ave_data.get(
                                                                    "series"
                                                                ),
                                                                title="Actual vs Expected by Valuation Quarter",
                                                                font_family=FONT_FAMILY,
                                                                figure_font_size=FIGURE_FONT_SIZE,
                                                                figure_title_font_size=FIGURE_TITLE_FONT_SIZE,
                                                                alert_annotation_font_size=ALERT_ANNOTATION_FONT_SIZE,
                                                                color_text=COLOR_TEXT,
                                                                color_surface=COLOR_SURFACE,
                                                                color_border=COLOR_BORDER,
                                                            ),
                                                            config={
                                                                "displayModeBar": False,
                                                                "responsive": False,
                                                            },
                                                            style={"width": "100%"},
                                                        )
                                                    ],
                                                    style={
                                                        "background": COLOR_SURFACE,
                                                        "border": f"1px solid {COLOR_BORDER}",
                                                        "borderRadius": RADIUS_LG,
                                                        "padding": "8px",
                                                        "boxShadow": SHADOW_SOFT,
                                                        "marginTop": "16px",
                                                    },
                                                ),
                                            ],
                                            id="tab-ave",
                                            style={"display": "none"},
                                        ),
                                        html.Div(
                                            [
                                                html.H3(
                                                    "Bornhuetter-Ferguson",
                                                    style={
                                                        "marginTop": "0",
                                                        "fontFamily": FONT_FAMILY,
                                                        "color": COLOR_TEXT,
                                                        "fontWeight": 600,
                                                        "fontSize": "18px",
                                                    },
                                                ),
                                                html.P(
                                                    "Set expected loss ratios by underwriting year. These values are applied through the BF exposure input.",
                                                    style={
                                                        "marginTop": "6px",
                                                        "color": COLOR_MUTED,
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        dash_table.DataTable(
                                                            id="bf-apriori-table",
                                                            columns=[
                                                                {
                                                                    "name": "Underwriting year",
                                                                    "id": "uwy",
                                                                    "editable": False,
                                                                },
                                                                {
                                                                    "name": "Expected loss ratio",
                                                                    "id": "apriori",
                                                                    "type": "text",
                                                                    "presentation": "input",
                                                                    "editable": True,
                                                                },
                                                            ],
                                                            data=initial_bf_apriori_rows,
                                                            editable=True,
                                                            row_deletable=False,
                                                            style_as_list_view=True,
                                                            css=[
                                                                {
                                                                    "selector": ".dash-spreadsheet td input",
                                                                    "rule": "text-align: left; caret-color: #1f2a37; width: 100%; border: 0; background: transparent;",
                                                                },
                                                                {
                                                                    "selector": ".dash-spreadsheet td input:focus",
                                                                    "rule": "outline: none;",
                                                                },
                                                                {
                                                                    "selector": ".dash-spreadsheet td",
                                                                    "rule": "cursor: text;",
                                                                },
                                                            ],
                                                            style_table={
                                                                "overflowX": "auto",
                                                                "maxWidth": "560px",
                                                            },
                                                            style_header={
                                                                "fontWeight": 600,
                                                                "backgroundColor": "#f2f5f9",
                                                                "border": f"1px solid {COLOR_BORDER}",
                                                                "fontFamily": FONT_FAMILY,
                                                                "fontSize": f"{TABLE_HEADER_FONT_SIZE}px",
                                                            },
                                                            style_cell={
                                                                "padding": "8px",
                                                                "fontFamily": FONT_FAMILY,
                                                                "fontSize": f"{TABLE_CELL_FONT_SIZE}px",
                                                                "border": f"1px solid {COLOR_BORDER}",
                                                                "textAlign": "left",
                                                            },
                                                            style_data={
                                                                "backgroundColor": COLOR_SURFACE,
                                                            },
                                                            style_cell_conditional=[
                                                                {
                                                                    "if": {
                                                                        "column_id": "uwy"
                                                                    },
                                                                    "width": "50%",
                                                                },
                                                                {
                                                                    "if": {
                                                                        "column_id": "apriori"
                                                                    },
                                                                    "width": "50%",
                                                                },
                                                            ],
                                                        )
                                                    ],
                                                    style={
                                                        "marginTop": "14px",
                                                        "background": COLOR_SURFACE,
                                                        "border": f"1px solid {COLOR_BORDER}",
                                                        "borderRadius": RADIUS_LG,
                                                        "padding": "12px",
                                                        "boxShadow": SHADOW_SOFT,
                                                        "maxWidth": "620px",
                                                    },
                                                ),
                                            ],
                                            id="tab-bf",
                                            style={
                                                "display": "none",
                                                "background": COLOR_SURFACE,
                                                "border": f"1px solid {COLOR_BORDER}",
                                                "borderRadius": RADIUS_LG,
                                                "padding": "16px",
                                                "boxShadow": SHADOW_SOFT,
                                            },
                                        ),
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Label(
                                                            "Results view",
                                                            style={
                                                                "fontWeight": 600,
                                                                "marginBottom": "6px",
                                                                "display": "block",
                                                            },
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Button(
                                                                    html.Div(
                                                                        id="results-view-toggle-track",
                                                                        children=[
                                                                            html.Div(
                                                                                id="results-view-toggle-knob"
                                                                            )
                                                                        ],
                                                                        style={
                                                                            "width": "42px",
                                                                            "height": "24px",
                                                                            "borderRadius": "999px",
                                                                            "backgroundColor": "#cbd5e1",
                                                                            "position": "relative",
                                                                            "display": "inline-block",
                                                                        },
                                                                    ),
                                                                    id="results-view-toggle",
                                                                    n_clicks=0,
                                                                    style={
                                                                        "border": "none",
                                                                        "background": "transparent",
                                                                        "padding": "0",
                                                                        "cursor": "pointer",
                                                                    },
                                                                ),
                                                                html.Span(
                                                                    "Absolute",
                                                                    id="results-view-mode-label",
                                                                    style={
                                                                        "color": COLOR_TEXT,
                                                                        "fontSize": "14px",
                                                                    },
                                                                ),
                                                            ],
                                                            style={
                                                                "display": "flex",
                                                                "alignItems": "center",
                                                                "gap": "10px",
                                                                "marginTop": "4px",
                                                            },
                                                        ),
                                                    ],
                                                    style={"marginBottom": "12px"},
                                                ),
                                                html.Div(
                                                    [
                                                        html.Button(
                                                            "Finalize & Continue",
                                                            id="finalize-continue-button",
                                                            n_clicks=0,
                                                            style={
                                                                "padding": "8px 12px",
                                                                "background": COLOR_ACCENT,
                                                                "color": "#ffffff",
                                                                "border": "none",
                                                                "borderRadius": RADIUS_MD,
                                                                "fontWeight": 600,
                                                                "cursor": "pointer",
                                                            },
                                                        ),
                                                        html.Span(
                                                            "",
                                                            id="finalize-status",
                                                            style={
                                                                "fontSize": "13px",
                                                                "color": COLOR_MUTED,
                                                            },
                                                        ),
                                                    ],
                                                    style={
                                                        "display": "flex",
                                                        "alignItems": "center",
                                                        "gap": "12px",
                                                        "marginBottom": "12px",
                                                        "flexWrap": "wrap",
                                                    },
                                                ),
                                                dash_table.DataTable(
                                                    id="results-table",
                                                    columns=self._build_results_table_columns(
                                                        "absolute"
                                                    ),
                                                    data=results_payload.get(
                                                        "results_table_rows", []
                                                    ),
                                                    sort_action="native",
                                                    css=[
                                                        {
                                                            "selector": ".dash-spreadsheet-container table",
                                                            "rule": "border-collapse: collapse; border-spacing: 0;",
                                                        },
                                                        {
                                                            "selector": ".dash-spreadsheet td.dash-cell.cell--selected, .dash-spreadsheet td.dash-cell.focused",
                                                            "rule": "background-color: #ffffff !important; color: inherit !important; box-shadow: none !important; outline: none !important;",
                                                        },
                                                        {
                                                            "selector": ".dash-spreadsheet td.dash-cell:focus, .dash-spreadsheet td.dash-cell.cell--selected.focused",
                                                            "rule": "box-shadow: none !important; outline: none !important;",
                                                        },
                                                    ],
                                                    style_as_list_view=False,
                                                    style_table={"overflowX": "auto"},
                                                    style_header={
                                                        "fontWeight": 600,
                                                        "backgroundColor": "#f2f5f9",
                                                        "border": f"1px solid {COLOR_BORDER}",
                                                        "fontFamily": FONT_FAMILY,
                                                        "fontSize": f"{TABLE_HEADER_FONT_SIZE}px",
                                                        "textAlign": "center",
                                                    },
                                                    style_cell={
                                                        "padding": "8px",
                                                        "fontFamily": FONT_FAMILY,
                                                        "fontSize": f"{TABLE_CELL_FONT_SIZE}px",
                                                        "border": f"1px solid {COLOR_BORDER}",
                                                        "textAlign": "right",
                                                        "minWidth": "110px",
                                                        "whiteSpace": "nowrap",
                                                    },
                                                    style_data={
                                                        "backgroundColor": COLOR_SURFACE,
                                                    },
                                                    style_cell_conditional=self._build_results_style_cell_conditional(
                                                        results_payload.get(
                                                            "results_table_rows",
                                                            [],
                                                        )
                                                    ),
                                                ),
                                            ],
                                            id="tab-results",
                                            style={
                                                "width": "100%",
                                                "display": "none",
                                                "background": COLOR_SURFACE,
                                                "border": f"1px solid {COLOR_BORDER}",
                                                "borderRadius": RADIUS_LG,
                                                "padding": "12px",
                                                "boxShadow": SHADOW_SOFT,
                                            },
                                        ),
                                    ],
                                    style={
                                        "paddingRight": "8px",
                                        "fontFamily": FONT_FAMILY,
                                        "color": COLOR_TEXT,
                                        "width": "100%",
                                        "maxWidth": "100%",
                                        "minWidth": "0",
                                    },
                                ),
                            ],
                            style={
                                "flex": "1",
                                "padding": "16px",
                                "background": COLOR_BG,
                                "borderRadius": RADIUS_LG,
                                "boxShadow": SHADOW_SOFT,
                                "minWidth": "0",
                                "maxWidth": "100%",
                                "overflowX": "hidden",
                            },
                        ),
                    ],
                    style={
                        "display": "flex",
                        "gap": "16px",
                        "alignItems": "stretch",
                        "minHeight": "100vh",
                        "width": "100%",
                        "minWidth": "0",
                    },
                ),
            ],
            style={
                "padding": "10px",
                "width": "100%",
                "background": COLOR_BG,
                "overflowX": "hidden",
                "maxWidth": "100vw",
                "boxSizing": "border-box",
                "fontFamily": FONT_FAMILY,
                "color": COLOR_TEXT,
            },
        )

    def show(self, debug=False, port=8050):
        """
        Launch the dashboard server.

        Args:
            debug: Enable debug mode (default: False - to prevent reloading parent script)
            port: Port to run the server on (default: 8050)
        """
        self.app.layout = self._create_layout
        logging.info(f"Starting dashboard on http://127.0.0.1:{port}")
        self.app.run(debug=debug, port=port, use_reloader=False)
