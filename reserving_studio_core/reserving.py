"""
follow the workflow in ``https://chainladder-python.readthedocs.io/en/latest/user_guide/workflow.html``
"""

from reserving_studio_core.triangle import Triangle
import chainladder as cl
import pandas as pd
import logging
from typing import Any, Optional, Tuple, Literal


DEFAULT_BF_APRIORI = 0.6


class Reserving:
    def __init__(self, triangle: Triangle):
        self._triangle = triangle
        self.development = None
        self.tail = None
        self.bf = None
        self.result = None
        self.df_results = pd.DataFrame()
        self._triangle_transformed = None
        self._chainladder_result = None
        self._bornhuetter_result = None
        self._preview_dev = None
        self._preview_tail = None
        self._preview_chainladder_result = None
        self._preview_triangle_transformed = None
        self._bf_apriori_by_uwy: Optional[dict[str, float]] = None
        self._bf_fallback_apriori: float = DEFAULT_BF_APRIORI
        self._selected_ultimate_by_uwy: dict[str, str] = {}

    @staticmethod
    def _origin_to_uwy_label(origin: object) -> str:
        if hasattr(origin, "year"):
            return str(origin.year)
        origin_text = str(origin)
        if len(origin_text) >= 4 and origin_text[:4].isdigit():
            return origin_text[:4]
        return origin_text

    @staticmethod
    def _normalize_selected_method(method: object) -> str | None:
        value = str(method).strip().lower()
        if value in {"chainladder", "bornhuetter_ferguson"}:
            return value
        return None

    @staticmethod
    def _parse_cdf_label_to_age(label: object) -> int | None:
        try:
            text = str(label)
        except Exception:
            return None
        if "-" in text:
            text = text.split("-")[0]
        try:
            return int(text)
        except (TypeError, ValueError):
            return None

    def _get_latest_observed_valuation(self) -> pd.Timestamp:
        triangle = self._triangle.get_triangle()["incurred"]
        return pd.Timestamp(triangle.valuation_date).normalize()

    @staticmethod
    def _drop_ultimate_development_period(triangle: cl.Triangle) -> cl.Triangle:
        try:
            development = [str(value) for value in triangle.development.tolist()]
        except Exception:
            development = []
        if development and development[-1] == "9999":
            return triangle.iloc[..., :-1]
        return triangle

    @staticmethod
    def _filter_triangle_to_latest_valuation(
        triangle: cl.Triangle,
        latest_valuation: pd.Timestamp,
    ) -> cl.Triangle:
        return triangle[triangle.valuation.normalize() <= latest_valuation]

    def _expand_drop_origins(
        self,
        drop_origin: str | list[str] | None,
    ) -> list[tuple[str, int]]:
        if drop_origin is None:
            return []
        origin_values = [drop_origin] if isinstance(drop_origin, str) else drop_origin
        if not isinstance(origin_values, list):
            raise ValueError(
                f"drop_origin must be a string or list, got {type(drop_origin).__name__}"
            )

        normalized_origins: list[str] = []
        for i, origin in enumerate(origin_values):
            if not isinstance(origin, str):
                raise ValueError(
                    f"drop_origin[{i}] must be a string (origin), got {type(origin).__name__}"
                )
            if origin not in normalized_origins:
                normalized_origins.append(origin)

        raw_link_ratio = self._triangle.get_triangle().link_ratio["incurred"].to_frame()
        expanded: list[tuple[str, int]] = []
        for origin in normalized_origins:
            matching_index = next(
                (
                    index
                    for index in raw_link_ratio.index
                    if self._origin_to_uwy_label(index) == origin
                ),
                None,
            )
            if matching_index is None:
                continue
            for dev_label, value in raw_link_ratio.loc[matching_index].items():
                if pd.isna(value):
                    continue
                age = self._parse_cdf_label_to_age(dev_label)
                if age is None:
                    continue
                entry = (origin, age)
                if entry not in expanded:
                    expanded.append(entry)
        return expanded

    @staticmethod
    def _merge_drop_tuples(
        drop: list[tuple[str, int]] | None,
        expanded_drop_origin: list[tuple[str, int]],
    ) -> list[tuple[str, int]] | None:
        merged: list[tuple[str, int]] = []
        for item in (drop or []) + expanded_drop_origin:
            entry = (str(item[0]), int(item[1]))
            if entry not in merged:
                merged.append(entry)
        return merged or None

    def _get_selected_method_by_origin(
        self,
        selected_ultimate_by_uwy: Optional[dict[str, str]] = None,
    ) -> dict[object, str]:
        if self._chainladder_result is None or self._bornhuetter_result is None:
            raise ValueError("Reserving results not available. Call reserve() first.")

        selected_mapping_input: dict[str, str] = {}
        source_mapping = selected_ultimate_by_uwy or self._selected_ultimate_by_uwy
        for key, value in source_mapping.items():
            method = self._normalize_selected_method(value)
            if method is not None:
                selected_mapping_input[str(key)] = method

        origin_methods: dict[object, str] = {}
        for origin in self._chainladder_result.named_steps.model.full_triangle_[
            "incurred"
        ].origin:
            uwy_label = self._origin_to_uwy_label(origin)
            origin_methods[origin] = selected_mapping_input.get(
                uwy_label, "chainladder"
            )
        return origin_methods

    @staticmethod
    def _combine_triangles_by_origin(
        chainladder_triangle: cl.Triangle,
        bornhuetter_triangle: cl.Triangle,
        selected_methods: dict[object, str],
    ) -> cl.Triangle:
        triangle_parts: list[cl.Triangle] = []
        for origin in chainladder_triangle.origin:
            selected_method = selected_methods.get(origin, "chainladder")
            source_triangle = (
                bornhuetter_triangle
                if selected_method == "bornhuetter_ferguson"
                else chainladder_triangle
            )
            triangle_parts.append(source_triangle[source_triangle.origin == origin])
        return cl.concat(triangle_parts, axis=2)

    def set_development(
        self,
        average: str = "volume",
        drop: Optional[list] = None,
        drop_origin: str | list[str] | None = None,
        drop_valuation: Optional[list] = None,
    ):
        if average not in ("volume", "simple"):
            raise ValueError(f"average must be 'volume' or 'simple', got '{average}'")

        # validate drop format
        if drop is not None:
            for i, item in enumerate(drop):
                if not isinstance(item, tuple):
                    raise ValueError(
                        f"drop[{i}] must be a tuple, got {type(item).__name__}"
                    )
                if len(item) != 2:
                    raise ValueError(
                        f"drop[{i}] must have exactly 2 elements, got {len(item)}"
                    )
                if not isinstance(item[0], str):
                    raise ValueError(
                        f"drop[{i}][0] must be a string (origin), got {type(item[0]).__name__}"
                    )
                if not isinstance(item[1], int):
                    raise ValueError(
                        f"drop[{i}][1] must be an integer (development period), got {type(item[1]).__name__}"
                    )

        # Validate drop_valuation format
        if isinstance(drop_valuation, str):
            drop_valuation = [drop_valuation]
        if drop_valuation is not None:
            if not isinstance(drop_valuation, list):
                raise ValueError(
                    f"drop_valuation must be a list, got {type(drop_valuation).__name__}"
                )
            for i, year in enumerate(drop_valuation):
                if not isinstance(year, str):
                    raise ValueError(
                        f"drop_valuation[{i}] must be a string (year), got {type(year).__name__}"
                    )

        expanded_drop_origin = self._expand_drop_origins(drop_origin)
        merged_drop = self._merge_drop_tuples(drop, expanded_drop_origin)

        params: dict[str, Any] = {
            "average": average,
        }
        if merged_drop is not None:
            params["drop"] = merged_drop
        if drop_valuation is not None:
            params["drop_valuation"] = drop_valuation

        self.development = cl.Development(**params)  # type: ignore[call-arg]

    def set_tail(
        self,
        curve: str = "weibull",
        attachment_age: Optional[int] = None,
        extrap_periods: Optional[int] = None,
        projection_period: Optional[int] = None,
        fit_period: Optional[Tuple[int, Optional[int]]] = None,
    ):
        if curve not in ("exponential", "inverse_power", "weibull"):
            raise ValueError(
                f"curve is {curve}, but has to be: 'exponential', 'inverse_power' or 'weibull'"
            )
        params: dict[str, Any] = {
            "curve": curve,
        }

        # Only add optional parameters if they're not None
        if attachment_age is not None:
            params["attachment_age"] = attachment_age
        if fit_period is not None:
            params["fit_period"] = fit_period
        if extrap_periods is not None:
            params["extrap_periods"] = extrap_periods
        if projection_period is not None:
            params["projection_period"] = projection_period

        self.tail = cl.TailCurve(**params)  # type: ignore[call-arg]

    def set_bornhuetter_ferguson(self, apriori: float | dict[str, float] = 0.6):
        if isinstance(apriori, dict):
            if len(apriori) == 0:
                self._bf_apriori_by_uwy = None
                self._bf_fallback_apriori = DEFAULT_BF_APRIORI
                self.bf = cl.BornhuetterFerguson(apriori=DEFAULT_BF_APRIORI)
                return

            normalized: dict[str, float] = {}
            for origin, factor in apriori.items():
                key = str(origin)
                try:
                    factor_value = float(factor)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"apriori factor for origin '{key}' must be numeric, got {factor}"
                    )
                if pd.isna(factor_value):
                    raise ValueError(
                        f"apriori factor for origin '{key}' must not be NaN"
                    )
                if factor_value < 0:
                    raise ValueError(
                        f"apriori factor for origin '{key}' must be >= 0, got {factor_value}"
                    )
                normalized[key] = factor_value

            self._bf_apriori_by_uwy = normalized
            self._bf_fallback_apriori = DEFAULT_BF_APRIORI
            self.bf = cl.BornhuetterFerguson(apriori=1.0)
            return

        try:
            apriori_value = float(apriori)
        except (TypeError, ValueError):
            raise ValueError(f"apriori must be numeric, got {apriori}")

        if pd.isna(apriori_value):
            raise ValueError("apriori must not be NaN")
        if apriori_value < 0:
            raise ValueError(f"apriori must be >= 0, got {apriori_value}")

        self._bf_apriori_by_uwy = None
        self._bf_fallback_apriori = apriori_value
        self.bf = cl.BornhuetterFerguson(apriori=apriori_value)

    def reserve(
        self,
        final_ultimate: Literal["chainladder", "bornhuetter_ferguson"] = "chainladder",
        selected_ultimate_by_uwy: Optional[dict[str, str]] = None,
    ):
        if self.development is None:
            raise ValueError(
                "Development estimator not set. Call set_development() first."
            )
        if self.tail is None:
            raise ValueError("Tail estimator not set. Call set_tail() first.")
        if self.bf is None:
            raise ValueError(
                "Bornhuetter-Ferguson estimator not set. Call set_bornhuetter_ferguson() first."
            )

        incurred = self._triangle.get_triangle().latest_diagonal["incurred"].to_frame()
        premium = (
            self._triangle.get_triangle().latest_diagonal["Premium_selected"].to_frame()
        )

        chainladder = self.chainladder()
        bornhuetter = self.bornhuetter_ferguson()
        self._chainladder_result = chainladder
        self._bornhuetter_result = bornhuetter

        self._triangle_transformed = chainladder.named_steps.dev.fit_transform(
            self._triangle.get_triangle()
        )
        cl_model = chainladder.named_steps.model
        bf_model = bornhuetter.named_steps.model

        cl_ultimate = cl_model.ultimate_["incurred"].to_frame()
        bf_ultimate = bf_model.ultimate_["incurred"].to_frame()

        cl_ultimate.columns = premium.columns
        bf_ultimate.columns = premium.columns

        # logging.info(f"Premium: /n{premium}")
        # logging.info(f"Cl ultimate: /n{cl_ultimate}")

        cl_loss_ratio = cl_ultimate / premium
        bf_loss_ratio = bf_ultimate / premium

        # logging.info(f"CL ultimates: {cl_ultimate}")
        # logging.info(f"CL loss ratios: {cl_loss_ratio}")

        cl_ultimate.columns = ["cl_ultimate"]
        cl_loss_ratio.columns = ["cl_loss_ratio"]
        bf_ultimate.columns = ["bf_ultimate"]
        bf_loss_ratio.columns = ["bf_loss_ratio"]

        incurred.columns = ["incurred"]
        premium.columns = ["Premium"]

        selected_mapping_input: dict[str, str] = {}
        if selected_ultimate_by_uwy:
            for key, value in selected_ultimate_by_uwy.items():
                method = self._normalize_selected_method(value)
                if method is None:
                    continue
                selected_mapping_input[str(key)] = method

        per_uwy_selection: dict[str, str] = {}
        ultimate_values = []
        for origin in cl_ultimate.index:
            uwy_label = self._origin_to_uwy_label(origin)
            selected_method = selected_mapping_input.get(uwy_label)
            if selected_method is None:
                selected_method = final_ultimate
            if selected_method not in {"chainladder", "bornhuetter_ferguson"}:
                raise ValueError(f"Unknown final_ultimate method: {selected_method}")

            per_uwy_selection[uwy_label] = selected_method
            if selected_method == "bornhuetter_ferguson":
                ultimate_values.append(bf_ultimate.loc[origin, "bf_ultimate"])
            else:
                ultimate_values.append(cl_ultimate.loc[origin, "cl_ultimate"])

        ultimate = pd.DataFrame(
            {"ultimate": ultimate_values},
            index=cl_ultimate.index,
        )
        self._selected_ultimate_by_uwy = per_uwy_selection

        selected_methods = set(per_uwy_selection.values())
        if selected_methods == {"bornhuetter_ferguson"}:
            self.result = bornhuetter
        else:
            self.result = chainladder

        self.correct_tail()

        self.df_results = cl_ultimate.copy().merge(
            cl_loss_ratio, right_index=True, left_index=True
        )
        self.df_results = self.df_results.merge(
            bf_ultimate, right_index=True, left_index=True
        )
        self.df_results = self.df_results.merge(
            bf_loss_ratio, right_index=True, left_index=True
        )
        self.df_results = self.df_results.merge(
            incurred, right_index=True, left_index=True
        )
        self.df_results = self.df_results.merge(
            premium, right_index=True, left_index=True
        )
        self.df_results = self.df_results.merge(
            ultimate, right_index=True, left_index=True
        )
        self.df_results["selected_method"] = [
            per_uwy_selection[self._origin_to_uwy_label(idx)]
            for idx in self.df_results.index
        ]
        # logging.info(
        #     f"ldfs: {self.result.named_steps.tail.ldf_['incurred'].to_frame().iloc[0]}"
        # )

    class CorrectTail:
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            # set the final ldf factor (tail) to 1.0 for the 'incurred' triangle to prevent over-projection
            X_tail_corrected = X.copy()
            # Find the index of 'incurred' in the vdims
            incurred_idx = list(X.ldf_.vdims).index("incurred")
            logger = logging.getLogger(__name__)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("incurred index in vdims: %s", incurred_idx)
                logger.debug(
                    "Original tail LDFs: %s",
                    X_tail_corrected.ldf_.values[:, incurred_idx, :, -1],
                )
            # Set the tail link ratio (last development period) to 1.0 for 'incurred'
            X_tail_corrected.ldf_.values[:, incurred_idx, :, -1] = 1.0
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Corrected tail LDFs: %s",
                    X_tail_corrected.ldf_.values[:, incurred_idx, :, -1],
                )
            return X_tail_corrected

    def correct_tail(self):
        incurred_idx = list(self.result.named_steps.tail.ldf_.vdims).index("incurred")
        self.result.named_steps.tail.ldf_.values[:, incurred_idx, :, -1] = 1.0

    def compute_chainladder_preview(self):
        if self.development is None:
            raise ValueError(
                "Development estimator not set. Call set_development() first."
            )
        if self.tail is None:
            raise ValueError("Tail estimator not set. Call set_tail() first.")

        chainladder = self.chainladder()
        self._preview_chainladder_result = chainladder
        self._preview_triangle_transformed = chainladder.named_steps.dev.fit_transform(
            self._triangle.get_triangle()
        )
        return chainladder

    def compute_triangle_preview(self):
        if self.development is None:
            raise ValueError(
                "Development estimator not set. Call set_development() first."
            )
        if self.tail is None:
            raise ValueError("Tail estimator not set. Call set_tail() first.")

        transformed = self.development.fit_transform(self._triangle.get_triangle())
        tail = self.tail.fit(transformed)
        incurred_idx = list(tail.ldf_.vdims).index("incurred")
        tail.ldf_.values[:, incurred_idx, :, -1] = 1.0

        self._preview_dev = self.development
        self._preview_tail = tail
        self._preview_triangle_transformed = transformed
        return transformed, tail

    def chainladder(self):
        pipe = cl.Pipeline(
            steps=[
                ("dev", self.development),
                ("tail", self.tail),
                ("correct_tail", self.CorrectTail()),
                ("model", cl.Chainladder()),
            ]
        )

        return pipe.fit(self._triangle.get_triangle())

    def bornhuetter_ferguson(self):
        exposure = self._triangle.get_triangle()["Premium_selected"].latest_diagonal
        exposure = self._apply_bf_apriori_to_exposure(exposure)
        incurred = self._triangle.get_triangle()["incurred"]

        pipe = cl.Pipeline(
            steps=[
                ("dev", self.development),
                (
                    "tail",
                    self.tail,
                ),  # optional, include if you need a tail to reach ultimate
                ("correct_tail", self.CorrectTail()),
                ("model", self.bf),
            ]
        )

        # incurred: cumulative Triangle
        # exposure: Triangle or vector aligned to origins (e.g., Earned Premium)
        return pipe.fit(incurred, model__sample_weight=exposure)

    def _apply_bf_apriori_to_exposure(self, exposure: cl.Triangle) -> cl.Triangle:
        if not self._bf_apriori_by_uwy:
            return exposure

        logger = logging.getLogger(__name__)
        factors_by_origin: list[float] = []
        missing_origins: list[str] = []
        for origin in exposure.origin:
            key_candidates: list[str] = [str(origin)]
            if hasattr(origin, "year"):
                key_candidates.append(str(origin.year))

            factor = None
            for key in key_candidates:
                if key in self._bf_apriori_by_uwy:
                    factor = self._bf_apriori_by_uwy[key]
                    break

            if factor is None:
                missing_origins.append(str(origin))
                factor = self._bf_fallback_apriori

            factors_by_origin.append(float(factor))

        if missing_origins:
            logger.warning(
                "Missing BF apriori factors for origins (%s). Using default %.2f.",
                ", ".join(missing_origins),
                self._bf_fallback_apriori,
            )

        adjusted = exposure.copy()
        adjusted_values = adjusted.values.copy()
        for i, factor in enumerate(factors_by_origin):
            adjusted_values[0, 0, i, 0] = adjusted_values[0, 0, i, 0] * factor
        adjusted.values = adjusted_values
        return adjusted

    def get_results(self):
        return self.df_results.copy()

    def get_chainladder_preview(self):
        if self._preview_chainladder_result is None:
            raise ValueError(
                "Chainladder preview not available. Call compute_chainladder_preview() first."
            )
        return self._preview_chainladder_result

    def get_emergence_preview_pattern(self):
        if self._preview_chainladder_result is None:
            raise ValueError(
                "Chainladder preview not available. Call compute_chainladder_preview() first."
            )

        triangle_df = self._triangle.get_triangle()["incurred"].to_frame()
        preview_model = self._preview_chainladder_result.named_steps.model
        ultimate = preview_model.ultimate_["incurred"].to_frame().iloc[:, 0]

        emergence = triangle_df.copy()
        for uwy in triangle_df.index:
            emergence.loc[uwy] = triangle_df.loc[uwy] / ultimate.loc[uwy]

        cdf_values = (
            self._preview_chainladder_result.named_steps.tail.cdf_["incurred"]
            .to_frame()
            .iloc[0]
        )
        expected_pattern = 1 / cdf_values
        expected_by_age: dict[int, float] = {}
        for idx, value in expected_pattern.items():
            age = self._parse_cdf_label_to_age(idx)
            if age is None:
                continue
            expected_by_age[age] = float(value)
        expected_series = pd.Series(expected_by_age).sort_index()

        emergence_ages = []
        for col in emergence.columns:
            age = self._parse_cdf_label_to_age(col)
            if age is not None:
                emergence_ages.append(age)
        merged_ages = sorted(set(emergence_ages) | set(expected_series.index.tolist()))
        if not merged_ages:
            merged_ages = emergence.columns.tolist()

        emergence = emergence.reindex(columns=merged_ages)
        expected_full = expected_series.reindex(merged_ages)
        expected = pd.DataFrame(
            [expected_full.values] * len(emergence),
            index=emergence.index,
            columns=emergence.columns,
        )
        return pd.concat([emergence, expected], axis=1, keys=["Actual", "Expected"])

    def get_ave_triangle(
        self,
        incremental: bool = True,
        valuation_based: bool = True,
        selected_ultimate_by_uwy: Optional[dict[str, str]] = None,
    ) -> tuple[cl.Triangle, cl.Triangle, cl.Triangle]:
        if self._chainladder_result is None or self._bornhuetter_result is None:
            raise ValueError("Results not available. Call reserve() first")

        selected_methods = self._get_selected_method_by_origin(selected_ultimate_by_uwy)
        chainladder_model = self._chainladder_result.named_steps.model
        bornhuetter_model = self._bornhuetter_result.named_steps.model
        full_triangle = self._combine_triangles_by_origin(
            chainladder_model.full_triangle_["incurred"],
            bornhuetter_model.full_triangle_["incurred"],
            selected_methods,
        )
        full_expectation = self._combine_triangles_by_origin(
            chainladder_model.full_expectation_["incurred"],
            bornhuetter_model.full_expectation_["incurred"],
            selected_methods,
        )
        latest_valuation = self._get_latest_observed_valuation()

        if incremental:
            full_triangle = full_triangle.cum_to_incr()
            full_expectation = full_expectation.cum_to_incr()

        ave = full_triangle - full_expectation

        if valuation_based:
            full_triangle = self._drop_ultimate_development_period(
                full_triangle
            ).dev_to_val()
            full_expectation = self._drop_ultimate_development_period(
                full_expectation
            ).dev_to_val()
            ave = self._drop_ultimate_development_period(ave).dev_to_val()

            full_triangle = self._filter_triangle_to_latest_valuation(
                full_triangle,
                latest_valuation,
            )
            full_expectation = self._filter_triangle_to_latest_valuation(
                full_expectation,
                latest_valuation,
            )
            ave = self._filter_triangle_to_latest_valuation(ave, latest_valuation)

        return ave, full_triangle, full_expectation

    def get_emergence_pattern(self):
        # Calculate emergence triangle: for each UWY, show incurred as % of ultimate over development
        triangle_df = self._triangle.get_triangle()["incurred"].to_frame()

        # Emergence should always be measured against Chainladder ultimates.
        ultimate = self.df_results["cl_ultimate"]

        # Calculate emergence by dividing each row by its ultimate
        emergence = triangle_df.copy()
        for uwy in triangle_df.index:
            emergence.loc[uwy] = triangle_df.loc[uwy] / ultimate.loc[uwy]

        # Use Chainladder tail CDF for expected emergence regardless of selected results method.
        if self._chainladder_result is None:
            raise ValueError("Chainladder results not available. Call reserve() first.")
        cdf_values = (
            self._chainladder_result.named_steps.tail.cdf_["incurred"]
            .to_frame()
            .iloc[0]
        )
        expected_pattern = 1 / cdf_values
        expected_by_age: dict[int, float] = {}
        for idx, value in expected_pattern.items():
            age = self._parse_cdf_label_to_age(idx)
            if age is None:
                continue
            expected_by_age[age] = float(value)
        expected_series = pd.Series(expected_by_age).sort_index()

        emergence_ages = []
        for col in emergence.columns:
            age = self._parse_cdf_label_to_age(col)
            if age is not None:
                emergence_ages.append(age)
        merged_ages = sorted(set(emergence_ages) | set(expected_series.index.tolist()))
        if not merged_ages:
            merged_ages = emergence.columns.tolist()

        emergence = emergence.reindex(columns=merged_ages)
        expected_full = expected_series.reindex(merged_ages)

        # Create expected dataframe with same structure as emergence
        expected = pd.DataFrame(
            [expected_full.values] * len(emergence),
            index=emergence.index,
            columns=emergence.columns,
        )

        # Unify results with multi-level columns
        result = pd.concat([emergence, expected], axis=1, keys=["Actual", "Expected"])
        return result

    def get_triangle_heatmap_data(self):
        """
        Extract link ratios, LDF, Tail, cumulative incurred, and premium data for heatmap visualization.
        Returns dictionary with:
            - 'link_ratios': DataFrame with link ratios for each UWY, plus LDF and Tail rows
            - 'incurred': DataFrame with cumulative incurred values
            - 'premium': DataFrame with premium values
        """
        if self.result is None:
            raise ValueError("Results not available. Call reserve() first")

        # Extract link ratio data
        link_ratios = self._triangle_transformed.link_ratio["incurred"].to_frame()
        ldfs = self.result.named_steps.dev.ldf_["incurred"].to_frame()
        tail = self.result.named_steps.tail.ldf_["incurred"].to_frame()

        # Add LDF row at the bottom of link_ratios
        ldf_row = ldfs.iloc[0].to_frame().T
        ldf_row.index = ["LDF"]

        # Add Tail row
        tail_row = tail.iloc[0].to_frame().T
        tail_row.index = ["Tail"]

        # Combine all rows
        link_ratios_with_ldf = pd.concat([link_ratios, ldf_row, tail_row])

        # Extract cumulative incurred and premium from triangle
        triangle_data = self._triangle.get_triangle()
        incurred_df = triangle_data["incurred"].to_frame()
        premium_df = triangle_data["Premium_selected"].to_frame()

        return {
            "link_ratios": link_ratios_with_ldf,
            "incurred": incurred_df,
            "premium": premium_df,
        }

    def get_triangle_heatmap_preview_data(self):
        if (
            self._preview_dev is None
            or self._preview_tail is None
            or self._preview_triangle_transformed is None
        ):
            raise ValueError(
                "Triangle preview not available. Call compute_triangle_preview() first."
            )

        link_ratios = self._preview_triangle_transformed.link_ratio[
            "incurred"
        ].to_frame()
        ldfs = self._preview_dev.ldf_["incurred"].to_frame()
        tail = self._preview_tail.ldf_["incurred"].to_frame()

        ldf_row = ldfs.iloc[0].to_frame().T
        ldf_row.index = ["LDF"]

        tail_row = tail.iloc[0].to_frame().T
        tail_row.index = ["Tail"]

        link_ratios_with_ldf = pd.concat([link_ratios, ldf_row, tail_row])

        triangle_data = self._triangle.get_triangle()
        incurred_df = triangle_data["incurred"].to_frame()
        premium_df = triangle_data["Premium_selected"].to_frame()

        return {
            "link_ratios": link_ratios_with_ldf,
            "incurred": incurred_df,
            "premium": premium_df,
        }
