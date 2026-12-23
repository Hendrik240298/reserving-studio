"""Triangle semantics used by the existing Agent calculation policy."""

import logging

import pandas as pd

from reserving_studio_core.triangle import Triangle


class AgentTriangle(Triangle):
    @staticmethod
    def _filter_premium_origins(claims: pd.DataFrame, premium: pd.DataFrame) -> pd.DataFrame:
        claims_uw_years = pd.to_datetime(claims["uw_year"], errors="coerce")
        premium["uw_year"] = pd.to_datetime(premium["uw_year"], errors="coerce")
        return premium[premium["uw_year"].isin(claims_uw_years)]

    @staticmethod
    def _log_premium_merge(df: pd.DataFrame) -> None:
        premium_rows = int((df["Premium_selected"] > 0).sum())
        logging.getLogger(__name__).info("Premium rows merged into triangle: %s", premium_rows)

    def get_triangle(self, type="incurred"):
        if type == "Premium_selected":
            if not self._triangle.is_cumulative:
                self._triangle = self._triangle.incr_to_cum()
            return self._triangle[[type]].copy()
        return super().get_triangle(type)
