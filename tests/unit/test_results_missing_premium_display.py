from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source.dashboard import Dashboard
from source.services.reserving_service import ReservingService


def _results_with_missing_premium() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "incurred": [1200.0],
            "Premium": [float("nan")],
            "cl_ultimate": [1800.0],
            "bf_ultimate": [1750.0],
            "ultimate": [1800.0],
        },
        index=["2001"],
    )


def test_dashboard_results_rows_show_na_for_missing_premium() -> None:
    dashboard = Dashboard.__new__(Dashboard)
    rows = dashboard._build_results_table_rows(_results_with_missing_premium())

    assert rows[0]["premium_display"] == "N/A"
    assert rows[0]["incurred_loss_ratio_display"] == "N/A"
    assert rows[0]["cl_loss_ratio_display"] == "N/A"
    assert rows[0]["bf_loss_ratio_display"] == "N/A"
    assert rows[0]["selected_loss_ratio_display"] == "N/A"
    assert rows[0]["incurred_display"] == "1,200"


def test_reserving_service_results_rows_show_na_for_missing_premium() -> None:
    rows = ReservingService._build_results_table_rows(_results_with_missing_premium())

    assert rows[0]["premium_display"] == "N/A"
    assert rows[0]["incurred_loss_ratio_display"] == "N/A"
    assert rows[0]["cl_loss_ratio_display"] == "N/A"
    assert rows[0]["bf_loss_ratio_display"] == "N/A"
    assert rows[0]["selected_loss_ratio_display"] == "N/A"
