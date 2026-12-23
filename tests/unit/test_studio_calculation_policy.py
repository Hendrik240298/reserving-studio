"""Pin both pre-extraction policies on the shared synthetic quarterly case."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving_studio_core import (
    AgentReserving, AgentTriangle, ClaimsCollection, ConfigManager,
    PremiumRepository, StudioReserving, Triangle,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/core"


def assert_frozen_frame(actual, frozen):
    assert list(map(str, actual.index)) == frozen["index"]
    assert list(map(str, actual.columns)) == frozen["columns"]
    for column, values in zip(actual.columns, zip(*frozen["values"]), strict=True):
        if column == "selected_method":
            assert tuple(actual[column]) == values
        else:
            np.testing.assert_allclose(
                actual[column], np.asarray(values, dtype=float),
                rtol=1e-10, atol=1e-8, equal_nan=True,
            )


@pytest.mark.parametrize("scenario", ["baseline", "excluded"])
@pytest.mark.parametrize("policy,triangle_type,model_type", [
    ("studio", Triangle, StudioReserving),
    ("agent", AgentTriangle, AgentReserving),
])
def test_quarterly_policy(scenario, policy, triangle_type, model_type):
    claims = pd.read_csv(FIXTURE / "quarterly_claims.csv",
                         parse_dates=["uw_year", "period"], float_precision="round_trip")
    premium = pd.read_csv(ROOT / "data/quarterly_premium.csv")
    config = ConfigManager.from_yaml(ROOT / "examples/config_quarterly.yml")
    triangle = triangle_type.from_claims(
        ClaimsCollection(claims, values_are_cumulative=True),
        PremiumRepository.from_dataframe(config, premium),
    )
    drops = json.loads((FIXTURE / "quarterly_drops.json").read_text())
    model = model_type(triangle)
    model.set_development(drop=list(map(tuple, drops)) if scenario == "excluded" else None)
    model.set_tail()
    model.set_bornhuetter_ferguson()
    model.reserve()
    expected = json.loads((FIXTURE / f"{policy}_quarterly_policy.json").read_text())[scenario]
    tail = model.result.named_steps.tail
    assert_frozen_frame(model.get_results(), expected["results"])
    assert_frozen_frame(tail.ldf_["incurred"].to_frame(), expected["ldf"])
    assert_frozen_frame(tail.cdf_["incurred"].to_frame(), expected["cdf"])


def test_studio_legacy_imports_reference_core_classes():
    from source.reserving import Reserving
    from source.triangle import Triangle as LegacyTriangle

    assert Reserving is StudioReserving
    assert LegacyTriangle is Triangle
