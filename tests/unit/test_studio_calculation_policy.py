"""Pin Studio's pre-extraction policy on the shared synthetic quarterly case."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from source.claims_collection import ClaimsCollection
from source.config_manager import ConfigManager
from source.premium_repository import PremiumRepository
from source.reserving import Reserving
from source.triangle import Triangle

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
def test_studio_quarterly_policy(scenario):
    claims = pd.read_csv(FIXTURE / "quarterly_claims.csv",
                         parse_dates=["uw_year", "period"], float_precision="round_trip")
    premium = pd.read_csv(ROOT / "data/quarterly_premium.csv")
    config = ConfigManager.from_yaml(ROOT / "examples/config_quarterly.yml")
    triangle = Triangle.from_claims(
        ClaimsCollection(claims, values_are_cumulative=True),
        PremiumRepository.from_dataframe(config, premium),
    )
    drops = json.loads((FIXTURE / "quarterly_drops.json").read_text())
    model = Reserving(triangle)
    model.set_development(drop=list(map(tuple, drops)) if scenario == "excluded" else None)
    model.set_tail()
    model.set_bornhuetter_ferguson()
    model.reserve()
    expected = json.loads((FIXTURE / "studio_quarterly_policy.json").read_text())[scenario]
    tail = model.result.named_steps.tail
    assert_frozen_frame(model.get_results(), expected["results"])
    assert_frozen_frame(tail.ldf_["incurred"].to_frame(), expected["ldf"])
    assert_frozen_frame(tail.cdf_["incurred"].to_frame(), expected["cdf"])
