"""Fit a synthetic cumulative annual triangle with the installed Core wheel."""

import argparse
import math

import pandas as pd

from reserving_studio_core import AgentReserving, AgentTriangle, StudioReserving, Triangle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("studio", "agent"), required=True)
    policy = parser.parse_args().policy

    records = []
    for origin in range(2020, 2026):
        for year in range(origin, 2026):
            age = year - origin
            incurred = (500 + 40 * (origin - 2020)) * math.prod(
                1 + 0.25 * 0.55**step for step in range(age)
            )
            records.append({
                "uw_year": f"{origin}-01-01",
                "period": f"{year}-12-31",
                "incurred": incurred,
                "paid": 0.6 * incurred,
                "outstanding": 0.4 * incurred,
                "Premium_selected": 2000.0,
            })
    claims_with_premium = pd.DataFrame(records)
    if policy == "studio":
        model = StudioReserving(Triangle(claims_with_premium, values_are_cumulative=True))
    else:
        model = AgentReserving(AgentTriangle(claims_with_premium, values_are_cumulative=True))
    model.set_development(average="volume")
    model.set_tail(curve="exponential")
    model.set_bornhuetter_ferguson(apriori=0.6)
    model.reserve()

    print(f"Policy: {policy}")
    print(model.get_results()[["cl_ultimate", "bf_ultimate", "ultimate"]].to_string())


if __name__ == "__main__":
    main()
