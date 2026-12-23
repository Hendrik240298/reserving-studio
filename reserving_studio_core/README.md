# Reserving Studio Core

Deterministic, scriptable reserving calculations on top of `chainladder-python`. Core has no dashboard, agent or web-server dependency.

```python
import pandas as pd
from reserving_studio_core import StudioReserving, Triangle

# Period contains observation dates. Incurred, paid and outstanding are cumulative.
# Premium_selected supplies earned premium in matching units and currency.
observations = pd.DataFrame([
    {"uw_year": "2020", "period": "2020-12-31", "incurred": 100, "paid": 90, "outstanding": 10, "Premium_selected": 200},
    {"uw_year": "2020", "period": "2021-12-31", "incurred": 150, "paid": 140, "outstanding": 10, "Premium_selected": 200},
    {"uw_year": "2021", "period": "2021-12-31", "incurred": 110, "paid": 100, "outstanding": 10, "Premium_selected": 220},
])
triangle = Triangle(observations, is_cumulative=True)
model = StudioReserving(triangle)
model.set_development()
model.set_tail()
model.set_bornhuetter_ferguson()
model.reserve()
print(model.get_results())
```

`AgentTriangle` and `AgentReserving` retain the agent's distinct calculation policy. Select the policy deliberately; the two currently produce different results on the same synthetic example. Core returns raw numeric results. It does not select a booked basis or approve an exclusion.

[Full setup, input conventions and policy notes](https://github.com/Hendrik240298/reserving-studio/blob/main/docs/headless-core.md).
