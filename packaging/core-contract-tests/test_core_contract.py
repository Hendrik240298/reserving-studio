from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sysconfig

import pytest

core = import_module("reserving_studio_core")


def test_only_the_installed_distribution_is_available():
    module_file = core.__file__
    assert module_file and Path(module_file).resolve().is_relative_to(Path(sysconfig.get_path("purelib") or ""))
    for module in ("source", "dash", "plotly", "reserving_studio_dashboard"):
        assert find_spec(module) is None, module
    assert (Path(module_file).parent / "data/quarterly_premium.csv").is_file()

@pytest.mark.parametrize("name", ["StudioReserving", "AgentReserving", "Triangle", "AgentTriangle"])
def test_calculation_classes_are_exported(name):
    assert getattr(core, name) is not None
