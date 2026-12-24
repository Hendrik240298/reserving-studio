import subprocess
import sys
from pathlib import Path

import pytest
from pandas.testing import assert_frame_equal

from source.app import build_reserving
pytest.importorskip("reserving_studio_dashboard")


@pytest.mark.parametrize("drops", [[], [["1995", 12]]])
def test_quarterly_fit_matches_legacy(tmp_path, drops):
    from source.dashboard_frontend import fit_studio, load_quarterly

    triangle, config = load_quarterly(tmp_path / "quarterly.yml")
    settings = {
        "drops": drops, "average": "simple" if drops else "volume",
        "tail_curve": "exponential" if drops else "weibull",
        "tail_projection_months": 12 if drops else 0,
        "tail_attachment_age": 24 if drops else None,
        "tail_fit_period": [12, 72] if drops else [],
        "bf_apriori_by_uwy": {"2006": 0.75} if drops else {},
        "selected_ultimate_by_uwy": {"2006": "bornhuetter_ferguson"} if drops else {},
    }
    config.save_session(settings)
    legacy = build_reserving(triangle, config)
    actual = fit_studio(triangle, config.get_granularity(), settings)
    assert len(actual.get_results()) == 12
    assert_frame_equal(actual.get_results(), legacy.get_results(), check_exact=True)
    assert_frame_equal(actual.get_emergence_pattern(), legacy.get_emergence_pattern(), check_exact=True)
    for key in ("link_ratios", "incurred", "premium"):
        assert_frame_equal(actual.get_triangle_heatmap_data()[key], legacy.get_triangle_heatmap_data()[key], check_exact=True)


def test_dashboard_serves_native_editor_and_keeps_legacy_launcher(tmp_path):
    from source.dashboard_frontend import create_quarterly_app

    app = create_quarterly_app(tmp_path / "quarterly.yml")
    client = app.server.test_client()
    for endpoint in ("/", "/_dash-layout", "/_dash-dependencies"):
        assert client.get(endpoint).status_code == 200
    layout = client.get("/_dash-layout").get_data(as_text=True)
    for text in ('data-link-ratio', 'da-fit-controls', 'Expected loss ratio', 'Emergence', 'Premium'):
        assert text in layout
    assert Path("examples/run_quarterly_interactive.py").is_file()


def test_showcase_omits_finalize_action(tmp_path):
    from source.dashboard_frontend import create_quarterly_app, create_showcase_app

    showcase = create_showcase_app()
    layout = showcase.server.test_client().get("/_dash-layout").get_data(as_text=True)
    assert "Finalize & Continue" not in layout
    assert "studio-finalize" not in layout
    assert "da-fit-controls" in layout and "Expected loss ratio" in layout

    interactive = create_quarterly_app(tmp_path / "quarterly.yml")
    interactive_layout = interactive.server.test_client().get("/_dash-layout").get_data(as_text=True)
    assert "Finalize & Continue" in interactive_layout


def test_dashboard_frontend_uses_core_without_importing_legacy_gui(tmp_path):
    script = """
import sys
from pathlib import Path
from reserving_studio_core import StudioReserving
from source.dashboard_frontend import fit_studio, load_quarterly

triangle, config = load_quarterly(Path(sys.argv[1]))
assert isinstance(fit_studio(triangle, config.get_granularity(), {}), StudioReserving)
assert 'source.dashboard' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "quarterly.yml")], check=True)


def test_portfolio_loader_rejects_reusing_input_config_as_session():
    from source.dashboard_frontend import load_portfolio

    config = Path("examples/config_clrd.yml")
    with pytest.raises(ValueError, match="different files"):
        load_portfolio(config, config)


def test_frontend_refuses_session_from_another_segment(tmp_path):
    from source.dashboard_frontend import create_quarterly_app

    session = tmp_path / "quarterly.yml"
    original = "segment: clrd\ndrops: []\n"
    session.write_text(original)
    with pytest.raises(ValueError, match="different segment"):
        create_quarterly_app(session)
    assert session.read_text() == original
