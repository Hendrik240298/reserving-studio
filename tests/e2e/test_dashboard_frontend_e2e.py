import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import pytest
import yaml
from pandas.testing import assert_frame_equal
from playwright.sync_api import expect
from werkzeug.serving import make_server


pytestmark = pytest.mark.e2e


@contextmanager
def running_dashboard(app):
    server = make_server("127.0.0.1", 0, app.server, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_default_module_launches_studio_and_finalizes(tmp_path, browser):
    repo_root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    env.pop("RESERVING_CONFIG", None)
    log_path = tmp_path / "launcher.log"
    with browser.new_context() as context, log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
        [sys.executable, "-m", "source.app", "--port", "0"],
        cwd=tmp_path, env=env, stdout=log, stderr=subprocess.STDOUT,
    ) as process:
        try:
            deadline = time.monotonic() + 30
            ready = None
            output = ""
            while time.monotonic() < deadline:
                output = log_path.read_text(encoding="utf-8")
                ready = re.search(r"^Dashboard running at (http://127\.0\.0\.1:[1-9]\d*)$", output, re.M)
                if ready or process.poll() is not None or "Dash is running on" in output:
                    break
                time.sleep(0.1)
            assert ready, f"Studio launcher did not announce a loopback URL:\n{output}"

            page = context.new_page()
            page.goto(ready[1], timeout=15_000)
            expect(page.get_by_role("heading", name="Incurred · Cumulative")).to_be_visible()
            expect(page.get_by_text("sample units", exact=True)).to_have_count(0)
            page.get_by_role("link", name="Results", exact=True).click()
            expect(page.get_by_role("columnheader", name="CL ultimate", exact=True)).to_be_visible()
            finalize = page.get_by_role("button", name="Finalize & Continue")
            expect(finalize).to_be_enabled()
            finalize.click()
            expect(page.get_by_text("Finalized. You can close this tab.")).to_be_visible()
            assert process.wait(timeout=10) == 0, log_path.read_text(encoding="utf-8")
            assert "Finalized quarterly, fit revision 0." in log_path.read_text(encoding="utf-8")
            session = tmp_path / "sessions/quarterly-dashboard.yml"
            assert yaml.safe_load(session.read_text(encoding="utf-8"))["segment"] == "quarterly"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def test_showcase_result_headers_fit(browser):
    from source.dashboard_frontend import create_showcase_app

    with running_dashboard(create_showcase_app()) as url, browser.new_context(
        viewport={"width": 1440, "height": 900},
    ) as context:
        page = context.new_page()
        page.goto(url)
        expect(page.get_by_role("heading", name="Incurred · Cumulative")).to_be_visible()
        expect(page.get_by_text("sample units", exact=True)).to_have_count(0)
        page.get_by_role("link", name="Results", exact=True).click()
        expect(page.get_by_role("button", name="Finalize & Continue")).to_have_count(0)

        for mode, selected in (("Absolute", "Selected ultimate"), ("Relative", "Selected ULR")):
            page.get_by_text(mode, exact=True).click()
            expect(page.get_by_role("columnheader", name=selected, exact=True)).to_be_visible()
            labels = page.locator(".ag-header-cell-text:visible")
            expect(labels).to_have_count(8)
            assert labels.evaluate_all("""labels => labels.every(label => {
                const text = document.createRange();
                text.selectNodeContents(label);
                const bounds = text.getBoundingClientRect();
                const cell = label.closest('.ag-header-cell').getBoundingClientRect();
                return bounds.left >= cell.left && bounds.right <= cell.right
                    && bounds.top >= cell.top && bounds.bottom <= cell.bottom;
            })""")


def test_native_dashboard_reacts_to_factor_edit(tmp_path, browser):
    from source.dashboard_frontend import create_quarterly_app

    app = create_quarterly_app(tmp_path / "quarterly.yml")
    with running_dashboard(app) as url:
        first = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = first.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        expect(page.get_by_role("heading", name="Incurred · Cumulative")).to_be_visible()
        page.get_by_text("Incremental", exact=True).click()
        expect(page.get_by_role("heading", name="Incurred · Incremental")).to_be_visible()
        page.get_by_role("link", name="Chainladder", exact=True).click()
        cell = page.locator('[data-edit="drop"][data-uwy="1995"][data-age="12"]')
        factor = page.locator('[data-factor-row="LDF"] td').nth(3)
        expect(factor).to_be_visible()
        baseline = factor.get_attribute("title")
        cell.click()
        expect(cell).to_have_attribute("aria-pressed", "true")
        expect(factor).not_to_have_attribute("title", baseline)
        fitted = factor.get_attribute("title")
        page.get_by_role("link", name="Emergence", exact=True).click()
        expect(page.locator('.js-plotly-plot:visible .scatterlayer')).to_be_visible()
        page.get_by_role("link", name="Results", exact=True).click()
        expect(page.get_by_role("columnheader", name="CL ultimate", exact=True)).to_be_visible()
        page.get_by_text("Relative", exact=True).click()
        expect(page.get_by_role("columnheader", name="CL ULR", exact=True)).to_be_visible()
        page.get_by_text("Absolute", exact=True).click()
        expect(page.get_by_role("columnheader", name="CL ultimate", exact=True)).to_be_visible()
        page.get_by_role("link", name="Chainladder", exact=True).click()
        expect(factor).to_have_attribute("title", fitted)
        narrow = browser.new_context(viewport={"width": 390, "height": 844})
        isolated = narrow.new_page()
        isolated.goto(url + "/#chainladder")
        expect(isolated.locator('[data-edit="drop"][data-uwy="1995"][data-age="12"]')).to_have_attribute("aria-pressed", "false")
        expect(isolated.locator('[data-factor-row="LDF"] td').nth(3)).to_have_attribute("title", baseline)
        assert isolated.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors
        first.close()
        narrow.close()


def test_finalize_waits_for_current_fit_and_restores_snapshot(tmp_path, monkeypatch, browser):
    import source.dashboard_frontend as frontend
    from source.interactive_session import InteractiveSessionController


    session = tmp_path / "quarterly.yml"
    controller = InteractiveSessionController()
    actual_fit = frontend.fit_studio
    successful_fits = []

    def fail_one_draft(triangle, granularity, settings):
        if ["1995", 15] in settings.get("drops", []):
            raise ValueError("Synthetic fit failure")
        successful_fits.append(settings)
        return actual_fit(triangle, granularity, settings)

    monkeypatch.setattr(frontend, "fit_studio", fail_one_draft)
    app = frontend.create_quarterly_app(session, controller=controller)
    context = browser.new_context()
    try:
        page = context.new_page()
        with running_dashboard(app) as url:
            page.goto(url + "/#results")
            cell = page.locator('[data-edit="drop"][data-uwy="1995"][data-age="12"]')
            failing = page.locator('[data-edit="drop"][data-uwy="1995"][data-age="15"]')
            attach = page.locator('[data-edit="attach"][data-age="24"]')
            results = page.get_by_role("link", name="Results", exact=True)
            finalize = page.get_by_role("button", name="Finalize & Continue")
            expect(finalize).to_be_enabled()
            page.get_by_role("link", name="Chainladder", exact=True).click()
            fits = []

            endpoint = re.compile(r"/_dash-update-component(?:\?.*)?$")

            def fit_request(request):
                return (request.method == "POST" and endpoint.search(request.url)
                        and request.post_data_json.get("output") == "da-link-ratio-link-ratios--response.data")

            def hold_fit(route):
                if fit_request(route.request):
                    fits.append(route)
                else:
                    route.continue_()

            page.route(endpoint, hold_fit)
            cell.click()
            expect(cell).to_have_attribute("aria-pressed", "true")
            results.click()
            expect(finalize).to_be_disabled()
            assert not session.exists() and not controller.done_event.is_set()
            page.get_by_role("link", name="Chainladder", exact=True).click()
            attach.click()
            results.click()
            expect(finalize).to_be_disabled()
            assert len(fits) == 2
            fits[1].continue_()
            expect(finalize).to_be_enabled()
            with page.expect_response(lambda response: fit_request(response.request)):
                fits[0].continue_()
            page.unroute(endpoint, hold_fit)
            page.get_by_role("link", name="Chainladder", exact=True).click()
            expect(attach).to_have_attribute("aria-pressed", "true")
            failing.click()
            results.click()
            expect(page.get_by_text("Fit failed — previous fit shown.", exact=True).filter(visible=True)).to_be_visible()
            expect(finalize).to_be_disabled()
            assert not session.exists() and not controller.done_event.is_set()
            page.get_by_role("link", name="Chainladder", exact=True).click()
            failing.click()
            tail_fit_age = page.locator('[data-edit="fit"][data-age="12"]')
            tail_fit_age.click()
            results.click()
            expect(finalize).to_be_enabled()
            calls_before_selection = len(successful_fits)
            method = page.locator('.ag-row[row-id="2006"] [col-id="method"]')
            method.dblclick()
            page.locator('.ag-cell-edit-wrapper .ag-select').press("Enter")
            page.get_by_role("option", name="BF", exact=True).click()
            expect(method).to_have_text("BF")
            finalize.click()
            expect(page.get_by_text("Finalized. You can close this tab.")).to_be_visible()
            assert len(successful_fits) == calls_before_selection
            payload = controller.finalized_payload
            assert payload is not None
            assert payload.params_store.drop_store == [["1995", 12]]
            assert payload.params_store.tail_attachment_age == 24
            assert payload.params_store.tail_fit_period_selection == [12]
            assert payload.params_store.selected_ultimate_by_uwy["2006"] == "bornhuetter_ferguson"
            triangle, config = frontend.load_quarterly(session)
            expected = actual_fit(triangle, config.get_granularity(), config.load_session())
            assert_frame_equal(payload.results_df, expected.get_results(), check_exact=True)

        with running_dashboard(frontend.create_quarterly_app(session)) as restarted:
            page.goto(restarted + "/#chainladder")
            expect(cell).to_have_attribute("aria-pressed", "true")
            expect(attach).to_have_attribute("aria-pressed", "true")
            expect(tail_fit_age).to_have_attribute("aria-pressed", "true")
            expect(page.locator('[data-factor-row="LDF"] td').nth(3)).to_have_attribute(
                "title", str(expected.get_triangle_heatmap_data()["link_ratios"].loc["LDF", "12-15"]),
            )
            results.click()
            expect(method).to_have_text("BF")
    finally:
        context.close()


def test_second_portfolio_config_finalizes_and_restores(tmp_path, browser):
    from source.app import build_reserving
    from source.dashboard_frontend import create_studio_app, load_portfolio
    from source.interactive_session import InteractiveSessionController

    config_path = Path("examples/config_clrd.yml")
    config_before = config_path.read_bytes()
    session_path = tmp_path / "clrd-dashboard.yml"
    triangle, config = load_portfolio(config_path, session_path)
    assert config.get_granularity() == "yearly"
    controller = InteractiveSessionController()
    app = create_studio_app(triangle, config, amount_unit="input units", controller=controller)
    context = browser.new_context()
    try:
        page = context.new_page()
        with running_dashboard(app) as url:
            page.goto(url + "/#chainladder")
            cell = page.locator('[data-edit="drop"][data-uwy="1988"][data-age="12"]')
            expect(cell).to_have_attribute("aria-pressed", "false")
            cell.click()
            expect(cell).to_have_attribute("aria-pressed", "true")
            page.get_by_role("link", name="Results", exact=True).click()
            expect(page.get_by_role("columnheader", name="CL ultimate · input units")).to_be_visible()
            finalize = page.get_by_role("button", name="Finalize & Continue")
            expect(finalize).to_be_enabled()
            finalize.click()
            expect(page.get_by_text("Finalized. You can close this tab.")).to_be_visible()
        assert controller.finalized_payload is not None
        assert controller.finalized_payload.segment == "clrd"
        assert controller.finalized_payload.params_store.drop_store == [["1988", 12]]
        assert_frame_equal(controller.finalized_payload.results_df, build_reserving(triangle, config).get_results(), check_exact=True)
        assert config_path.read_bytes() == config_before
        with running_dashboard(create_studio_app(triangle, config, amount_unit="input units")) as restarted:
            page.goto(restarted + "/#chainladder")
            expect(cell).to_have_attribute("aria-pressed", "true")
    finally:
        context.close()
