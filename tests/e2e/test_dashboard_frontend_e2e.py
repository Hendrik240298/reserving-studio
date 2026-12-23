from contextlib import contextmanager
from threading import Thread

import pytest
from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server


pytestmark = pytest.mark.e2e
pytest.importorskip("reserving_studio_dashboard")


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


def test_native_dashboard_reacts_to_factor_edit(tmp_path):
    from source.dashboard_frontend import create_quarterly_app

    app = create_quarterly_app(tmp_path / "quarterly.yml")
    with running_dashboard(app) as url, sync_playwright() as pw:
        browser = pw.chromium.launch()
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
        expect(page.get_by_role("columnheader", name="CL ultimate · sample units")).to_be_visible()
        page.get_by_text("Relative", exact=True).click()
        expect(page.get_by_role("columnheader", name="CL ultimate / premium")).to_be_visible()
        page.get_by_text("Absolute", exact=True).click()
        expect(page.get_by_role("columnheader", name="CL ultimate · sample units")).to_be_visible()
        page.get_by_role("link", name="Chainladder", exact=True).click()
        expect(factor).to_have_attribute("title", fitted)
        isolated = browser.new_context(viewport={"width": 390, "height": 844}).new_page()
        isolated.goto(url + "/#chainladder")
        expect(isolated.locator('[data-edit="drop"][data-uwy="1995"][data-age="12"]')).to_have_attribute("aria-pressed", "false")
        expect(isolated.locator('[data-factor-row="LDF"] td').nth(3)).to_have_attribute("title", baseline)
        assert isolated.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors
        browser.close()
