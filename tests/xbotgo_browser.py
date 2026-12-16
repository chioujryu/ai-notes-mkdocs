"""Exercise the Xbotgo Shot tutorial in a local MkDocs build or on GitHub Pages."""

import argparse
import hashlib
import http.server
import json
import re
import tempfile
import threading
from functools import partial
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import expect, sync_playwright


DOCS = Path(__file__).resolve().parents[1] / "docs"
LESSON = "Xbotgo/shot/"
SHARED = "vlm/multimodal/multi-stream-tcn/"
STEPS = (
    "story dataset model input split ball scene action motion audio merge fusion "
    "r1 r2 r3 r4 r5 r6 head scores summary"
).split()
SIZES = {"desktop": (1440, 960), "tablet": (820, 1090), "mobile": (390, 844)}


def verify_assets(responses, base):
    """Compare the actual files consumed by Chrome, ignoring checkout line endings."""
    files = [f for f in (DOCS / LESSON).rglob("*") if f.suffix in {".html", ".css", ".js", ".json"}]
    files += [DOCS / SHARED / name for name in ("inspector.css", "inspector.js", "tensors.js")]
    for file in files:
        relative = file.relative_to(DOCS).as_posix()
        address = urljoin(base, relative)
        response = responses.get(address)
        if relative == LESSON + "index.html" and response is None:
            response = responses.get(urljoin(base, LESSON))
        assert response is not None, f"Resource never loaded by the lesson: {relative}"
        assert response.ok, (response.status, response.url)
        actual = hashlib.sha256(response.body().replace(b"\r\n", b"\n")).hexdigest()
        expected = hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert actual == expected, (relative, actual, expected)
    print(f"Verified SHA-256 for {len(files)} lesson resources")


def open_from_home(page, base):
    url = urljoin(base, LESSON)
    overview = urljoin(base, "Xbotgo/")
    index = page.request.get(urljoin(base, "search/search_index.json"))
    assert index.ok, (index.status, index.url)
    assert any(item["location"].startswith("Xbotgo/#") and "Shot" in item["title"]
               for item in index.json()["docs"]), "No searchable Shot heading in the Xbotgo overview"
    page.goto(base, wait_until="domcontentloaded")
    query = page.locator("input[data-md-component='search-query']")
    query.click()
    query.fill("Shot")
    hit = page.locator('.md-search-result a[href*="Xbotgo/"]').first
    expect(hit).to_be_visible(timeout=30000)
    hit.click()
    page.wait_for_url(overview + "*", wait_until="domcontentloaded")
    links = page.locator("article a").evaluate_all("xs => xs.map(a => a.href)")
    assert url in links or url + "index.html" in links, "Missing Xbotgo overview link"
    page.goto(base, wait_until="domcontentloaded")
    entry = page.locator(f'nav a[href$="{LESSON}"], nav a[href$="{LESSON}index.html"]').first
    expect(entry).to_be_attached()
    assert entry.evaluate("a => a.href") in (url, url + "index.html")
    for item in page.locator("li.md-nav__item--nested", has=entry).all():
        if not item.locator(":scope > input.md-nav__toggle").is_checked():
            item.locator(":scope > label.md-nav__link").click()
    entry.click()
    page.wait_for_url(url + "*", wait_until="domcontentloaded")


def check_step(page, step, op=None):
    section = page.locator("#" + step)
    expect(section).to_have_attribute("data-loaded", "true", timeout=60000)
    expect(section).to_be_in_viewport()
    expect(page.locator("#jump")).to_have_value(step)
    if step in ("story", "dataset", "model", "summary"):
        op = "intro"
    else:
        picker = section.locator("select.operation")
        if op:
            expect(picker).to_have_value(op)
        op = picker.input_value()
        expect(section.locator(".matrix").first).to_be_visible()
        expect(section.locator("details.inspector > summary")).to_be_visible()
    active = page.locator('#diagram a[aria-current="step"]')
    expect(active).to_have_count(1)
    expect(active).to_have_attribute("data-step", step)
    expect(active).to_have_attribute("href", "#" + step)
    expect(active).to_have_attribute("data-op", op)
    if page.locator("#reveal").is_visible():
        expect(page.locator("#compact")).to_be_visible()
        expect(page.locator("#compact")).to_have_text(re.compile(r"\S"))
    width, viewport = page.evaluate(
        "() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]"
    )
    assert width <= viewport + 1, f"{step}/{op} overflows horizontally: {width} > {viewport}"


def show_diagram(page):
    if not page.locator("#drawing").is_visible():
        page.locator("#reveal").click()
        expect(page.locator("#reveal")).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#diagram svg")).to_be_visible()


def switch(page, variant):
    target = page.locator(f'button[data-variant="{variant}"]')
    target.click()
    expect(target).to_have_attribute("aria-pressed", "true")
    expect(page.locator("body")).to_have_attribute("data-case", variant)


def inspect_conv3(page, snapshot):
    page.locator("#r5 .operation").select_option("conv3")
    check_step(page, "r5", "conv3")
    show_diagram(page)
    snapshot("dilation")
    page.locator("#overview").click()
    expect(page.locator('#diagram a[data-step="scores"]')).to_be_visible()
    check_step(page, "r5", "conv3")
    page.locator("#overview").click()
    if page.locator("#reveal").is_visible():
        page.keyboard.press("Escape")
        expect(page.locator("#drawing")).to_be_hidden()
    book = page.locator("#r5 details.inspector")
    book.locator("summary").click()
    # The third operand is the result of the 128 × 384 by 384 × 96 product.
    book.locator("select.operand").select_option("2")
    col = book.locator("input.col")
    col.fill("48")
    col.press("Enter")
    grid = book.locator(".inspect-grid")
    grid.evaluate("g => g.scrollIntoView({block:'center'})")
    data = json.loads((DOCS / LESSON / "data/r5.json").read_text(encoding="utf-8"))["conv3"]
    assert data["shape"] == [1, 128, 96]
    for variant, digits in [("A", 4), ("A", 8), ("B", 8), ("B", 4), ("A", 4)]:
        if page.locator("body").get_attribute("data-case") != variant:
            switch(page, variant)
        page.locator("#digits").select_option(str(digits))
        expect(page.locator("#digits")).to_have_value(str(digits))
        expect(book.locator("select.operand")).to_have_value("2")
        expect(col).to_have_value("48")
        expect(grid).to_be_in_viewport()
        expect(grid.locator("td")).to_have_count(48)
        samples = dict(data["nz" if variant == "A" else "nb"])
        for row in (0, 1):
            expected = [f"{samples[96 * row + i]:.{digits}f}" for i in range(48, 54)]
            expect(grid.locator("tbody tr").nth(row).locator("td")).to_have_text(expected)
        check_step(page, "r5", "conv3")
    snapshot("inspector")
    for axis, last in (("row", "127"), ("col", "95")):
        field = book.locator("input." + axis)
        field.fill(last)
        field.press("Enter")
        expect(book.locator(".next-" + axis)).to_be_disabled()
    expect(grid.locator("td")).to_have_count(1)
    expect(grid.locator("td")).to_have_text(re.compile(r"^0(?:\.0+)?$"))
    book.locator("summary").click()


def check_scores(page, snapshot):
    verdict = page.locator("#verdict")
    rows = verdict.locator("tbody tr")
    count = verdict.locator("strong")
    expect(page.locator("#plot svg polyline")).to_have_count(2)
    expect(count).to_have_text("A 保留 1 次射門")
    expect(rows.first).to_have_attribute("data-status", "keep")
    expect(rows.first.locator("td")).to_have_text(["48", "0.8946", "12", "12.0530", "保留"])
    expect(rows.nth(1)).to_have_attribute("data-status", "distance")
    expect(rows.nth(1).locator("td").first).to_have_text("52")
    snapshot("scores")
    page.locator("#gap").select_option(".5")
    expect(count).to_have_text("A 保留 2 次射門")
    expect(rows.nth(1).locator("td")).to_have_text(["52", "0.6876", "13", "13.0263", "保留"])
    page.locator("#correct").uncheck()
    expect(rows.first.locator("td").nth(3)).to_have_text("12")
    expect(rows.nth(1).locator("td").nth(3)).to_have_text("13")
    page.locator("#correct").check()
    expect(rows.first.locator("td").nth(3)).to_have_text("12.0530")
    slider = page.get_by_role("slider", name="射門門檻")
    slider.fill("0.75")
    expect(page.locator('output[for="threshold"]')).to_have_text("0.75")
    expect(count).to_have_text("A 保留 1 次射門")
    expect(rows.nth(1)).to_have_attribute("data-status", "threshold")
    slider.press("End")
    expect(count).to_have_text("A 保留 0 次射門")
    slider.fill("0.5")
    page.locator("#gap").select_option("2")
    switch(page, "B")
    expect(count).to_have_text("B 保留 0 次射門")
    expect(verdict.locator('tr[data-status="keep"]')).to_have_count(0)
    expect(page.locator("#scores .matrix").last).to_contain_text("0.8905")
    switch(page, "A")
    expect(count).to_have_text("A 保留 1 次射門")
    page.locator("#scores .operation").select_option("time")
    check_step(page, "scores", "time")
    expect(page.locator("#scores .matrix").last).to_contain_text("12.0530")


def exercise(page, base, device, screens):
    url = urljoin(base, LESSON)
    resources = (url, urljoin(base, SHARED))
    errors, responses = [], {}

    def capture(response):
        if response.url.startswith(resources):
            responses[response.url.split("?", 1)[0]] = response
            if response.status >= 400:
                errors.append(f"{response.status} {response.url}")

    def console(message):
        if message.type == "error" and page.url.startswith(url):
            errors.append(message.text)

    def snapshot(name):
        if screens:
            page.screenshot(path=screens / f"{device}-{name}.png")

    # Keep the Material search worker and local assets. Skip external analytics
    # and math scripts on the home page, which this standalone lesson never uses.
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort())
    page.on("response", capture)
    page.on("console", console)
    page.on("pageerror", lambda err: errors.append(str(err)) if page.url.startswith(url) else None)
    try:
        if device == "desktop":
            open_from_home(page, base)
        else:
            page.goto(url, wait_until="domcontentloaded")
        body = page.locator("body")
        expect(body).to_have_attribute("data-ready", "true", timeout=60000)
        expect(page.locator("h1")).to_contain_text("射門還是回傳")
        assert page.locator("main > section[id]").evaluate_all("xs => xs.map(s => s.id)") == STEPS
        assert page.locator("#jump option").evaluate_all("xs => xs.map(s => s.value)") == STEPS
        check_step(page, "story")
        expect(page.locator("#back")).to_be_disabled()
        expect(page.locator("#digits")).to_have_value("4")
        expect(body).to_have_attribute("data-case", "A")
        snapshot("story")
        for frame, time in ((0, "11.00"), (2, "12.50"), (1, "12.00")):
            button = page.locator(f'button[data-frame="{frame}"]')
            button.click()
            expect(button).to_have_attribute("aria-pressed", "true")
            for variant in "AB":
                expect(page.locator(f"#pitch{variant} svg title")).to_contain_text(time)
        page.locator("#next").click()
        check_step(page, "dataset")
        page.locator("#back").click()
        check_step(page, "story")
        if device == "mobile":
            expect(page.locator("#reveal")).to_be_visible()
            expect(page.locator("#drawing")).to_be_hidden()
        show_diagram(page)
        page.locator('#diagram a[data-step="ball"]').click()
        check_step(page, "ball", "conv")
        show_diagram(page)
        page.locator('#diagram a[data-step="ball"][data-op="bn"]').click()
        check_step(page, "ball", "bn")
        page.go_back(wait_until="domcontentloaded")
        check_step(page, "story")
        for step in STEPS[1:]:
            page.locator("#jump").select_option(step)
            check_step(page, step)
            expect(page).to_have_url(re.compile("#" + step + "$"))
            if step == "r5":
                inspect_conv3(page, snapshot)
            if step == "scores":
                check_scores(page, snapshot)
        expect(page.locator("#next")).to_be_disabled()
        if device == "desktop":
            verify_assets(responses, base)
        # A new document must settle on the deep link even as neighboring
        # chapters load and their placeholders turn into longer equations.
        page.goto("about:blank")
        page.goto(url + "#r5", wait_until="domcontentloaded")
        expect(body).to_have_attribute("data-ready", "true", timeout=60000)
        check_step(page, "r5", "bn1")
        page.wait_for_load_state("networkidle", timeout=60000)
        check_step(page, "r5", "bn1")
        page.keyboard.press("Alt+ArrowRight")
        check_step(page, "r6")
        page.keyboard.press("Alt+ArrowLeft")
        check_step(page, "r5")
    except Exception:
        if errors:
            print("Browser errors:", errors)
        raise
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("base_url", nargs="?", help="Site root URL including the project path")
    target.add_argument("--site", type=Path, help="Serve a local MkDocs build for this run")
    parser.add_argument("--screens", type=Path, help="Directory for screenshots")
    args = parser.parse_args()
    server = None
    if args.site:
        if not (args.site / LESSON / "index.html").is_file():
            parser.error("--site must point to a built site containing Xbotgo/shot/index.html")
        handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(args.site.resolve()))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        args.base_url = f"http://127.0.0.1:{server.server_port}/"
    if urlsplit(args.base_url).scheme not in ("http", "https"):
        parser.error("Provide an HTTP or HTTPS site root")
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    expect.set_options(timeout=10000)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome")
            for device, (width, height) in SIZES.items():
                page = browser.new_page(
                    viewport={"width": width, "height": height}, reduced_motion="reduce", locale="zh-TW"
                )
                try:
                    exercise(page, args.base_url.rstrip("/") + "/", device, args.screens)
                except Exception:
                    folder = args.screens or Path(tempfile.mkdtemp(prefix="shot-failure-"))
                    path = folder / f"{device}-failure.png"
                    page.screenshot(path=path)
                    print(f"Failure screenshot: {path}")
                    raise
                finally:
                    page.close()
                print(f"{device} {width}x{height}: passed")
            browser.close()
    finally:
        if server:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
