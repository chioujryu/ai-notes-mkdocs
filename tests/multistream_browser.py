"""Exercise the Multi-stream TCN lesson in a MkDocs build or on GitHub Pages."""

import argparse
import hashlib
import http.server
import json
import re
import threading
from functools import partial
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import expect, sync_playwright


LESSON = "vlm/multimodal/multi-stream-tcn/"
DATA = Path(__file__).resolve().parents[1] / "docs" / LESSON / "data"
STEPS = "story input acc1 acc2 gyro1 gyro2 audio1 audio2 pool phone merge fc1 fc2 head scores".split()
SIZES = {"desktop": (1440, 960), "tablet": (820, 1090), "mobile": (390, 844)}


def fixture(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def verify_assets(responses, url):
    # Compare the actual deployed resources, accounting for Windows checkouts.
    for file in DATA.parent.rglob("*"):
        if not file.is_file() or file.suffix not in {".html", ".css", ".js", ".json", ".jpg"}:
            continue
        path = file.relative_to(DATA.parent).as_posix()
        response = responses.get(urljoin(url, path))
        if path == "index.html" and response is None:
            response = responses.get(url)
        assert response is not None, f"Resource not loaded: {path}"
        assert response.ok, (path, response.status)
        local, actual = file.read_bytes(), response.body()
        if file.suffix != ".jpg":
            local = local.replace(b"\r\n", b"\n")
            actual = actual.replace(b"\r\n", b"\n")
        assert hashlib.sha256(local).digest() == hashlib.sha256(actual).digest(), path


def open_from_home(page, base):
    url = urljoin(base, LESSON)
    page.goto(urljoin(base, "vlm/"), wait_until="domcontentloaded")
    overview = page.locator("article a").evaluate_all("links => links.map(a => a.href)")
    assert url in overview or url + "index.html" in overview, "Missing VLM overview link"
    index = page.request.get(urljoin(base, "search/search_index.json")).json()
    assert any(d["location"].startswith("vlm/#") and "Multi-stream TCN" in d["title"]
               for d in index["docs"]), "Missing searchable Multi-stream TCN heading"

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
    active = page.locator('#diagram svg a[aria-current="step"]')
    expect(active).to_have_count(1)
    expect(active).to_have_attribute("data-target", step)
    expect(active).to_have_attribute("href", "#" + step)
    if step not in ("story", "scores"):
        select = section.locator("select.operation")
        if op:
            expect(select).to_have_value(op)
        op = select.input_value()
        expect(section.locator(".matrix").first).to_be_visible()
        expect(section.locator("details.inspector > summary")).to_be_visible()
    expect(active).to_have_attribute("data-op", op or ("start" if step == "story" else "compare"))
    if page.locator("#reveal").is_visible():
        compact = page.locator("#compact-step")
        expect(compact).to_be_visible()
        expect(compact).to_have_text(re.compile(r"\S+"))
        if op in ("audio", "dw") and step in ("input", "acc1"):
            expect(compact).to_contain_text("MFCC" if op == "audio" else "Depthwise")
    width, viewport = page.evaluate(
        "() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]"
    )
    assert width <= viewport + 1, f"{step}/{op} overflows horizontally: {width} > {viewport}"


def show_diagram(page):
    if not page.locator("#drawing").is_visible():
        page.locator("#reveal").click()
        expect(page.locator("#drawing.open")).to_be_visible()
        expect(page.locator("#reveal")).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#diagram svg")).to_be_visible()


def inspect_audio(page, snapshot):
    page.locator("#jump").select_option("input")
    page.locator("#input .operation").select_option("audio")
    check_step(page, "input", "audio")
    snapshot("audio")
    inspector = page.locator("#input details.inspector")
    inspector.locator("summary").click()
    grid = inspector.locator(".inspect-grid")
    cells = grid.locator("td")
    audio = fixture("input")["audio"]

    def check_values(variant, digits, row, col):
        values = audio["v" if variant == "A" else "b"]
        expected = [f"{values[i * 13 + j]:.{digits}f}"
                    for i in range(row, row + 8) for j in range(col, col + 6)]
        expect(inspector.locator("select.operand")).to_have_value("0")
        expect(cells).to_have_text(expected)
        expect(page.locator("#input .matrix td").first).to_have_text(f"{values[0]:.{digits}f}")

    check_values("A", 4, 0, 0)
    inspector.locator(".next-row").click()
    check_values("A", 4, 8, 0)
    inspector.locator(".next-col").click()
    check_values("A", 4, 8, 6)
    grid.evaluate("g => g.scrollIntoView({block:'center'})")
    expect(grid).to_be_in_viewport()
    snapshot("inspector")

    # The inspector should keep the same 48 coordinates and stay in view.
    for variant, digits in [("A", 8), ("B", 8), ("B", 4), ("A", 4)]:
        selected = page.locator(f'button[data-variant="{variant}"]')
        if selected.get_attribute("aria-pressed") != "true":
            selected.click()
        else:
            page.locator("#digits").select_option(str(digits))
        expect(selected).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#digits")).to_have_value(str(digits))
        check_values(variant, digits, 8, 6)
        expect(grid).to_be_in_viewport()
        check_step(page, "input", "audio")
    inspector.locator("summary").click()


def check_scores(page):
    rows = page.locator("#scores tbody tr[data-label]")
    expect(rows).to_have_count(51)
    labels = fixture("labels")
    scores = fixture("head")["y"]
    actual = rows.evaluate_all("rows => Object.fromEntries(rows.map(r => [r.dataset.label, r.textContent]))")
    assert set(actual) == set(labels)
    for i, label in enumerate(labels):
        a, b = (f"{scores[key][i]:.4f}" for key in ("v", "b"))
        assert re.search(re.escape(a) + ".*" + re.escape(b), actual[label], re.S), (label, actual[label])
    for label in ("Talking", "Walking"):
        expect(page.locator(f'#scores tr[data-label="{label}"]')).to_be_visible()
    # Re-rendering a table must not scroll the row the reader is comparing away.
    row = rows.nth(27)
    row.evaluate("r => r.scrollIntoView({block:'center'})")
    y = row.bounding_box()["y"]
    for action in ("B", "8", "A", "4"):
        if action.isdigit():
            page.locator("#digits").select_option(action)
        else:
            page.locator(f'button[data-variant="{action}"]').click()
        assert abs(row.bounding_box()["y"] - y) < 2


def exercise(page, base, device, screens):
    url = urljoin(base, LESSON)
    errors = []
    responses = {}

    def capture(response):
        if response.url.startswith(url):
            responses[response.url] = response
        if response.url.startswith(url) and response.status >= 400:
            errors.append(f"{response.status} {response.url}")

    def snapshot(name):
        if screens:
            page.screenshot(path=screens / f"{device}-{name}.png")

    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort())
    page.on("response", capture)
    page.on("pageerror", lambda e: errors.append(str(e)) if page.url.startswith(url) else None)
    if device == "desktop":
        open_from_home(page, base)
    else:
        page.goto(url, wait_until="domcontentloaded")
    expect(page.locator("body[data-ready]")).to_be_attached(timeout=60000)
    expect(page.locator("h1")).to_contain_text("Multi-stream TCN", ignore_case=True)
    assert page.locator("main > section[id]").evaluate_all("xs => xs.map(s => s.id)") == STEPS
    check_step(page, "story")
    expect(page.locator("#back")).to_be_disabled()
    expect(page.locator("#digits")).to_have_value("4")
    expect(page.locator('button[data-variant="A"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator('button[data-variant="B"]')).to_have_attribute("aria-pressed", "false")
    page.wait_for_function("document.querySelector('.opening img').complete", timeout=90000)
    assert page.locator(".opening img").evaluate("img => img.naturalWidth === 1881")
    snapshot("story")

    # Landing in a chapter without an operation selector must keep keyboard focus.
    show_diagram(page)
    page.locator('#diagram a[data-target="merge"]').press("Enter")
    check_step(page, "merge")
    assert page.evaluate("document.activeElement.closest('#merge') !== null")
    page.go_back(wait_until="domcontentloaded")
    check_step(page, "story")

    page.locator("#next").click()
    check_step(page, "input")
    page.locator("#back").click()
    check_step(page, "story")
    show_diagram(page)
    if page.locator("#reveal").is_visible():
        page.keyboard.press("Escape")
        expect(page.locator("#drawing")).to_be_hidden()
        show_diagram(page)
    page.locator('#diagram a[data-target="acc1"]').click()
    check_step(page, "acc1")
    page.keyboard.press("Alt+ArrowRight")
    check_step(page, "acc2")
    page.keyboard.press("Alt+ArrowLeft")
    check_step(page, "acc1")
    show_diagram(page)
    page.locator('#diagram a[data-target="acc1"][data-op="dw"]').click()
    check_step(page, "acc1", "dw")
    snapshot("depthwise")
    show_diagram(page)
    page.locator("#overview").click()
    expect(page.locator('#diagram a[data-target="scores"]')).to_be_visible()
    check_step(page, "acc1", "dw")
    page.locator("#overview").click()
    if page.locator("#reveal").is_visible():
        page.keyboard.press("Escape")

    inspect_audio(page, snapshot)
    for step in STEPS[2:]:
        page.locator("#jump").select_option(step)
        check_step(page, step)
        expect(page).to_have_url(re.compile("#" + step + "$"))
        if step == 'fc2':
            book = page.locator('#fc2 details.inspector')
            book.locator('summary').click()
            book.locator('.operand').select_option('1')
            for axis, last in [('row', '2047'), ('col', '1023')]:
                field = book.locator('input.' + axis)
                field.fill(last)
                field.press("Enter")
                expect(book.locator('.next-' + axis)).to_be_disabled()
            expect(book.locator('.inspect-grid td')).to_have_count(1)
            book.locator('summary').click()
        if step == 'head':
            page.locator('#head .operation').select_option('sigmoid')
            check_step(page, 'head', 'sigmoid')
            expect(page.locator('#sigmoid-steps tbody tr')).to_have_count(5)
    expect(page.locator("#next")).to_be_disabled()
    check_scores(page)
    snapshot("scores")
    if device == "desktop":
        verify_assets(responses, url)
        # A tall, cold deep link must remain on scores while its table arrives.
        page.set_viewport_size({"width": 1440, "height": 1200})
        page.goto(url + "#scores", wait_until="domcontentloaded")
        page.reload(wait_until="domcontentloaded")
        check_step(page, "scores")
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("base_url", nargs="?", help="Site root, e.g. http://127.0.0.1:8000/")
    target.add_argument("--site", type=Path, help="Serve a local MkDocs build for this run")
    parser.add_argument("--screens", type=Path, help="Optional screenshot directory")
    args = parser.parse_args()
    if args.site:
        handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(args.site.resolve()))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        args.base_url = f"http://127.0.0.1:{server.server_port}/"
    if urlsplit(args.base_url).scheme not in ("http", "https"):
        parser.error("Provide an HTTP or HTTPS site root")
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    expect.set_options(timeout=10000)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for device, (width, height) in SIZES.items():
            page = browser.new_page(
                viewport={"width": width, "height": height}, reduced_motion="reduce", locale="zh-TW"
            )
            try:
                exercise(page, args.base_url.rstrip("/") + "/", device, args.screens)
            except Exception:
                if args.screens:
                    page.screenshot(path=args.screens / f"{device}-failure.png")
                raise
            finally:
                page.close()
            print(f"{device} {width}x{height}: passed")
        browser.close()


if __name__ == "__main__":
    main()
