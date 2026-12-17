"""Verify the VideoMAE lesson in a local MkDocs build or on GitHub Pages."""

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


LESSON = "video/videomae/"
ROOT = Path(__file__).resolve().parents[1] / "docs" / LESSON
SIZES = {"desktop": (1440, 960), "tablet": (820, 1090), "mobile": (390, 844)}
STEPS = "story input tube project pos mask encoder bridge join decoder head target loss transfer".split()
LAYERS = {"encoder": 12, "decoder": 4}
OPS = "ln1 qkv split score softmax mix merge out add1 ln2 fc1 gelu fc2 add2".split()


def verify_assets(responses, url):
    """Hash responses consumed by the page, including lazy data and lossless frame sheets."""
    text = {".html", ".css", ".js", ".json", ".svg"}
    count = 0
    for file in ROOT.rglob("*"):
        if file.suffix not in text | {".png", ".webp", ".jpg"}:
            continue
        path = file.relative_to(ROOT).as_posix()
        response = responses.get(urljoin(url, path))
        if path == "index.html" and response is None:
            response = responses.get(url)
        assert response is not None, f"Never loaded by Chrome: {path}"
        assert response.ok, (path, response.status)
        actual, expected = response.body(), file.read_bytes()
        if file.suffix in text:
            actual = actual.replace(b"\r\n", b"\n")
            expected = expected.replace(b"\r\n", b"\n")
        assert hashlib.sha256(actual).digest() == hashlib.sha256(expected).digest(), path
        count += 1
    print(f"Verified SHA-256 of {count} VideoMAE resources received by Chrome")


def open_from_home(page, base):
    url = urljoin(base, LESSON)
    index = page.request.get(urljoin(base, "search/search_index.json"))
    assert index.ok, (index.status, index.url)
    assert any(item["location"].startswith("video/#") and "VideoMAE" in item["title"]
               for item in index.json()["docs"]), "Missing searchable VideoMAE heading"
    page.goto(urljoin(base, "vision/tasks/video-understanding/"), wait_until="domcontentloaded")
    links = page.locator("article a").evaluate_all("xs => xs.map(a => a.href)")
    assert url in links or url + "index.html" in links, "Missing Video Understanding link"

    page.goto(base, wait_until="domcontentloaded")
    query = page.locator("input[data-md-component='search-query']")
    query.click()
    query.fill("VideoMAE")
    hit = page.locator('.md-search-result a[href*="video/"]').first
    expect(hit).to_be_visible(timeout=30000)
    hit.click()
    page.wait_for_url(urljoin(base, "video/") + "*", wait_until="domcontentloaded")
    page.locator('article a[href*="videomae/"]').first.click()
    page.wait_for_url(url + "*", wait_until="domcontentloaded")
    expect(page.locator("h1")).to_contain_text("VideoMAE")
    expect(page.locator("body")).to_have_attribute("data-ready", "true", timeout=60000)

    # Expand only the ancestors of this entry, as Material reuses labels.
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
    expect(page.locator("#jump")).to_have_value(step)
    expect(section).to_be_in_viewport()
    if step not in ("story", "transfer"):
        expect(section.locator(".workbook .matrix").first).to_be_visible(timeout=60000)
    active = page.locator('#diagram a[aria-current="step"]')
    expect(active).to_have_count(1)
    expect(active).to_have_attribute("data-step", step)
    expect(active).to_have_attribute("href", "#" + step)
    if step in LAYERS:
        picker = section.locator("select.op")
        if op:
            expect(picker).to_have_value(op)
        expect(active).to_have_attribute("data-op", picker.input_value())
    width, viewport = page.evaluate(
        "() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]"
    )
    assert width <= viewport + 1, f"{step}/{op} overflows: {width} > {viewport}"


def show_diagram(page):
    reveal = page.locator("#reveal")
    if reveal.is_visible() and reveal.get_attribute("aria-expanded") != "true":
        reveal.click()
        expect(reveal).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#diagram svg")).to_be_visible()


def inspect_block(page, step, device, snapshot):
    section = page.locator("#" + step)
    picker, layer = section.locator("select.op"), section.locator("select.layer")
    assert picker.locator("option").evaluate_all("xs => xs.map(x => x.value)") == OPS
    assert layer.locator("option").evaluate_all("xs => xs.map(x => Number(x.value))") == list(
        range(1, LAYERS[step] + 1)
    )
    show_diagram(page)
    page.locator("#overview").click()
    expect(page.locator('#diagram a[data-step="input"]')).to_be_visible()
    expect(page.locator('#diagram a[aria-current="step"]')).to_have_attribute("data-step", step)
    page.locator("#overview").click()
    snapshot(step + "-diagram")
    page.locator('#diagram a[data-op="softmax"]').click()
    check_step(page, step, "softmax")
    expect(section.locator(".vm-heat svg")).to_have_count(8)
    expect(section.locator(".vm-heat svg rect")).to_have_count(160 if step == "encoder" else 1568)
    section.locator(".vm-heat").evaluate("heat => heat.scrollIntoView({block:'center'})")
    snapshot(step + "-softmax")

    # Exercise every operation on every viewport. Loading all 16 full layers
    # on desktop also lets us check the exact resources fetched from Pages.
    for op in OPS:
        picker.select_option(op)
        check_step(page, step, op)
    matrices = section.locator(".workbook .matrix")
    numbers = matrices.last.text_content()
    layers = range(2, LAYERS[step] + 1) if device == "desktop" else [LAYERS[step]]
    for n in layers:
        layer.select_option(str(n))
        expect(layer).to_have_value(str(n))
        expect(matrices.last).not_to_have_text(numbers, timeout=60000)
        check_step(page, step, "add2")
        expect(page.locator("#diagram svg")).to_contain_text(f"{n} / {LAYERS[step]}")
        numbers = matrices.last.text_content()
    page.locator("#digits").select_option("8")
    expect(matrices.last).to_contain_text(re.compile(r"\.\d{8}"))
    expect(layer).to_have_value(str(LAYERS[step]))
    check_step(page, step, "add2")
    page.locator("#digits").select_option("4")
    expect(matrices.last).to_have_text(numbers)
    matrices.last.evaluate("m => m.scrollIntoView({block:'center'})")
    snapshot(step + "-matrix")


def exercise(page, base, device, screens):
    url = urljoin(base, LESSON)
    errors, responses = [], {}

    def capture(response):
        if response.url.startswith(url):
            responses[response.url.split("?", 1)[0]] = response
            if not response.ok:
                errors.append(f"{response.status} {response.url}")

    def snapshot(name):
        if screens:
            page.screenshot(path=screens / f"{device}-{name}.png")

    # Exclude third-party analytics and MathJax on Material's home page.
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort())
    page.on("response", capture)
    page.on("pageerror", lambda e: errors.append(str(e)) if page.url.startswith(url) else None)
    page.on("console", lambda m: errors.append(m.text)
            if m.type == "error" and page.url.startswith(url) else None)
    if device == "desktop":
        open_from_home(page, base)
    else:
        page.goto(url, wait_until="domcontentloaded")
    body = page.locator("body")
    expect(body).to_have_attribute("data-ready", "true", timeout=60000)
    expect(page.locator("h1")).to_contain_text("VideoMAE")
    assert page.locator("#jump option").evaluate_all("xs => xs.map(s => s.value)") == STEPS
    check_step(page, "story")
    expect(page.locator("#film figure")).to_have_attribute("aria-busy","false", timeout=90000)
    assert not any(p.endswith(("/error.webp","/restored.webp")) for p in responses), "Results loaded before reaching the chapter"
    expect(page.locator("#back")).to_be_disabled()
    expect(page.locator("#digits")).to_have_value("4")
    if device != "desktop":
        expect(page.locator("#reveal")).to_be_visible()
        expect(page.locator("#diagram")).to_be_hidden()
    snapshot("story")
    expect(page.locator("#film [data-vm-frame]")).to_have_count(16)
    for n in ("15", "0", "6"):
        thumb = page.locator(f'#film [data-vm-frame="{n}"]')
        thumb.click()
        expect(thumb).to_have_attribute("aria-current", "true")
        expect(page.locator("#film .vm-seek")).to_have_value(n)
        expect(page.locator("#film figure")).to_have_attribute("data-frame", n)
        expect(page.locator("#film .vm-output")).to_contain_text("樣本 " + n)
    play = page.locator("#film .vm-play")
    play.click()
    expect(page.locator("#film .vm-seek")).to_have_value("15")
    expect(play).to_contain_text("播放")
    page.locator("#next").click()
    check_step(page, "input")
    page.locator("#back").click()
    check_step(page, "story")
    show_diagram(page)
    page.locator('#diagram a[data-step="mask"]').click()
    check_step(page, "mask")
    page.go_back(wait_until="domcontentloaded")
    check_step(page, "story")
    page.locator("#project").evaluate("s => s.scrollIntoView({block:'start'})")
    check_step(page, "project")
    for step in STEPS[1:]:
        page.locator("#jump").select_option(step)
        check_step(page, step)
        expect(page).to_have_url(re.compile("#" + step + "$"))
        if step in LAYERS:
            inspect_block(page, step, device, snapshot)
        elif step in ("tube", "mask", "join", "transfer"):
            snapshot(step)
        elif step == "loss":
            expect(page.locator("#results figure")).to_have_attribute("aria-busy","false", timeout=90000)
            mse = json.loads((ROOT / "data/meta.json").read_text(encoding="utf8"))["mse"]
            for digits in (4, 8, 4):
                page.locator("#digits").select_option(str(digits))
                expect(page.locator("#mse")).to_have_text(f"{mse:.{digits}f}")
            slider = page.locator("#results .vm-seek")
            slider.press("End")
            expect(slider).to_have_value("15")
            expect(page.locator("#results figure")).to_have_attribute("data-frame", "15")
            slider.press("Home")
            expect(slider).to_have_value("0")
            expect(page.locator("#results figure")).to_have_attribute("data-frame", "0")
            page.locator("#results").evaluate("fig => fig.scrollIntoView({block:'center'})")
            snapshot("results")
    expect(page.locator("#next")).to_be_disabled()
    if device == "desktop":
        page.wait_for_load_state("networkidle", timeout=60000)
        verify_assets(responses, url)

    # Neighboring lazy equations must not displace a fresh deep link.
    page.goto("about:blank")
    page.goto(url + "#decoder", wait_until="domcontentloaded")
    expect(body).to_have_attribute("data-ready", "true", timeout=60000)
    page.wait_for_load_state("networkidle", timeout=60000)
    check_step(page, "decoder", "ln1")
    page.keyboard.press("Alt+ArrowRight")
    check_step(page, "head")
    page.keyboard.press("Alt+ArrowLeft")
    check_step(page, "decoder")
    if device == "mobile":
        page.set_viewport_size({"width": 640, "height": 360})
        page.locator("#jump").select_option("bridge")
        page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))")
        check_step(page, "bridge")
    if device == "desktop":
        # Hold the second layer in flight while the user navigates the operation menu.
        request = "**/data/decoder2.json"
        waiting = []
        page.route(request, lambda route: waiting.append(route))
        with page.expect_request(request):
            page.locator("#decoder .layer").select_option("2")
        try:
            expect(page.locator("#decoder .op")).to_be_disabled(timeout=2000)
            expect(page.locator("#decoder .pickers button").last).to_be_disabled(timeout=2000)
        finally:
            for route in waiting:
                route.continue_()
            page.unroute(request)
        expect(page.locator("#decoder .op")).to_be_enabled(timeout=60000)
        check_step(page, "decoder", "ln1")
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("base_url", nargs="?", help="Site root URL including the project path")
    target.add_argument("--site", type=Path, help="Serve a local MkDocs build")
    parser.add_argument("--screens", type=Path, help="Save screenshots in this directory")
    args = parser.parse_args()
    server = None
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
                    folder = args.screens or Path(tempfile.mkdtemp(prefix="videomae-failure-"))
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
