"""Check LLaVA in a local MkDocs build or on GitHub Pages using Chrome."""

import argparse
import re
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import expect, sync_playwright


LESSON = "vlm/generative/llava/"
STEPS = (
    "story input patch embed pos vq va select proj1 proj2 text merge "
    "lq la ffn norm head cache"
).split()
SIZES = {"desktop": (1440, 960), "tablet": (820, 1090), "mobile": (390, 844)}


def open_from_home(page, base):
    url = urljoin(base, LESSON)
    page.goto(urljoin(base, "vlm/"), wait_until="domcontentloaded")
    expect(page.locator('article a[href="generative/llava/"]')).to_be_attached()
    index = page.request.get(urljoin(base, "search/search_index.json")).json()
    assert any(d["location"].startswith("vlm/#") and "LLaVA" in d["title"] for d in index["docs"])
    page.goto(base, wait_until="domcontentloaded")
    # Material builds the navigation as nested checkboxes. Expand only the
    # parents of this link, as several other sections share the same titles.
    entry = page.locator(f'nav a[href$="{LESSON}"], nav a[href$="{LESSON}index.html"]').first
    expect(entry).to_be_attached()
    assert entry.evaluate("a => a.href") in (url, url + "index.html")
    for item in page.locator("li.md-nav__item--nested", has=entry).all():
        if not item.locator(":scope > input.md-nav__toggle").is_checked():
            item.locator(":scope > label.md-nav__link").click()
    entry.click()
    page.wait_for_url(url + "*", wait_until="domcontentloaded")


def check_step(page, step, op=None):
    expect(page.locator("#jump")).to_have_value(step)
    active = page.locator('#diagram a[aria-current="step"]')
    expect(active).to_have_count(1)
    expect(active).to_have_attribute("data-target", step)
    expect(active).to_have_attribute("href", "#" + step)
    if page.locator("#reveal").is_visible():
        expect(page.locator("#compact-step")).to_be_visible()
        expect(page.locator("#compact-step")).to_have_text(active.get_attribute("aria-label").split("，")[0])
    if op:
        expect(active).to_have_attribute("data-op", op)
        expect(page.locator(f"#{step} .operation option:checked")).to_have_attribute("data-op", op)
    expect(page.locator("#" + step)).to_be_in_viewport()
    width, viewport = page.evaluate(
        "() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]"
    )
    assert width <= viewport + 1, f"{step} overflows horizontally: {width} > {viewport}"


def show_diagram(page):
    if not page.locator("#drawing").is_visible():
        page.locator("#reveal").click()
        expect(page.locator("#reveal")).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#diagram svg")).to_be_visible()


def switch(page, variant, answer):
    button = page.locator(f'button[data-variant="{variant}"]')
    button.click()
    expect(button).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#answer")).to_contain_text(answer)
    expect(page.locator("#stop")).to_contain_text("</s>")


def exercise(page, base, device, screens):
    url = urljoin(base, LESSON)
    errors = []

    def capture(response):
        if response.url.startswith(url) and response.status >= 400:
            errors.append(f"{response.status} {response.url}")

    def snapshot(name):
        if screens:
            page.screenshot(path=screens / f"{device}-{name}.png")

    # Exclude unrelated third-party analytics, fonts and MathJax in Material.
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort())
    page.on("response", capture)
    page.on("pageerror", lambda e: errors.append(str(e)) if page.url.startswith(url) else None)
    if device == "desktop":
        open_from_home(page, base)
    else:
        page.goto(url, wait_until="domcontentloaded")
    expect(page.locator("h1")).to_contain_text("LLaVA", ignore_case=True)
    assert page.locator("main > section[id]").evaluate_all("xs => xs.map(s => s.id)") == STEPS
    expect(page.locator("body[data-ready]")).to_be_attached(timeout=60000)
    check_step(page, "story")
    expect(page.locator("#back")).to_be_disabled()
    expect(page.locator("#answer")).to_contain_text("red")
    snapshot("story")

    page.locator("#next").click()
    check_step(page, "input")
    page.locator("#back").click()
    check_step(page, "story")
    show_diagram(page)
    if page.locator("#reveal").is_visible():
        page.keyboard.press("Escape")
        expect(page.locator("#drawing")).to_be_hidden()
        show_diagram(page)
    page.locator('#diagram a[data-target="vq"]').click()
    check_step(page, "vq")
    page.keyboard.press("Alt+ArrowRight")
    check_step(page, "va")
    page.keyboard.press("Alt+ArrowLeft")
    check_step(page, "vq")
    page.go_back()
    check_step(page, "va")
    expect(page).to_have_url(re.compile(r"#va$"))
    page.locator("#proj2").evaluate("s => s.scrollIntoView({block:'start'})")
    check_step(page, "proj2")

    jump = page.locator("#jump")
    for step in STEPS[1:]:
        jump.select_option(step)
        check_step(page, step)
        expect(page).to_have_url(re.compile("#" + step + "$"))
        expect(page.locator(f"#{step} .workbook .matrix").first).to_be_visible()
    expect(page.locator("#next")).to_be_disabled()

    # Compare both runs at the exact same operation. The selected workbook
    # and the diagram should survive precision and input changes.
    jump.select_option("input")
    show_diagram(page)
    page.locator('#diagram a[data-op="normalize"]').click()
    check_step(page, "input", "normalize")
    matrices = page.locator("#input .workbook .matrix")
    four = matrices.all_text_contents()
    page.locator("#digits").select_option("8")
    eight = matrices.all_text_contents()
    assert four != eight and re.search(r"\.\d{8}", " ".join(eight)), "precision unchanged"
    normalized = page.locator("#input .paper .equation").nth(2).locator(".matrix").last
    expect(page.locator("#pixel-eq")).to_contain_text(normalized.locator("td").first.inner_text())
    switch(page, "B", "green")
    expect(page.locator("#pixel-eq")).to_contain_text(normalized.locator("td").first.inner_text())
    check_step(page, "input", "normalize")
    assert eight != matrices.all_text_contents(), "lamp values did not change"
    snapshot("pixels")
    switch(page, "A", "red")
    page.locator("#digits").select_option("4")
    assert matrices.all_text_contents() == four
    check_step(page, "input", "normalize")

    jump.select_option("vq")
    page.locator("#vq .layer").select_option("23")
    expect(page.locator("#va .layer")).to_have_value("23")
    page.locator("#vq .operation").select_option("1")
    check_step(page, "vq", "q")
    page.locator("#vq .following").click()
    check_step(page, "vq", "k")
    page.locator("#vq .previous").click()
    check_step(page, "vq", "q")

    jump.select_option("pos")
    show_diagram(page)
    page.locator('#diagram a[data-target="vq"]').click()
    check_step(page, "vq", "ln")
    expect(page.locator("#vq .layer")).to_have_value("1")
    jump.select_option("norm")
    show_diagram(page)
    page.locator('#diagram a[data-target="ffn"]').click()
    check_step(page, "ffn", "res2")
    expect(page.locator("#ffn .layer")).to_have_value("32")
    jump.select_option("lq")
    expect(page.locator("#lq .layer")).to_have_value("32")
    expect(page.locator("#cache .layer")).to_have_value("32")
    show_diagram(page)
    page.locator("#overview").click()
    expect(page.locator('#diagram a[data-target="input"]')).to_be_visible()
    check_step(page, "lq")
    page.locator("#overview").click()
    snapshot("diagram")
    page.locator('#diagram a[data-op="rope"]').click()
    check_step(page, "lq", "rope")
    switch(page, "B", "green")
    expect(page.locator("#lq .layer")).to_have_value("32")
    check_step(page, "lq", "rope")
    snapshot("rope")
    jump.select_option("cache")
    check_step(page, "cache")
    snapshot("stop")
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Site root, e.g. http://127.0.0.1:8000/")
    parser.add_argument("--screens", type=Path, help="Optional screenshot directory")
    args = parser.parse_args()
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
