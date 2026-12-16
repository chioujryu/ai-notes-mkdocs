"""Exercise the built MkDocs site locally or on GitHub Pages with real Chrome."""

import argparse
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import expect, sync_playwright


LESSON = "vision/tasks/tracknetv6.html"
STEPS = (
    "story input e1 e2 e3 e4 e5 pyramid haar wave fusion cscp keys scores gate "
    "pcc correct am2 am3 am4 ab4 heads heat coords"
).split()
SIZES = {"desktop": (1440, 960), "tablet": (820, 1090), "mobile": (390, 844)}


def open_from_home(page, base):
    # Open each parent in the Material sidebar, even when other lessons have
    # identical parent labels such as "Tasks".
    page.goto(base, wait_until="commit")
    entry = page.locator(f'nav a[href$="{LESSON}"]').first
    expect(entry).to_be_attached()
    assert entry.evaluate("a => a.href") == urljoin(base, LESSON)
    parents = page.locator("li.md-nav__item--nested", has=entry)
    for parent in parents.all():
        if not parent.locator(":scope > input.md-nav__toggle").is_checked():
            parent.locator(":scope > label.md-nav__link").click()
    entry.click()
    page.wait_for_url(urljoin(base, LESSON), wait_until="domcontentloaded")


def check_step(page, step):
    expect(page.locator("#jump")).to_have_js_property("selectedIndex", STEPS.index(step))
    selected = page.locator('#diagram svg a[aria-current="step"]')
    expect(selected).to_have_count(1)
    expect(selected).to_have_attribute("data-target", step)
    expect(selected).to_have_attribute("href", "#" + step)
    expect(page.locator("#" + step)).to_be_in_viewport()
    width, viewport = page.evaluate(
        "() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]"
    )
    assert width <= viewport + 1, f"{step} overflows horizontally: {width} > {viewport}"


def show_diagram(page):
    if not page.locator("#diagram svg").is_visible():
        page.locator("#reveal").click()
    expect(page.locator("#diagram svg")).to_be_visible()


def exercise(page, base, device, screens):
    url = urljoin(base, LESSON)
    errors = []
    # Ignore unrelated external scripts on the MkDocs home page, but capture
    # lesson startup errors before the data-ready flag is set.
    def record_error(error):
        if page.url.split("#")[0] == url:
            errors.append(str(error))

    page.on("pageerror", record_error)
    if device == "desktop":
        open_from_home(page, base)
    else:
        page.goto(url, wait_until="domcontentloaded")
    expect(page.locator("body[data-ready]")).to_be_attached(timeout=30000)
    expect(page.locator("h1")).to_contain_text("TrackNet", ignore_case=True)
    assert page.locator("main section[id]").evaluate_all("list => list.map(s => s.id)") == STEPS
    check_step(page, "story")
    expect(page.locator("#back")).to_be_disabled()
    if screens:
        page.screenshot(path=screens / f"{device}.png")

    page.locator("#next").click()
    check_step(page, "input")
    page.locator("#back").click()
    check_step(page, "story")
    show_diagram(page)
    page.locator('#diagram a[data-target="e1"]').click()
    check_step(page, "e1")
    page.keyboard.press("Alt+ArrowRight")
    check_step(page, "e2")
    page.locator("#e4").evaluate("section => section.scrollIntoView({block:'start'})")
    check_step(page, "e4")

    jump = page.locator("#jump")
    jump.select_option(index=STEPS.index("scores"))
    check_step(page, "scores")
    show_diagram(page)
    expect(page.locator('#diagram a[href="#keys"]')).to_be_visible()
    page.locator("#overview").click()
    expect(page.locator('#diagram a[href="#e1"]')).to_be_visible()
    check_step(page, "scores")
    page.locator("#overview").click()
    expect(page.locator('#diagram a[href="#keys"]')).to_be_visible()
    if page.locator("#reveal").is_visible():
        page.locator("#reveal").click()
    matrices = page.locator("#scores .workbook .matrix")
    page.locator("#digits").select_option("4")
    expect(matrices.first).to_be_visible()
    short = matrices.all_text_contents()
    page.locator("#digits").select_option("8")
    assert short != matrices.all_text_contents(), "precision selector left matrix values unchanged"
    matrices.first.scroll_into_view_if_needed()
    check_step(page, "scores")
    if screens:
        page.screenshot(path=screens / f"{device}-scores.png")

    for step in ("haar", "pcc", "am4", "ab4", "heat", "coords"):
        jump.select_option(index=STEPS.index(step))
        check_step(page, step)
        if step != "coords":
            expect(page.locator(f"#{step} .workbook .matrix").first).to_be_visible()
        if step == "pcc":
            picker = page.locator("#pcc .workbook select")
            picker.select_option(index=5)
            current = page.locator('#diagram a[aria-current="step"]')
            expect(current).to_have_attribute("aria-label", "三個雙路 RepVGG")
            show_diagram(page)
            page.locator('#diagram a[data-target="pcc"][data-slot="0"]').click()
            expect(picker).to_have_js_property("selectedIndex", 4)
    expect(page.locator("#next")).to_be_disabled()
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="MkDocs root, e.g. http://127.0.0.1:8000/")
    parser.add_argument("--screens", type=Path, help="Optional directory for viewport screenshots")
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
