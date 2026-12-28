"""Browser smoke test for the GitHub Pages site in docs/.

Not collected by pytest. Run it with:  python tests/site_smoke.py
It needs Playwright for Python and a Chromium build (playwright install chromium).
"""

import functools
import http.server
import os
import sys
import threading

from playwright.sync_api import sync_playwright

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def serve():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=DOCS)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def check(browser, width, height, base):
    problems = []
    ctx = browser.new_context(viewport={"width": width, "height": height})
    page = ctx.new_page()
    page.on("console", lambda m: problems.append("console " + m.type + ": " + m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: problems.append("pageerror: " + str(e)))
    page.goto(base + "/index.html", wait_until="load")
    page.wait_for_timeout(500)

    overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
    if overflow > 0:
        problems.append(f"horizontal overflow of {overflow}px at {width}px")

    page.fill("#bpe-input", "the cat sat on the mat. the bat sat on the hat.")
    page.wait_for_timeout(600)
    page.focus("#scrub")
    page.keyboard.press("Home")
    page.wait_for_timeout(500)
    page.click("#fwd")
    page.wait_for_timeout(700)
    merges = page.inner_text("#n-merges")
    if merges in ("", "0"):
        problems.append("stepping forward did not apply a merge")
    if page.locator("#ledger li").count() == 0:
        problems.append("the pair ledger is empty after a merge")

    page.click("[data-model=scaled]")
    page.wait_for_timeout(700)
    if page.locator(".arch .ghost").count() != 0:
        problems.append("leftover morph ghosts after switching models")

    if width < 860:
        page.click("#menu-btn")
        page.wait_for_timeout(300)
        if page.get_attribute("#menu-btn", "aria-expanded") != "true":
            problems.append("the menu button did not open the menu")

    ctx.close()
    return problems


def main():
    httpd = serve()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    failed = False
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.environ.get("SMOKE_CHANNEL") or None)
        for width, height in ((390, 844), (1440, 900)):
            for problem in check(browser, width, height, base):
                failed = True
                print(f"[{width}px] {problem}")
        browser.close()
    httpd.shutdown()
    if failed:
        sys.exit(1)
    print("site smoke test passed at 390px and 1440px")


if __name__ == "__main__":
    main()
