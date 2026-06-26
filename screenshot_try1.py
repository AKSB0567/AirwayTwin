"""Drive system Chrome to the app, open the 'Try 1' tab, screenshot it."""
import sys
from playwright.sync_api import sync_playwright

import os
URL = "http://localhost:8503"
TABNAME = os.environ.get("TABNAME", "Try 1")
OUT = os.environ.get("OUT", "analysis_out/try1_tab.png")

with sync_playwright() as p:
    browser = p.chromium.launch(
        channel="chrome", headless=True,
        args=["--enable-webgl", "--ignore-gpu-blocklist",
              "--use-gl=angle", "--use-angle=swiftshader",
              "--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width": 1500, "height": 1300}, device_scale_factor=1)
    # Streamlit keeps a websocket open -> networkidle never settles; use domcontentloaded + explicit waits.
    page.goto(URL, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector('[role="tab"]', timeout=40000)
    page.wait_for_timeout(2500)
    tab = page.locator('[role="tab"]', has_text=TABNAME)
    tab.first.click(timeout=20000)
    print(f"clicked '{TABNAME}' tab; waiting for 3D viewers to render...")
    page.wait_for_timeout(11000)   # let the three.js component iframes load + draw
    # diagnostics
    for txt in ["Coworker (UD) Deliveries", "auto-detected organ", "Ground Truth", "UD Prediction", "No UD deliveries"]:
        print(f"  has '{txt}':", page.get_by_text(txt, exact=False).count())
    errs = page.locator('[data-testid="stException"], .stException, [data-testid="stAlert"]')
    print("  alerts/exceptions:", errs.count())
    if errs.count():
        print("  first alert:", errs.first.inner_text()[:300])
    print("  iframes on page:", page.locator("iframe").count())
    page.screenshot(path=OUT, full_page=True)
    page.screenshot(path="analysis_out/try1_tab_viewport.png")
    print("saved", OUT)
    browser.close()
