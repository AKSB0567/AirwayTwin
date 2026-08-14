"""Open the Airway Endoscopy 3D tab; verify it renders and screenshot default + 16-V1 3D."""
import re
from playwright.sync_api import sync_playwright

def safe(s): return str(s).encode("ascii", "replace").decode()

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    pg = b.new_page(viewport={"width": 1500, "height": 1250})
    pg.goto("http://localhost:8503", wait_until="domcontentloaded", timeout=60000)
    pg.wait_for_selector('button[role="tab"]', timeout=120000)
    pg.get_by_role("tab", name="Airway Endoscopy 3D").click()

    # wait for the block's FIRST heading (proves the mod_endo block executed)
    try:
        pg.wait_for_selector("text=faithful reconstruction from calibrated video", timeout=40000)
        print("OK block heading rendered")
    except Exception as ex:
        print("FAIL heading not found:", safe(ex)[:120])

    pg.wait_for_timeout(2500)
    body = safe(pg.locator("body").inner_text())
    for probe in ["Airway Endoscopy 3D", "Scope calibration", "up-to-scale",
                  "dense multi-view", "reconstruction pending", "16-V1"]:
        print(f"  DOM has {probe!r:42}: {probe in body}")

    exc = pg.locator('[data-testid="stException"]').all_inner_texts()
    print("exceptions:", len(exc), safe(exc[0][:400]) if exc else "")

    pg.screenshot(path="analysis_out/endoscopy/app_tab_default.png", full_page=True)
    print("saved default state")

    # select 16-V1 (label is now '16-V1  ●3D')
    try:
        pg.get_by_role("radio", name=re.compile("16-V1")).click(timeout=15000)
        print("selected 16-V1")
    except Exception as ex:
        print("radio select failed:", safe(ex)[:150])
    pg.wait_for_timeout(9000)                    # let three.js render the dense mesh
    pg.screenshot(path="analysis_out/endoscopy/app_tab_16v1.png", full_page=True)
    print("saved 16-V1 state")
    b.close()
