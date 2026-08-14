"""Capture all four 3D tabs, proving the five-panel grid never breaks apart.

The point of the layout is that the clip and the three CT planes stay put while
only the top-right panel changes, so every tab is checked for all five panels —
a screenshot alone would not catch the clip quietly unloading.
"""
import re
import os
from playwright.sync_api import sync_playwright

OUT = "analysis_out/airway_twin"
TABS = [("atm", "CT airway tree"), ("recon", "Reconstruction"),
        ("lumen", "Lumen & rings"), ("planning", "Planning")]
os.makedirs(OUT, exist_ok=True)


def safe(s):
    return str(s).encode("ascii", "replace").decode()


with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    pg = b.new_page(viewport={"width": 1760, "height": 1080})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.type + ": " + m.text) if m.type == "error" else None)

    pg.goto("http://localhost:8503", wait_until="domcontentloaded", timeout=90000)
    pg.wait_for_timeout(8000)
    pg.get_by_text(re.compile("Airway Digital Twin")).first.click()
    pg.wait_for_timeout(11000)
    fr = pg.frame_locator("iframe").first

    # land on a case that actually reconstructed, so the 3D tabs have something
    fr.locator(".case").nth(0).click()
    pg.wait_for_timeout(4000)

    for mode, label in TABS:
        fr.locator(f'.modebar button[data-mode="{mode}"]').click()
        pg.wait_for_timeout(3800)
        if mode == "planning":
            fr.locator("#expand").evaluate(
                "el => { el.value = 25; el.dispatchEvent(new Event('input')); }")
            pg.wait_for_timeout(2500)

        # all five panels must still be alive on every tab
        clip = fr.locator("#vid").evaluate(
            "el => ({src:(el.currentSrc||'').split('/').pop(), w: el.videoWidth})")
        planes = {}
        for pl in ("axial", "coronal", "sagittal"):
            planes[pl] = fr.locator(f'.cell.ct[data-plane="{pl}"] img').evaluate(
                "el => el.naturalWidth")
        info = fr.locator("body").evaluate("()=>JSON.stringify(window.__ATW.info())")
        band = fr.locator("#vidBand").is_visible()
        print(f"\n=== {label} ===")
        print(f"  clip still mounted : {clip}")
        print(f"  CT planes (px w)   : {planes}")
        print(f"  3D                 : {info}")
        print(f"  window band shown  : {band}")
        print(f"  panel title        : {safe(fr.locator('#d3Title').inner_text())} / "
              f"{safe(fr.locator('#atmName').inner_text())}")
        if mode in ("lumen", "planning"):
            print(f"  CSA readout        : {safe(fr.locator('#tlVal').inner_text())}")
            print(f"  metrics            : "
                  f"{safe(fr.locator('#metrics').inner_text()).splitlines()[:2]}")
        pg.screenshot(path=f"{OUT}/tab_{mode}.png")

    print("\nconsole errors:", len(errs))
    for e in errs[:6]:
        print("   ", safe(e)[:200])
    b.close()
