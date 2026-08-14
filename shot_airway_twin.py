"""Drive the Airway Digital Twin module and capture each clinical stage.

The whole interface lives inside one component iframe, so every assertion has to
be made through `frame_locator` — a body-level text probe sees the Streamlit
shell, not the app, and would pass while the console is blank.
"""
import re
import os
from playwright.sync_api import sync_playwright

OUT = "analysis_out/airway_twin"
os.makedirs(OUT, exist_ok=True)


def safe(s):
    return str(s).encode("ascii", "replace").decode()


with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    pg = b.new_page(viewport={"width": 1760, "height": 1080})
    logs = []
    pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))

    pg.goto("http://localhost:8503", wait_until="domcontentloaded", timeout=90000)
    pg.wait_for_timeout(8000)
    pg.get_by_text(re.compile("Airway Digital Twin")).first.click()
    pg.wait_for_timeout(9000)

    # this Streamlit build titles the component iframe "st.iframe"; the module is
    # the only component on the page, so take the first iframe rather than a title
    fr = pg.frame_locator("iframe").first
    # panel headers and the brand are uppercased in CSS, and inner_text() returns
    # RENDERED text — probe case-insensitively or every styled label reads missing
    txt = safe(fr.locator("body").inner_text()).lower()
    print("=== shell ===")
    for probe in ["Airway Digital Twin", "3D & CT", "Reconstruction", "Planning",
                  "Patient / Study", "Clinical digital twin", "Research use only",
                  "Bronchoscopy", "Airway tree", "Axial", "Coronal", "Sagittal",
                  "reference CT"]:
        print(f"  {probe!r:34}: {safe(probe).lower() in txt}")

    n_cases = fr.locator(".case").count()
    print("  cases listed:", n_cases)
    print("  canvas present:", fr.locator("canvas").count())

    # === the clinical grid: clip + ATM tree on top, three CT planes below ===
    print("\n=== 3D & CT grid ===")
    v = fr.locator("#vid")
    vinfo = v.evaluate("""el => new Promise(res => {
        const done = () => res({src: (el.currentSrc||el.src||'').split('/').pop(),
                                w: el.videoWidth, h: el.videoHeight,
                                dur: Math.round(el.duration||0)});
        if (el.readyState >= 1) done(); else el.onloadedmetadata = done;
        setTimeout(() => res({src:(el.currentSrc||el.src||'').split('/').pop(),
                              w: el.videoWidth, h: el.videoHeight, dur: -1}), 8000);
    })""")
    print("  clip:", vinfo)
    print("  ATM label:", safe(fr.locator("#atmName").inner_text()))
    # a mesh that fetched fine can still draw nothing (bad index type), so check
    # that the canvas actually has non-background pixels rather than trusting the label
    ink = fr.locator("#gl").evaluate("""el => {
        const g = el.getContext('webgl2') || el.getContext('webgl');
        const w = el.width, h = el.height;
        const px = new Uint8Array(w * h * 4);
        g.readPixels(0, 0, w, h, g.RGBA, g.UNSIGNED_BYTE, px);
        let lit = 0;
        for (let i = 0; i < px.length; i += 4)
            if (px[i] > 60 || px[i+1] > 60 || px[i+2] > 60) lit++;
        return {w, h, litPct: +(100 * lit / (w * h)).toFixed(2)};
    }""")
    print("  ATM canvas lit pixels:", ink)
    for plane in ("axial", "coronal", "sagittal"):
        cell = fr.locator(f'.cell.ct[data-plane="{plane}"]')
        got = cell.locator("img").evaluate(
            "el => ({w: el.naturalWidth, h: el.naturalHeight, f: (el.src||'').split('/').pop()})")
        print(f"  {plane:9}: {got}  slider max={cell.locator('input').get_attribute('max')}")
    pg.screenshot(path=f"{OUT}/01_clinical_grid.png")

    # scrub a CT plane to prove the stack is really there
    ax = fr.locator('.cell.ct[data-plane="axial"] input')
    ax.evaluate("el => { el.value = Math.max(0, (+el.max) - 3); el.dispatchEvent(new Event('input')); }")
    pg.wait_for_timeout(1800)
    print("  after scrub, axial:", safe(
        fr.locator('.cell.ct[data-plane="axial"] .slicelbl').inner_text()))

    # stage 2 — the clip-derived reconstruction
    fr.locator('.modebar button[data-mode="recognition"]').click()
    pg.wait_for_timeout(3000)
    print("\n=== reconstruction pane ===")
    print("  profile svg:", fr.locator("#profile svg").count())
    print("  profile label:", safe(fr.locator("#tlVal").inner_text()))
    pg.screenshot(path=f"{OUT}/02_reconstruction.png")

    # stage 3 — planning, and drive the expansion slider
    fr.locator('.modebar button[data-mode="planning"]').click()
    pg.wait_for_timeout(2000)
    print("  planning block visible:", fr.locator("#planBlock").is_visible())
    slider = fr.locator("#expand")
    slider.evaluate("el => { el.value = 22; el.dispatchEvent(new Event('input')); }")
    pg.wait_for_timeout(2500)
    print("  expansion readout:", safe(fr.locator("#expandVal").inner_text()))
    print("  compare:", safe(fr.locator("#compare").inner_text()).replace("\n", " / "))
    pg.screenshot(path=f"{OUT}/03_planning.png")

    # a second case, to prove case switching rebuilds everything
    if n_cases > 1:
        fr.locator(".case").nth(5).click()          # 11-V2 — reconstruction failed
        pg.wait_for_timeout(2500)
        print("  after switch, status:", safe(fr.locator("#statusText").inner_text()))
        # a clip that never reconstructed must show the reason, not a plausible airway
        print("  no-geometry overlay shown:", fr.locator("#nogeo").is_visible())
        print("  profile suppressed:", fr.locator("#profile svg").count() == 0)
        print("  profile label:", safe(fr.locator("#tlVal").inner_text()))
        pg.screenshot(path=f"{OUT}/04_case_switch.png")

        fr.locator(".case").nth(0).click()          # back to 2-V2
        pg.wait_for_timeout(2200)
        print("  back on 2-V2, profile label:", safe(fr.locator("#tlVal").inner_text()))
        print("  profile redrawn:", fr.locator("#profile svg").count() == 1)

    # shortcuts overlay
    fr.locator("#helpBtn").click()
    pg.wait_for_timeout(1200)
    pg.screenshot(path=f"{OUT}/05_shortcuts.png")

    errs = [l for l in logs if l.startswith(("pageerror", "error"))]
    print("\nconsole errors:", len(errs))
    for l in errs[:8]:
        print("   ", safe(l)[:220])
    print("saved", OUT)
    b.close()
