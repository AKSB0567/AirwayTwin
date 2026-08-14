"""Decisive diagnostic: did the mod_endo block execute at all, or just render hidden?"""
from playwright.sync_api import sync_playwright

def safe(s): return str(s).encode("ascii", "replace").decode()

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    pg = b.new_page(viewport={"width": 1500, "height": 1250})
    pg.goto("http://localhost:8503", wait_until="domcontentloaded", timeout=60000)
    pg.wait_for_selector('button[role="tab"]', timeout=120000)
    pg.wait_for_timeout(3000)

    # 1) enumerate all tab buttons
    tabs = pg.locator('button[role="tab"]')
    n = tabs.count()
    print(f"=== {n} tab buttons ===")
    endo_idx = None
    for i in range(n):
        t = safe(tabs.nth(i).inner_text())
        if "Endoscopy" in t: endo_idx = i
        print(f"  [{i}] {t!r}")

    # 2) click the endoscopy tab, report its aria-selected + aria-controls
    tabs.nth(endo_idx).click()
    pg.wait_for_timeout(3000)
    sel = tabs.nth(endo_idx).get_attribute("aria-selected")
    ctrl = tabs.nth(endo_idx).get_attribute("aria-controls")
    print(f"=== endoscopy tab idx={endo_idx} aria-selected={sel} aria-controls={ctrl} ===")

    # 3) is that panel hidden? what is its textContent length?
    info = pg.evaluate("""(pid) => {
        const el = document.getElementById(pid);
        if (!el) return {found:false};
        return {found:true, hidden: el.hasAttribute('hidden'),
                display: getComputedStyle(el).display,
                textLen: el.textContent.length,
                textHead: el.textContent.slice(0,180)};
    }""", ctrl)
    print("panel:", {k: (safe(v) if isinstance(v,str) else v) for k,v in info.items()})

    # 4) does the WHOLE dom (incl hidden) contain our block's text?
    for probe in ["faithful reconstruction from calibrated video", "Scope calibration",
                  "dense multi-view", "16-V1", "Cache missing"]:
        present = pg.evaluate("(s)=>document.body.textContent.includes(s)", probe)
        print(f"  textContent (incl hidden) has {probe!r:48}: {present}")

    # 5) any exception anywhere?
    exc = pg.locator('[data-testid="stException"]').all_inner_texts()
    print("exceptions:", len(exc), safe(exc[0][:400]) if exc else "")
    b.close()
