"""Capture screenshots for 5 specific MMKG queries + VKG + TKG views."""
import os, time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys

BASE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(BASE, "screenshots", "ppt4")
os.makedirs(SHOTS, exist_ok=True)
URL = "http://localhost:8503"


def driver():
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument("--force-device-scale-factor=1")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    d = webdriver.Chrome(options=opts)
    d.set_page_load_timeout(60)
    return d


def click_tab(d, text):
    try:
        tabs = d.find_elements(By.CSS_SELECTOR, "button[data-baseweb='tab']")
        for t in tabs:
            if text.lower() in t.text.lower():
                t.click()
                time.sleep(4)
                return True
    except:
        pass
    return False


def type_custom_query(d, query_text):
    """Type into the MMKG custom query text input."""
    try:
        inputs = d.find_elements(By.CSS_SELECTOR, "input[type='text']")
        for inp in inputs:
            placeholder = inp.get_attribute("placeholder") or ""
            if "clinical question" in placeholder.lower() or "custom" in placeholder.lower() or "query" in placeholder.lower():
                inp.clear()
                inp.send_keys(query_text)
                inp.send_keys(Keys.RETURN)
                time.sleep(8)
                return True
        # Fallback: try all text inputs
        for inp in inputs:
            aria = inp.get_attribute("aria-label") or ""
            if inp.is_displayed() and inp.is_enabled():
                inp.clear()
                inp.send_keys(query_text)
                inp.send_keys(Keys.RETURN)
                time.sleep(8)
                return True
    except Exception as e:
        print(f"  Query input failed: {e}")
    return False


def clear_query(d):
    try:
        inputs = d.find_elements(By.CSS_SELECTOR, "input[type='text']")
        for inp in inputs:
            if inp.is_displayed() and inp.is_enabled():
                inp.clear()
                inp.send_keys(Keys.RETURN)
                time.sleep(3)
    except:
        pass


def shot(d, name, h=None):
    if h:
        d.set_window_size(1920, h)
        time.sleep(2)
    d.save_screenshot(os.path.join(SHOTS, name))
    print(f"  Saved: {name}")
    if h:
        d.set_window_size(1920, 1080)


def main():
    print("Starting Chrome...")
    d = driver()

    try:
        d.get(URL)
        time.sleep(12)

        # ── VKG landing ──
        print("\n1. VKG Landing")
        shot(d, "vkg_landing.png", h=1600)

        # ── TKG ──
        print("\n2. TKG Patient Explorer")
        click_tab(d, "TKG")
        time.sleep(6)
        shot(d, "tkg_patient.png", h=1800)

        # ── TKG KG ──
        print("\n3. TKG Knowledge Graph")
        click_tab(d, "Knowledge Graph")
        time.sleep(5)
        shot(d, "tkg_kg.png")

        # ── MMKG tab ──
        print("\n4. MMKG Overview")
        click_tab(d, "MMKG")
        time.sleep(10)
        shot(d, "mmkg_overview.png", h=2800)

        # ── 5 custom queries ──
        queries = [
            ("q1_whipple", "Whipple surgery lymph node recurrence"),
            ("q2_locally_adv", "locally advanced portal vein invasion unresectable"),
            ("q3_borderline", "borderline resectable SMA surgical decision"),
            ("q4_liver_met", "liver metastasis FOLFIRINOX chemotherapy"),
            ("q5_aggressive", "multi-vessel vascular encasement aggressive celiac"),
        ]

        for qname, qtext in queries:
            print(f"\n  Query: {qname} -> '{qtext}'")
            # Reload MMKG tab fresh
            click_tab(d, "MMKG")
            time.sleep(5)
            type_custom_query(d, qtext)
            time.sleep(5)
            shot(d, f"{qname}_full.png", h=4000)
            # Top area (query bar + first result)
            shot(d, f"{qname}_top.png", h=1200)

        # ── MMKG Tab 2 ──
        print("\n5. MMKG Cohort Analytics")
        clear_query(d)
        time.sleep(3)
        click_tab(d, "Cohort Analytics")
        time.sleep(6)
        shot(d, "mmkg_cohort.png", h=3000)

        print(f"\nAll screenshots in: {SHOTS}")
        print(f"Files: {sorted(os.listdir(SHOTS))}")

    finally:
        d.quit()


if __name__ == "__main__":
    main()
