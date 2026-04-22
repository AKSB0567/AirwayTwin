"""Fast screenshot capture - take MMKG default view at multiple scroll positions."""
import os, time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

BASE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(BASE, "screenshots", "ppt4")
os.makedirs(SHOTS, exist_ok=True)
URL = "http://localhost:8503"

opts = Options()
opts.add_argument("--headless=new")
opts.add_argument("--window-size=1920,1080")
opts.add_argument("--disable-gpu")
opts.add_argument("--no-sandbox")
d = webdriver.Chrome(options=opts)
d.set_page_load_timeout(60)

def shot(name, h=1080):
    d.set_window_size(1920, h)
    time.sleep(1)
    d.save_screenshot(os.path.join(SHOTS, name))
    print(f"Saved: {name}")

def click_tab(text):
    tabs = d.find_elements("css selector", "button[data-baseweb='tab']")
    for t in tabs:
        if text.lower() in t.text.lower():
            t.click()
            time.sleep(5)
            return

try:
    print("Loading app...")
    d.get(URL)
    time.sleep(15)

    # VKG
    shot("vkg_full.png", 1600)

    # TKG
    click_tab("TKG")
    shot("tkg_full.png", 1800)
    click_tab("Knowledge Graph")
    time.sleep(3)
    shot("tkg_kg.png", 1080)
    click_tab("Cohort Analytics")
    time.sleep(3)
    shot("tkg_analytics.png", 1800)

    # MMKG - default query (Cohort: borderline resectable)
    click_tab("MMKG")
    time.sleep(12)
    shot("mmkg_q_default.png", 4500)
    shot("mmkg_q_top.png", 1080)

    # Scroll down to see more content
    d.execute_script("window.scrollTo(0, 800)")
    time.sleep(2)
    shot("mmkg_q_mid.png", 1080)

    d.execute_script("window.scrollTo(0, 1600)")
    time.sleep(2)
    shot("mmkg_q_lits.png", 1080)

    d.execute_script("window.scrollTo(0, 2400)")
    time.sleep(2)
    shot("mmkg_q_flare.png", 1080)

    d.execute_script("window.scrollTo(0, 3200)")
    time.sleep(2)
    shot("mmkg_q_coral.png", 1080)

    # MMKG Tab 2
    d.execute_script("window.scrollTo(0, 0)")
    time.sleep(1)
    click_tab("Cohort Analytics")
    time.sleep(6)
    shot("mmkg_cohort.png", 3000)

    print(f"\nAll done: {sorted(os.listdir(SHOTS))}")
finally:
    d.quit()
