"""
Capture screenshots of the PDAC MMKG Platform using headless Chrome.
Navigates to each tab/view and saves full-page screenshots for the PPT.
"""
import os, time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.action_chains import ActionChains

BASE = os.path.dirname(os.path.abspath(__file__))
SHOTS_DIR = os.path.join(BASE, "screenshots")
os.makedirs(SHOTS_DIR, exist_ok=True)

URL = "http://localhost:8503"


def setup_driver():
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument("--force-device-scale-factor=1")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    driver = webdriver.Chrome(options=opts)
    driver.set_page_load_timeout(60)
    return driver


def wait_load(driver, seconds=8):
    time.sleep(seconds)


def full_page_screenshot(driver, path, scroll_height=None):
    """Take a full-page screenshot by expanding the viewport."""
    if scroll_height:
        driver.set_window_size(1920, scroll_height)
        time.sleep(2)
    driver.save_screenshot(path)
    print(f"  Saved: {os.path.basename(path)}")
    # Reset
    if scroll_height:
        driver.set_window_size(1920, 1080)


def click_tab(driver, tab_text):
    """Click a Streamlit tab by its text."""
    try:
        tabs = driver.find_elements(By.CSS_SELECTOR, "button[data-baseweb='tab']")
        for tab in tabs:
            if tab_text.lower() in tab.text.lower():
                tab.click()
                time.sleep(3)
                return True
    except Exception as e:
        print(f"  Tab click failed: {e}")
    return False


def click_selectbox_option(driver, selectbox_index, option_text):
    """Click a streamlit selectbox and pick an option."""
    try:
        selects = driver.find_elements(By.CSS_SELECTOR, "div[data-baseweb='select']")
        if selectbox_index < len(selects):
            selects[selectbox_index].click()
            time.sleep(1)
            options = driver.find_elements(By.CSS_SELECTOR, "li[role='option']")
            for opt in options:
                if option_text.lower() in opt.text.lower():
                    opt.click()
                    time.sleep(4)
                    return True
    except Exception as e:
        print(f"  Selectbox click failed: {e}")
    return False


def main():
    print("Starting headless Chrome...")
    driver = setup_driver()

    try:
        # ── Load the app ──
        print("Loading app...")
        driver.get(URL)
        wait_load(driver, 12)

        # ── Screenshot 1: VKG tab (landing) ──
        print("\n1. VKG Landing (preview with CT thumbnails)")
        driver.save_screenshot(os.path.join(SHOTS_DIR, "01_vkg_landing.png"))
        print(f"  Saved: 01_vkg_landing.png")

        # ── Screenshot 2: Click TKG tab ──
        print("\n2. TKG tab")
        click_tab(driver, "TKG")
        wait_load(driver, 6)
        driver.save_screenshot(os.path.join(SHOTS_DIR, "02_tkg_overview.png"))

        # ── Screenshot 3: MMKG tab ──
        print("\n3. MMKG tab (default query)")
        click_tab(driver, "MMKG")
        wait_load(driver, 10)
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "03_mmkg_default.png"), scroll_height=2400)

        # ── Screenshot 4: MMKG Query - Liver Mets (Cohort ID 6) ──
        print("\n4. MMKG Query: Liver Mets (Cohort)")
        # The query selector is already on Cohort. Find the query dropdown and pick liver mets
        try:
            selects = driver.find_elements(By.CSS_SELECTOR, "div[data-baseweb='select']")
            # In MMKG: first select = Query Type, second = Select Query, third = Outcome
            if len(selects) >= 2:
                # Click query selector (2nd dropdown)
                selects[1].click()
                time.sleep(1)
                options = driver.find_elements(By.CSS_SELECTOR, "li[role='option']")
                for opt in options:
                    if "liver" in opt.text.lower() or "metastatic" in opt.text.lower():
                        opt.click()
                        break
                wait_load(driver, 8)
        except Exception as e:
            print(f"  Query select failed: {e}")
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "04_mmkg_liver_mets.png"), scroll_height=3500)

        # ── Screenshot 5: MMKG Query - I2C Vascular ──
        print("\n5. MMKG Query: I2C Vascular -> Resectability")
        try:
            selects = driver.find_elements(By.CSS_SELECTOR, "div[data-baseweb='select']")
            if selects:
                # Click Query Type (first dropdown) and select I2C
                selects[0].click()
                time.sleep(1)
                options = driver.find_elements(By.CSS_SELECTOR, "li[role='option']")
                for opt in options:
                    if "i2c" in opt.text.lower():
                        opt.click()
                        break
                wait_load(driver, 4)
                # Now pick vascular query
                selects = driver.find_elements(By.CSS_SELECTOR, "div[data-baseweb='select']")
                if len(selects) >= 2:
                    selects[1].click()
                    time.sleep(1)
                    options = driver.find_elements(By.CSS_SELECTOR, "li[role='option']")
                    for opt in options:
                        if "vascular" in opt.text.lower() and "resect" in opt.text.lower():
                            opt.click()
                            break
                    wait_load(driver, 8)
        except Exception as e:
            print(f"  I2C select failed: {e}")
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "05_mmkg_i2c_vascular.png"), scroll_height=3500)

        # ── Screenshot 6: MMKG Query - Cross Cancer ──
        print("\n6. MMKG Query: Cross-Cancer Metastasis")
        try:
            selects = driver.find_elements(By.CSS_SELECTOR, "div[data-baseweb='select']")
            if selects:
                selects[0].click()
                time.sleep(1)
                options = driver.find_elements(By.CSS_SELECTOR, "li[role='option']")
                for opt in options:
                    if "cross" in opt.text.lower():
                        opt.click()
                        break
                wait_load(driver, 4)
                selects = driver.find_elements(By.CSS_SELECTOR, "div[data-baseweb='select']")
                if len(selects) >= 2:
                    selects[1].click()
                    time.sleep(1)
                    options = driver.find_elements(By.CSS_SELECTOR, "li[role='option']")
                    for opt in options:
                        if "metastasis" in opt.text.lower() and "pattern" in opt.text.lower():
                            opt.click()
                            break
                    wait_load(driver, 8)
        except Exception as e:
            print(f"  Cross select failed: {e}")
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "06_mmkg_cross_cancer.png"), scroll_height=3500)

        # ── Screenshot 7: MMKG Tab 2 - Cohort Analytics ──
        print("\n7. MMKG Tab 2: Cohort Analytics")
        click_tab(driver, "Cohort Analytics")
        wait_load(driver, 6)
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "07_mmkg_cohort_analytics.png"), scroll_height=3000)

        # ── Screenshot 8: TKG Patient Explorer ──
        print("\n8. TKG Patient Explorer")
        click_tab(driver, "TKG")
        wait_load(driver, 5)
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "08_tkg_patient.png"), scroll_height=2000)

        # ── Screenshot 9: TKG Knowledge Graph ──
        print("\n9. TKG Knowledge Graph")
        click_tab(driver, "Knowledge Graph")
        wait_load(driver, 5)
        driver.save_screenshot(os.path.join(SHOTS_DIR, "09_tkg_kg.png"))

        # ── Screenshot 10: TKG Clinical Queries ──
        print("\n10. TKG Clinical Queries")
        click_tab(driver, "Clinical Queries")
        wait_load(driver, 5)
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "10_tkg_queries.png"), scroll_height=2000)

        # ── Screenshot 11: VKG with preview images ──
        print("\n11. VKG Landing with LiTs + FLARE23 previews")
        click_tab(driver, "VKG")
        wait_load(driver, 5)
        full_page_screenshot(driver, os.path.join(SHOTS_DIR, "11_vkg_previews.png"), scroll_height=1800)

        print("\n" + "=" * 60)
        print(f"All screenshots saved to: {SHOTS_DIR}")
        print(f"Files: {sorted(os.listdir(SHOTS_DIR))}")
        print("=" * 60)

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
