"""
Playwright script to capture report screenshots of CrackGauge web application.
"""

import os
import sys
import time
from playwright.sync_api import sync_playwright

import pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).parent.parent
SAMPLE_IMAGE = str(_REPO_ROOT / "data" / "sample_images" / "crack_synthetic_01.jpg")
OUTPUT_DIR = str(_REPO_ROOT / "report_screenshots")

if not os.path.exists(SAMPLE_IMAGE):
    print(f"ERROR: Sample image not found at {SAMPLE_IMAGE}")
    sys.exit(1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(
        viewport={"width": 1440, "height": 900},
        device_scale_factor=2,
        color_scheme="light"
    )
    page = context.new_page()

    print("[1] Navigating to http://localhost:5173...")
    page.goto("http://localhost:5173", wait_until="networkidle")
    page.wait_for_selector(".app-header")
    
    # Wait for API status online
    page.wait_for_selector(".status-dot.online", timeout=10000)
    print("Backend is ONLINE in UI")

    # Expand calibration drawer
    calib_header = page.locator(".calibration-header")
    calib_header.click()
    page.wait_for_selector(".calibration-body", state="visible")
    print("Opened calibration drawer")

    # Select Direct Scale (mm/pixel)
    calib_select = page.locator(".calibration-body select").first
    calib_select.select_option("scale")
    page.wait_for_selector("input[value='0.15']", state="visible")
    print("Selected Direct Scale (0.15 mm/px)")

    # 1. Capture fig4_6_dashboard_home.png
    home_path = os.path.join(OUTPUT_DIR, "fig4_6_dashboard_home.png")
    page.screenshot(path=home_path)
    print(f"Saved: {home_path}")

    # Upload sample image
    print(f"[2] Uploading sample image: {SAMPLE_IMAGE}")
    file_input = page.locator('input[type="file"]:not([capture])')
    file_input.set_input_files(SAMPLE_IMAGE)

    # Wait for preview stage
    page.wait_for_selector(".preview-card", state="visible")
    print("Preview screen loaded")

    # Click "Analyze Crack Now"
    analyze_btn = page.locator("button.btn-primary:has-text('Analyze Crack Now')")
    analyze_btn.click()
    print("Clicked Analyze Crack Now; waiting for results...")

    # Wait for results stage
    page.wait_for_selector(".results-wrapper", state="visible", timeout=60000)
    page.wait_for_selector(".viewer-canvas img", state="visible", timeout=30000)
    # Ensure network is idle and images rendered
    page.wait_for_load_state("networkidle")
    time.sleep(1)
    print("Analysis finished and results dashboard rendered!")

    # 2. Capture fig4_7_results_dashboard.png
    # Scroll so the calibration badge and all metric cards (width, length, mean, surface, branches) are in full view
    page.evaluate("window.scrollTo(0, 260)")
    time.sleep(0.5)
    results_path = os.path.join(OUTPUT_DIR, "fig4_7_results_dashboard.png")
    page.screenshot(path=results_path)
    print(f"Saved: {results_path}")
    page.evaluate("window.scrollTo(0, 0)")
    time.sleep(0.5)

    # 3. Capture fig4_2_segmentation.png (Crack Overlay tab)
    overlay_btn = page.locator("button.tab-btn:has-text('Crack Overlay')")
    overlay_btn.click()
    time.sleep(0.5)
    # Target the visual viewer card specifically for clear figure presentation
    viewer_card = page.locator(".visual-viewer-card")
    viewer_card.wait_for(state="visible")
    seg_path = os.path.join(OUTPUT_DIR, "fig4_2_segmentation.png")
    viewer_card.screenshot(path=seg_path)
    print(f"Saved: {seg_path}")

    # 4. Capture fig4_3_width_heatmap.png (Width Heatmap tab)
    width_btn = page.locator("button.tab-btn:has-text('Width Heatmap')")
    width_btn.click()
    time.sleep(0.5)
    width_path = os.path.join(OUTPUT_DIR, "fig4_3_width_heatmap.png")
    viewer_card.screenshot(path=width_path)
    print(f"Saved: {width_path}")

    # 5. Capture fig4_4_length_skeleton.png (Length Skeleton tab)
    len_btn = page.locator("button.tab-btn:has-text('Length Skeleton')")
    len_btn.click()
    time.sleep(0.5)
    len_path = os.path.join(OUTPUT_DIR, "fig4_4_length_skeleton.png")
    viewer_card.screenshot(path=len_path)
    print(f"Saved: {len_path}")

    # 6. Capture fig4_5_orientation.png (PCA Orientation tab)
    orient_btn = page.locator("button.tab-btn:has-text('PCA Orientation')")
    orient_btn.click()
    time.sleep(0.5)
    orient_path = os.path.join(OUTPUT_DIR, "fig4_5_orientation.png")
    viewer_card.screenshot(path=orient_path)
    print(f"Saved: {orient_path}")

    # 7. Capture fig4_8_api_docs.png (FastAPI Interactive Docs)
    print("[3] Navigating to FastAPI docs: http://127.0.0.1:8000/api/docs...")
    page.goto("http://127.0.0.1:8000/api/docs", wait_until="networkidle")
    page.wait_for_selector(".swagger-ui", state="visible")
    # Wait for endpoint blocks to expand or be visible
    page.wait_for_selector(".opblock", state="visible")
    time.sleep(1)
    docs_path = os.path.join(OUTPUT_DIR, "fig4_8_api_docs.png")
    page.screenshot(path=docs_path)
    print(f"Saved: {docs_path}")

    browser.close()
    print("All captures completed successfully!")
