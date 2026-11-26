"""Regression tests for the multiscale_fusion segmentation profile and morphology flags."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.pipeline_service import PipelineConfig, analyze_image_array
from src.segmentation import SEGMENTATION_PROFILES, segment_multiscale_fusion


def _concrete_bg(h: int = 320, w: int = 320, base: int = 165, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 6, size=(h, w)).astype(np.float32)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_multiscale_fusion_registered_and_default_unchanged():
    assert "multiscale_fusion" in SEGMENTATION_PROFILES
    cfg = PipelineConfig()
    assert cfg.segmentation_profile == "baseline"


def test_thin_synthetic_crack_preserved():
    img = _concrete_bg(320, 320, base=175)
    cv2.line(img, (40, 160), (280, 160), (45, 45, 45), thickness=2)

    res = analyze_image_array(img, PipelineConfig(segmentation_profile="multiscale_fusion"))
    assert res["summary"]["crack_pixels"] > 150
    assert res["summary"]["component_count"] >= 1
    assert res["summary"]["total_length_px"] >= 140.0


def test_wide_crack_varying_widths():
    img = _concrete_bg(360, 360, base=175)
    # Tapered crack: narrow on left, wide on right
    for x in range(40, 320):
        half_w = 1 if x < 130 else (4 if x < 220 else 9)
        cv2.line(img, (x, 180 - half_w), (x, 180 + half_w), (30, 30, 30), thickness=1)

    res = analyze_image_array(img, PipelineConfig(segmentation_profile="multiscale_fusion"))
    assert res["summary"]["crack_pixels"] > 1200
    assert res["summary"]["max_width_px"] >= 10.0


def test_curved_and_branching_cracks():
    img = _concrete_bg(360, 360, base=170)
    pts = np.array([[40, 60], [110, 120], [180, 180], [250, 260], [310, 310]], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=False, color=(35, 35, 35), thickness=5)
    cv2.line(img, (180, 180), (290, 90), (35, 35, 35), thickness=4)

    res = analyze_image_array(img, PipelineConfig(segmentation_profile="multiscale_fusion"))
    assert res["summary"]["crack_pixels"] > 1000
    assert res["summary"]["total_length_px"] >= 280.0


def test_parallel_cracks_do_not_merge():
    img = _concrete_bg(320, 320, base=175)
    # Two parallel cracks separated by 24 px
    cv2.line(img, (40, 120), (280, 120), (30, 30, 30), thickness=4)
    cv2.line(img, (40, 144), (280, 144), (30, 30, 30), thickness=4)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fused, _, _, _ = segment_multiscale_fusion(gray)
    num_labels, _ = cv2.connectedComponents(fused, connectivity=8)
    assert num_labels - 1 == 2


def test_rough_surface_without_cracks_low_false_positives():
    rng = np.random.default_rng(7)
    # Rough concrete-like texture without structural cracks
    base = rng.normal(145, 16, size=(320, 320)).astype(np.float32)
    base = cv2.GaussianBlur(base, (3, 3), 0)
    img = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    res = analyze_image_array(img, PipelineConfig(segmentation_profile="multiscale_fusion"))
    assert res["summary"]["crack_coverage_percent"] < 2.0


def test_uneven_illumination_and_soft_shadow():
    h, w = 320, 320
    x_grad = np.linspace(110, 210, w, dtype=np.float32)[None, :]
    bg = np.repeat(x_grad, h, axis=0)
    # Add a soft shadow band that should not trigger false crack detection
    y_idx, x_idx = np.ogrid[:h, :w]
    shadow = 25.0 * np.exp(-((x_idx - 160) ** 2) / (2.0 * 45.0 ** 2))
    bg = np.clip(bg - shadow, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    # Actual crack across the uneven lighting
    cv2.line(img, (40, 160), (280, 160), (25, 25, 25), thickness=4)

    res = analyze_image_array(img, PipelineConfig(segmentation_profile="multiscale_fusion"))
    assert res["summary"]["crack_pixels"] > 400
    assert res["summary"]["crack_coverage_percent"] < 8.0


def test_compact_cavity_and_ambiguous_regions_flagged_not_discarded():
    img = _concrete_bg(320, 320, base=180)
    # Compact dark cavity (circle radius 18 -> diameter 36 px)
    cv2.circle(img, (100, 160), 18, (25, 25, 25), -1)
    # Elongated linear crack
    cv2.line(img, (180, 60), (270, 260), (30, 30, 30), thickness=3)

    res = analyze_image_array(img, PipelineConfig(segmentation_profile="multiscale_fusion"))
    flags = {c["morphology_flag"] for c in res["components"]}
    assert "possible_cavity_or_spalling" in flags
    assert any(c["is_trusted_crack"] for c in res["components"])
    assert res["summary"]["morphology_breakdown"]["ambiguous_or_cavity_component_count"] >= 1


def test_blank_images_return_zero_detections():
    for val in (0, 128, 255):
        blank = np.full((256, 256, 3), val, dtype=np.uint8)
        res = analyze_image_array(blank, PipelineConfig(segmentation_profile="multiscale_fusion"))
        assert res["summary"]["crack_pixels"] == 0
        assert res["summary"]["component_count"] == 0


def test_high_resolution_bounded_processing():
    img = _concrete_bg(1600, 2400, base=175)
    cv2.line(img, (200, 800), (2200, 800), (25, 25, 25), thickness=10)

    res = analyze_image_array(
        img,
        PipelineConfig(segmentation_profile="multiscale_fusion", max_processing_edge=1280),
    )
    proc = res["summary"]["processing_resolution"]
    assert proc["was_resized"] is True
    assert max(proc["processing_width"], proc["processing_height"]) == 1280
    assert res["summary"]["crack_pixels"] > 0


def test_api_and_calibration_with_multiscale_fusion():
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert "multiscale_fusion" in health.json()["supported_segmentation_profiles"]

    img = _concrete_bg(256, 256, base=175)
    cv2.line(img, (30, 128), (226, 128), (25, 25, 25), thickness=4)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    resp = client.post(
        "/api/analyze",
        files={"file": ("test.png", buf.tobytes(), "image/png")},
        data={"segmentation_profile": "multiscale_fusion", "mm_per_pixel": "0.1"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["segmentation_profile"] == "multiscale_fusion"
    assert payload["summary"]["calibration"]["is_calibrated"] is True
    assert payload["summary"]["max_width_mm"] > 0
