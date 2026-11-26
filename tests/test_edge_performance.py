"""Regression tests for edge performance optimization, bounded resizing, and calibration scaling."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.api import app
from src.measurement import create_length_visualization_image, measure_crack_lengths
from src.pipeline_service import PipelineConfig, analyze_image_array
from src.segmentation import filter_crack_components


def _make_textured_crack_bgr(width: int, height: int, crack_width: int = 12) -> np.ndarray:
    """Create a deterministic concrete-like image with a diagonal crack."""
    rng = np.random.default_rng(123)
    base = np.full((height, width, 3), 185, dtype=np.uint8)
    noise = rng.normal(0, 6, size=(height, width, 1)).astype(np.int16)
    img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.line(
        img,
        (int(width * 0.15), int(height * 0.2)),
        (int(width * 0.85), int(height * 0.8)),
        (25, 25, 25),
        thickness=crack_width,
        lineType=cv2.LINE_AA,
    )
    return img


def test_bounded_resizing_preserves_aspect_ratio_and_metadata():
    """Large images are bounded to max_processing_edge while preserving original dimensions."""
    img = _make_textured_crack_bgr(2400, 1600, crack_width=10)
    cfg = PipelineConfig(max_processing_edge=1280)
    res = analyze_image_array(img, cfg, image_name="aspect_test")

    assert res["dimensions"] == {"width": 2400, "height": 1600}
    proc = res["processing_dimensions"]
    assert proc["width"] == 1280
    assert proc["height"] == 853
    assert proc["was_resized"] is True
    assert proc["max_processing_edge"] == 1280
    assert abs(proc["resize_scale"] - (1280.0 / 2400.0)) < 1e-3

    sum_proc = res["summary"]["processing_resolution"]
    assert sum_proc["original_width"] == 2400
    assert sum_proc["original_height"] == 1600
    assert sum_proc["coordinate_space"] == "processing_image"

    timings = res["summary"]["timings_ms"]
    for key in (
        "resize_ms",
        "aruco_calibration_ms",
        "preprocessing_ms",
        "segmentation_ms",
        "measurement_ms",
        "visual_encoding_ms",
        "consequences_ms",
        "total_ms",
    ):
        assert key in timings
        assert timings[key] >= 0.0


def test_manual_calibration_remains_physically_consistent_across_resolutions():
    """Physical mm measurements stay consistent when bounded resizing is active."""
    img = _make_textured_crack_bgr(2000, 2000, crack_width=10)
    orig_mm_per_px = 0.1  # 10 px crack -> 1.0 mm

    full_res = analyze_image_array(
        img,
        PipelineConfig(mm_per_pixel=orig_mm_per_px, max_processing_edge=None),
        image_name="full",
    )
    bounded_res = analyze_image_array(
        img,
        PipelineConfig(mm_per_pixel=orig_mm_per_px, max_processing_edge=1024),
        image_name="bounded",
    )

    assert bounded_res["summary"]["calibration"]["mm_per_pixel_original"] == pytest.approx(orig_mm_per_px)
    assert bounded_res["summary"]["calibration"]["mm_per_pixel"] == pytest.approx(
        orig_mm_per_px / (1024.0 / 2000.0), rel=1e-3
    )

    full_len_mm = full_res["summary"]["total_length_mm"]
    bounded_len_mm = bounded_res["summary"]["total_length_mm"]
    assert full_len_mm > 0 and bounded_len_mm > 0
    assert abs(full_len_mm - bounded_len_mm) / full_len_mm < 0.15


def test_reference_length_calibration_scales_with_bounded_resize():
    """Reference length in original pixels converts accurately after bounded resizing."""
    img = _make_textured_crack_bgr(2048, 2048, crack_width=8)
    res = analyze_image_array(
        img,
        PipelineConfig(
            reference_length_mm=100.0,
            reference_length_px=400.0,  # 0.25 mm/orig_px
            max_processing_edge=1024,   # scale = 0.5 -> 0.50 mm/proc_px
        ),
        image_name="ref_scaled",
    )
    cal = res["summary"]["calibration"]
    assert cal["is_calibrated"] is True
    assert cal["mm_per_pixel_original"] == pytest.approx(0.25)
    assert cal["mm_per_pixel"] == pytest.approx(0.50)


def test_aruco_calibration_on_high_res_bounded_image():
    """ArUco marker calibration succeeds and scales accurately on a 2400x2400 image."""
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco not available")

    img = _make_textured_crack_bgr(2400, 2400, crack_width=12)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 240)
    cv2.rectangle(img, (120, 120), (440, 440), (245, 245, 245), -1)
    img[160:400, 160:400] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    res = analyze_image_array(
        img,
        PipelineConfig(marker_size_mm=50.0, max_processing_edge=1280),
        image_name="aruco_2400",
    )
    cal = res["summary"]["calibration"]
    assert cal["is_calibrated"] is True
    assert cal["marker_id"] == 0
    # True original scale = 50 / 240 = 0.20833 mm/orig_px
    assert cal["mm_per_pixel_original"] == pytest.approx(50.0 / 240.0, rel=0.05)


def test_oversized_image_rejected_with_clear_error():
    """Images exceeding safe pixel/dimension limits fail fast with ValueError."""
    # 12500 x 100 -> exceeds _MAX_INPUT_DIMENSION (12000) without allocating huge RAM
    wide_img = np.zeros((100, 12500, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="exceeds the safe processing limit"):
        analyze_image_array(wide_img)


def test_api_rejects_oversized_dimension_with_422():
    """POST /api/analyze returns HTTP 422 for oversized image dimensions."""
    wide_img = np.zeros((32, 12500, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", wide_img)
    assert ok
    client = TestClient(app)
    resp = client.post(
        "/api/analyze",
        files={"file": ("wide.png", buf.tobytes(), "image/png")},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["error"] == "image_too_large"


def test_vectorized_component_filtering_and_many_component_visualization():
    """Vectorized filtering and >25 component length visualization execute cleanly."""
    mask = np.zeros((400, 400), dtype=np.uint8)
    # Draw 35 separate small crack segments (>= 80 px each)
    for idx in range(35):
        y = 10 + (idx % 12) * 30
        x = 10 + (idx // 12) * 120
        cv2.line(mask, (x, y), (x + 90, y), 255, thickness=2)

    cleaned, kept = filter_crack_components(mask, min_area=80)
    assert kept == 35

    len_res = measure_crack_lengths(cleaned, gap_closing_ksize=0, enable_gap_closing=False)
    assert len_res["component_count"] == 35

    bgr = np.full((400, 400, 3), 200, dtype=np.uint8)
    vis = create_length_visualization_image(
        bgr,
        len_res["closed_mask"],
        len_res["length_skeleton"],
        len_res["components"],
        len_res["total_length_px"],
    )
    assert vis.shape == bgr.shape


def test_processing_resolution_preserved_in_history_pdf_and_csv(tmp_path):
    """History DB, PDF reports, and CSV exports preserve processing_resolution metadata."""
    from src.db import get_analysis, save_analysis
    from src.report import generate_analysis_csv, generate_pdf_report

    img = _make_textured_crack_bgr(2000, 1500, crack_width=10)
    res = analyze_image_array(
        img,
        PipelineConfig(mm_per_pixel=0.1, max_processing_edge=1280),
        image_name="wall_photo",
    )
    db_file = str(tmp_path / "test_edge.db")
    aid = save_analysis(res, client_id="edge_tester", db_path=db_file)
    loaded = get_analysis(aid, client_id="edge_tester", db_path=db_file)
    assert loaded is not None
    assert loaded["processing_dimensions"]["width"] == 1280
    assert loaded["processing_dimensions"]["was_resized"] is True
    assert loaded["summary"]["processing_resolution"]["original_width"] == 2000

    csv_text = generate_analysis_csv(loaded)
    assert "processing_width" in csv_text
    assert "measurement_coordinate_space" in csv_text
    assert "processing_image" in csv_text
    assert ",1280,960," in csv_text

    eng_pdf = generate_pdf_report(loaded, report_mode="engineer")
    simple_pdf = generate_pdf_report(loaded, report_mode="simple")
    assert eng_pdf.startswith(b"%PDF")
    assert simple_pdf.startswith(b"%PDF")
