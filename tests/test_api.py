"""Integration tests for CrackGauge FastAPI endpoints (src/api.py).

Verifies:
- GET /api/health returns 200 and capability info.
- POST /api/analyze processes valid images and returns 200 with JSON result.
- POST /api/analyze validates image formats, sizes, and configuration errors (415, 422).
- POST /api/analyze handles calibration parameters.
"""

from __future__ import annotations

import io
import os
import sys
import unittest

import cv2
import numpy as np

# Ensure project root is on sys.path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from fastapi.testclient import TestClient
from src.api import _get_cors_origins, app


def _create_synthetic_image_bytes(h: int = 128, w: int = 128, ext: str = ".png") -> bytes:
    """Create encoded bytes of a synthetic image with a horizontal crack."""
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    mid = h // 2
    img[mid - 2 : mid + 2, 10 : w - 10] = (30, 30, 30)
    success, buf = cv2.imencode(ext, img)
    assert success, "Failed to encode synthetic test image"
    return buf.tobytes()


class TestHealthEndpoint(unittest.TestCase):
    """Tests for GET /api/health."""

    def setUp(self):
        self.client = TestClient(app)

    def test_health_returns_200_and_expected_fields(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")
        self.assertIn("version", data)
        self.assertIn("supported_segmentation_profiles", data)
        self.assertIn("supported_bin_methods", data)
        self.assertIn("supported_aruco_dictionaries", data)
        self.assertIn("supported_exposure_conditions", data)
        self.assertIn("aruco_available", data)
        self.assertIn("platform", data)
        self.assertIn("architecture", data)
        self.assertIn("python_version", data)
        self.assertIn("opencv_version", data)
        self.assertIn("hostname", data)
        self.assertIn("hybrid_recovery", data["supported_segmentation_profiles"])


class TestAnalyzeEndpoint(unittest.TestCase):
    """Tests for POST /api/analyze."""

    def setUp(self):
        self.client = TestClient(app)

    def test_analyze_valid_png_baseline(self):
        img_bytes = _create_synthetic_image_bytes(128, 128, ".png")
        response = self.client.post(
            "/api/analyze",
            files={"file": ("test_crack.png", io.BytesIO(img_bytes), "image/png")},
            data={"segmentation_profile": "baseline"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()

        # Check top-level structure
        self.assertEqual(data["image_name"], "test_crack")
        self.assertIn("dimensions", data)
        self.assertEqual(data["dimensions"]["width"], 128)
        self.assertEqual(data["dimensions"]["height"], 128)
        self.assertIn("summary", data)
        self.assertIn("components", data)
        self.assertIn("visuals", data)
        self.assertIn("consequences", data)

        # Check consequences section in uncalibrated baseline
        consequences = data["consequences"]
        self.assertEqual(consequences["evaluation_version"], "1.0")
        self.assertEqual(consequences["calibration_status"], "uncalibrated")
        self.assertEqual(consequences["exposure_condition"], "humid_outdoor")
        self.assertIn("tolerable_width_assessment", consequences)
        self.assertIn("water_ingress", consequences)
        self.assertIn("reinforcement_corrosion", consequences)
        self.assertIn("progressive_deterioration", consequences)
        self.assertIn("structural_mechanisms", consequences)
        self.assertIn("recommendations", consequences)
        self.assertIn("uncertainty_and_limitations", consequences)
        self.assertIn("engineering_references", consequences)

        # Check visuals are base64 data URLs
        visuals = data["visuals"]
        for key in ("overlay", "width_heatmap", "length_map", "orientation_map"):
            self.assertIn(key, visuals)
            self.assertTrue(visuals[key].startswith("data:image/png;base64,"))

        # Check summary measurements
        summary = data["summary"]
        self.assertGreater(summary["total_length_px"], 0.0)
        self.assertGreater(summary["max_width_px"], 0.0)
        self.assertFalse(summary["calibration"]["is_calibrated"])

    def test_analyze_with_direct_mm_per_pixel(self):
        img_bytes = _create_synthetic_image_bytes(128, 128, ".png")
        response = self.client.post(
            "/api/analyze",
            files={"file": ("test_crack.png", io.BytesIO(img_bytes), "image/png")},
            data={
                "segmentation_profile": "baseline",
                "mm_per_pixel": "0.15",
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        summary = data["summary"]
        self.assertTrue(summary["calibration"]["is_calibrated"])
        self.assertAlmostEqual(summary["calibration"]["mm_per_pixel"], 0.15, places=3)
        self.assertIn("max_width_mm", summary)
        self.assertIn("total_length_mm", summary)

        # Consequence engine should evaluate calibrated measurements
        consequences = data["consequences"]
        self.assertEqual(consequences["calibration_status"], "calibrated")
        self.assertIsNotNone(consequences["observed_facts"]["max_width_mm"])
        self.assertIsNotNone(consequences["tolerable_width_assessment"]["measured_max_width_mm"])

    def test_analyze_with_aruco_calibration_bgr(self):
        # Generate a BGR image containing an ArUco marker
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        raw_marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 200)
        bordered = cv2.copyMakeBorder(raw_marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
        marker_bgr = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)
        canvas = np.full((360, 360, 3), 200, dtype=np.uint8)
        canvas[40:320, 40:320] = marker_bgr
        success, buf = cv2.imencode(".png", canvas)
        self.assertTrue(success)

        response = self.client.post(
            "/api/analyze",
            files={"file": ("aruco_crack.png", io.BytesIO(buf.tobytes()), "image/png")},
            data={
                "segmentation_profile": "baseline",
                "marker_size_mm": "50.0",
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        summary = data["summary"]
        self.assertTrue(summary["calibration"]["is_calibrated"])
        self.assertEqual(summary["calibration"]["status"], "calibrated")
        self.assertEqual(summary["calibration"]["marker_id"], 0)
        self.assertAlmostEqual(summary["calibration"]["marker_size_mm"], 50.0)
        self.assertIsNotNone(summary["calibration"]["mm_per_pixel"])

        # Check visual rectified marker
        rectified_url = data["visuals"].get("rectified_marker")
        self.assertIsNotNone(rectified_url)
        self.assertTrue(rectified_url.startswith("data:image/png;base64,"))

    def test_analyze_with_custom_exposure_condition(self):
        img_bytes = _create_synthetic_image_bytes(128, 128, ".png")
        response = self.client.post(
            "/api/analyze",
            files={"file": ("marine_crack.png", io.BytesIO(img_bytes), "image/png")},
            data={
                "segmentation_profile": "baseline",
                "exposure_condition": "marine_chemical",
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        consequences = data["consequences"]
        self.assertEqual(consequences["exposure_condition"], "marine_chemical")
        self.assertEqual(consequences["tolerable_width_assessment"]["tolerable_limit_mm"], 0.15)

    def test_analyze_rejects_invalid_exposure_condition(self):
        img_bytes = _create_synthetic_image_bytes(64, 64, ".png")
        response = self.client.post(
            "/api/analyze",
            files={"file": ("crack.png", io.BytesIO(img_bytes), "image/png")},
            data={"exposure_condition": "invalid_exposure_env"},
        )
        self.assertEqual(response.status_code, 422)

    def test_analyze_rejects_unsupported_extension(self):
        response = self.client.post(
            "/api/analyze",
            files={"file": ("document.txt", io.BytesIO(b"dummy text"), "text/plain")},
        )
        self.assertEqual(response.status_code, 415)

    def test_analyze_rejects_empty_file(self):
        response = self.client.post(
            "/api/analyze",
            files={"file": ("empty.png", io.BytesIO(b""), "image/png")},
        )
        self.assertEqual(response.status_code, 422)

    def test_analyze_rejects_corrupted_image(self):
        response = self.client.post(
            "/api/analyze",
            files={"file": ("corrupt.png", io.BytesIO(b"not a valid png stream"), "image/png")},
        )
        self.assertEqual(response.status_code, 422)

    def test_analyze_rejects_invalid_profile(self):
        img_bytes = _create_synthetic_image_bytes(64, 64, ".png")
        response = self.client.post(
            "/api/analyze",
            files={"file": ("crack.png", io.BytesIO(img_bytes), "image/png")},
            data={"segmentation_profile": "non_existent_profile"},
        )
        self.assertEqual(response.status_code, 422)

    def test_analyze_rejects_contradictory_calibration(self):
        img_bytes = _create_synthetic_image_bytes(64, 64, ".png")
        response = self.client.post(
            "/api/analyze",
            files={"file": ("crack.png", io.BytesIO(img_bytes), "image/png")},
            data={
                "mm_per_pixel": "0.1",
                "marker_size_mm": "50.0",
            },
        )
        self.assertEqual(response.status_code, 422)

    def test_rejects_oversized_and_malformed_client_id(self):
        oversized_id = "c" * 65
        img_bytes = _create_synthetic_image_bytes(64, 64, ".png")

        res_analyze = self.client.post(
            "/api/analyze",
            files={"file": ("crack.png", io.BytesIO(img_bytes), "image/png")},
            headers={"X-Client-Id": oversized_id},
        )
        self.assertEqual(res_analyze.status_code, 400)

        reg = self.client.post(
            "/api/auth/register",
            json={"username": f"api_val_{os.getpid()}", "password": "StrongPassword123!"},
        )
        if reg.status_code == 409:
            self.client.post(
                "/api/auth/login",
                json={"username": f"api_val_{os.getpid()}", "password": "StrongPassword123!"},
            )

        res_history = self.client.get("/api/history", headers={"X-Client-Id": oversized_id})
        self.assertEqual(res_history.status_code, 400)

        res_export = self.client.get("/api/history/export/csv", headers={"X-Client-Id": "bad;id"})
        self.assertEqual(res_export.status_code, 400)

    def test_malformed_analysis_id_returns_400_on_pdf_and_csv(self):
        reg = self.client.post(
            "/api/auth/register",
            json={"username": f"api_badid_{os.getpid()}", "password": "StrongPassword123!"},
        )
        if reg.status_code == 409:
            self.client.post(
                "/api/auth/login",
                json={"username": f"api_badid_{os.getpid()}", "password": "StrongPassword123!"},
            )

        bad_id = "bad;id!"
        res_pdf = self.client.get(f"/api/history/{bad_id}/pdf")
        self.assertEqual(res_pdf.status_code, 400)

        res_csv = self.client.get(f"/api/history/{bad_id}/csv")
        self.assertEqual(res_csv.status_code, 400)

    def test_cors_origins_env_configuration(self):
        prev_cg = os.environ.pop("CRACKGAUGE_CORS_ORIGINS", None)
        prev_al = os.environ.pop("ALLOWED_ORIGINS", None)
        try:
            self.assertEqual(_get_cors_origins(), ["*"])
            os.environ["CRACKGAUGE_CORS_ORIGINS"] = "http://localhost:5173, http://192.168.1.50:5173"
            self.assertEqual(
                _get_cors_origins(),
                ["http://localhost:5173", "http://192.168.1.50:5173"],
            )
        finally:
            if prev_cg is not None:
                os.environ["CRACKGAUGE_CORS_ORIGINS"] = prev_cg
            else:
                os.environ.pop("CRACKGAUGE_CORS_ORIGINS", None)
            if prev_al is not None:
                os.environ["ALLOWED_ORIGINS"] = prev_al
            else:
                os.environ.pop("ALLOWED_ORIGINS", None)


if __name__ == "__main__":
    unittest.main()
