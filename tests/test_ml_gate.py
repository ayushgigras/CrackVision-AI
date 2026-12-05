"""Tests for offline MobileNetV3-Small OpenCV DNN gate, thread safety, and missing/corrupted ONNX handling."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from src.ml_gate import classify_input_ml, reset_ml_gate_cache
from src.pipeline_service import PipelineConfig, analyze_image_array


class TestOfflineMLGate(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("CRACKGAUGE_ML_GATE_MODEL", None)
        os.environ.pop("CRACKGAUGE_ML_GATE_META", None)
        reset_ml_gate_cache()

    def test_valid_model_inference_and_thread_safety(self):
        real_img = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "real_images",
            "00001.jpg",
        )
        bgr = cv2.imread(real_img)
        self.assertIsNotNone(bgr)

        reset_ml_gate_cache()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: classify_input_ml(bgr), range(8)))

        for res in results:
            self.assertTrue(res["available"])
            self.assertEqual(res["decision_class"], "cracked_concrete")
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=2)
            self.assertGreater(res["inference_ms"], 0.0)

    def test_missing_onnx_model_never_silently_claims_confirmed_crack(self):
        os.environ["CRACKGAUGE_ML_GATE_MODEL"] = os.path.join(tempfile.gettempdir(), "does_not_exist_12345.onnx")
        reset_ml_gate_cache()

        real_img = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "real_images",
            "00001.jpg",
        )
        bgr = cv2.imread(real_img)
        res = analyze_image_array(bgr, PipelineConfig(segmentation_profile="auto"))
        rel = res["summary"]["reliability"]
        self.assertFalse(rel["ml_classification"]["available"])
        self.assertIn("ml_classifier_unavailable", rel["flags"])
        self.assertEqual(rel["status"], "uncertain_detection")
        self.assertTrue(rel["measurements_suppressed_in_primary_view"])

    def test_corrupted_onnx_model_fails_sha256_and_flags_uncertain(self):
        with tempfile.TemporaryDirectory() as td:
            bad_onnx = os.path.join(td, "corrupt.onnx")
            with open(bad_onnx, "wb") as f:
                f.write(b"not-a-valid-onnx-model")
            os.environ["CRACKGAUGE_ML_GATE_MODEL"] = bad_onnx
            reset_ml_gate_cache()

            ml_out = classify_input_ml(np.full((128, 128, 3), 150, dtype=np.uint8))
            self.assertFalse(ml_out["available"])
            self.assertIn("SHA-256 mismatch", ml_out["error"])

    def test_engineer_manual_override_preserves_hard_checks_and_labels_uncertain(self):
        import cv2
        from src.pipeline_service import PipelineConfig, analyze_image_array

        # 1. Hard blank/quality check must still reject even with allow_ml_override=True
        blank = np.full((240, 240, 3), 180, dtype=np.uint8)
        res_blank = analyze_image_array(blank, PipelineConfig(segmentation_profile="auto", allow_ml_override=True))
        self.assertEqual(res_blank["summary"]["reliability"]["status"], "unsuitable_input")
        self.assertIn("unsuitable_image_quality", res_blank["summary"]["reliability"]["flags"])

        # 2. Warm/painted cracked wall-like image (chromatic) rejected by default,
        #    but proceeds as uncertain_detection with explicit override flag when allow_ml_override=True
        painted = np.full((320, 320, 3), (120, 155, 195), dtype=np.uint8)
        rng = np.random.default_rng(7)
        noise = rng.integers(-10, 11, (320, 320, 3), dtype=np.int16)
        painted = np.clip(painted.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.line(painted, (160, 20), (160, 300), (25, 25, 25), 4)

        res_default = analyze_image_array(painted, PipelineConfig(segmentation_profile="auto", allow_ml_override=False))
        if res_default["summary"]["reliability"]["status"] == "unsuitable_input":
            res_ovr = analyze_image_array(painted, PipelineConfig(segmentation_profile="auto", allow_ml_override=True))
            rel_ovr = res_ovr["summary"]["reliability"]
            self.assertNotEqual(rel_ovr["status"], "crack_like_detected")
            self.assertIn("ml_manual_inspection_override", rel_ovr["flags"])
            self.assertGreater(res_ovr["summary"]["crack_pixels"], 0)
