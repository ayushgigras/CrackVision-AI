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
