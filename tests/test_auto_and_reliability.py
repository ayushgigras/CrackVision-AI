"""Tests for Module 2 (Automatic Profile Selection) and Module 3 (Offline False-Positive Handling)."""

from __future__ import annotations

import os
import unittest

import cv2
import numpy as np

from src.pipeline_service import PipelineConfig, analyze_image_array
from src.reliability import RELIABILITY_STATES


def _concrete_bg(h: int = 360, w: int = 360, seed: int = 10, noise_std: float = 5.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(175.0, noise_std, size=(h, w))
    base = np.clip(base, 0, 255).astype(np.uint8)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def _make_wood_table_with_cable(h: int = 400, w: int = 400) -> np.ndarray:
    """Synthetic warm-toned wood grain texture with a bright cable casting side shadows."""
    rng = np.random.default_rng(77)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    # Repetitive horizontal wood-grain streaks across the whole frame
    grain = 12.0 * np.sin(2.0 * np.pi * (y * 28.0 + 0.15 * np.sin(x * 6.0)))
    grain += 7.0 * np.sin(2.0 * np.pi * (y * 63.0 + x * 1.5))
    noise = rng.normal(0.0, 4.0, size=(h, w)).astype(np.float32)
    lum = np.clip(145.0 + grain + noise, 40, 230)

    # Warm brownish wood color in BGR
    b = np.clip(lum * 0.52, 0, 255).astype(np.uint8)
    g = np.clip(lum * 0.76, 0, 255).astype(np.uint8)
    r = np.clip(lum * 1.05, 0, 255).astype(np.uint8)
    img = cv2.merge([b, g, r])

    # White cable across the table with dark cast-shadow edges
    cv2.line(img, (20, 222), (380, 192), (55, 70, 90), 3)
    cv2.line(img, (20, 218), (380, 188), (238, 238, 238), 6)
    return img


def _make_tile_grid(h: int = 360, w: int = 360) -> np.ndarray:
    rng = np.random.default_rng(12)
    img = np.clip(rng.normal(195, 3, (h, w)), 0, 255).astype(np.uint8)
    for pos in range(45, h, 60):
        img[pos - 1 : pos + 2, :] = 110
    for pos in range(45, w, 60):
        img[:, pos - 1 : pos + 2] = 110
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


class TestAutoProfileAndReliability(unittest.TestCase):
    """Validate Auto routing and conservative reliability screening across positive & negative cases."""

    def test_auto_profile_on_positive_synthetic_cracks(self):
        # 1. Hairline crack (2 px) -> must NOT be rejected by low coverage
        hair = _concrete_bg(360, 360, seed=1, noise_std=4.0)
        cv2.line(hair, (30, 180), (330, 180), (35, 35, 35), 2)
        res_hair = analyze_image_array(hair, PipelineConfig(segmentation_profile="auto"))
        self.assertIn("auto_selection", res_hair["summary"])
        self.assertIsNotNone(res_hair["summary"]["auto_selection"])
        self.assertGreater(res_hair["summary"]["crack_pixels"], 0)
        self.assertIn(
            res_hair["summary"]["reliability"]["status"],
            ("crack_like_detected", "uncertain_detection"),
        )

        # 2. Wide crack (16 px) -> auto routes to multiscale_fusion or captures full width
        wide = _concrete_bg(360, 360, seed=2, noise_std=6.0)
        cv2.line(wide, (40, 180), (320, 180), (25, 25, 25), 16)
        res_wide = analyze_image_array(wide, PipelineConfig(segmentation_profile="auto"))
        self.assertGreaterEqual(res_wide["summary"]["max_width_px"], 12.0)
        self.assertIn(
            res_wide["summary"]["reliability"]["status"],
            ("crack_like_detected", "uncertain_detection"),
        )

        # 3. Low-contrast faint crack
        low_c = _concrete_bg(360, 360, seed=3, noise_std=3.0)
        cv2.line(low_c, (40, 120), (320, 240), (132, 132, 132), 3)
        res_low = analyze_image_array(low_c, PipelineConfig(segmentation_profile="auto"))
        self.assertGreater(res_low["summary"]["crack_pixels"], 0)
        self.assertIn(
            res_low["summary"]["reliability"]["status"],
            ("crack_like_detected", "uncertain_detection"),
        )

    def test_auto_profile_on_real_image_00001(self):
        real_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "real_images",
            "00001.jpg",
        )
        if not os.path.exists(real_path):
            self.skipTest("00001.jpg not present")
        bgr = cv2.imread(real_path)
        res = analyze_image_array(bgr, PipelineConfig(segmentation_profile="auto"))
        self.assertGreater(res["summary"]["crack_pixels"], 0)
        self.assertIn(res["summary"]["reliability"]["status"], RELIABILITY_STATES)
        self.assertNotEqual(res["summary"]["reliability"]["status"], "unsuitable_input")

    def test_negative_and_unsuitable_cases(self):
        # 1. Blank uniform wall -> no_reliable_crack_detected or unsuitable_input
        blank = np.full((320, 320, 3), 205, dtype=np.uint8)
        res_blank = analyze_image_array(blank, PipelineConfig(segmentation_profile="auto"))
        self.assertIn(
            res_blank["summary"]["reliability"]["status"],
            ("unsuitable_input", "no_reliable_crack_detected"),
        )
        self.assertTrue(res_blank["summary"]["reliability"]["measurements_suppressed_in_primary_view"])

        # 2. Uncracked rough concrete -> no_reliable_crack_detected
        rough = _concrete_bg(360, 360, seed=99, noise_std=14.0)
        res_rough = analyze_image_array(rough, PipelineConfig(segmentation_profile="auto"))
        self.assertIn(
            res_rough["summary"]["reliability"]["status"],
            ("no_reliable_crack_detected", "uncertain_detection"),
        )

        # 3. Wood table + white cable -> rejected as unsuitable_input or uncertain/no_reliable
        wood = _make_wood_table_with_cable()
        res_wood = analyze_image_array(wood, PipelineConfig(segmentation_profile="auto"))
        self.assertIn(
            res_wood["summary"]["reliability"]["status"],
            ("unsuitable_input", "no_reliable_crack_detected", "uncertain_detection"),
        )
        # Engineering diagnostics remain preserved even when primary measurements are withheld
        self.assertIn("engineering_diagnostics", res_wood["summary"])

        # 4. Tile grid -> must NOT be confirmed crack_like_detected
        tiles = _make_tile_grid()
        res_tiles = analyze_image_array(tiles, PipelineConfig(segmentation_profile="auto"))
        self.assertNotEqual(res_tiles["summary"]["reliability"]["status"], "crack_like_detected")

    def test_heterogeneous_scene_and_real_concrete_no_false_face(self):
        # 1. Heterogeneous multi-object room-like scene (colored shirt, wooden door, bright AC)
        scene = np.full((360, 480, 3), 210, dtype=np.uint8)
        scene[20:100, 180:360] = (238, 238, 235)        # White AC unit
        cv2.rectangle(scene, (180, 20), (360, 100), (140, 140, 140), 2)
        scene[120:360, 20:160] = (45, 85, 145)          # Warm brown wooden door
        scene[170:360, 180:340] = (150, 65, 40)         # Blue clothing torso
        scene[110:170, 230:290] = (120, 150, 195)       # Skin-tone region
        res_scene = analyze_image_array(scene, PipelineConfig(segmentation_profile="auto"))
        self.assertIn(
            res_scene["summary"]["reliability"]["status"],
            ("unsuitable_input", "uncertain_detection", "no_reliable_crack_detected"),
        )
        self.assertNotEqual(res_scene["summary"]["reliability"]["status"], "crack_like_detected")

        # 2. All 19 real concrete images in data/real_images/ must NOT trigger false face rejection
        real_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "real_images",
        )
        if os.path.isdir(real_dir):
            from src.reliability import assess_input_suitability
            for fname in sorted(os.listdir(real_dir)):
                if fname.lower().endswith(".jpg"):
                    bgr = cv2.imread(os.path.join(real_dir, fname))
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    suit = assess_input_suitability(bgr, gray)
                    self.assertNotIn("prominent_face_detected", suit["flags"], f"False face on {fname}")

    def test_bilingual_guidance_and_safety_notices_present(self):
        blank = np.full((200, 200, 3), 180, dtype=np.uint8)
        res = analyze_image_array(blank, PipelineConfig(segmentation_profile="auto"))
        rel = res["summary"]["reliability"]
        self.assertTrue(rel["label_en"])
        self.assertTrue(rel["label_hi"])
        self.assertTrue(rel["guidance_en"])
        self.assertTrue(rel["guidance_hi"])
        self.assertIn("safety", rel["safety_notice_en"].lower())
        self.assertTrue(rel["safety_notice_hi"])

    def test_rotated_tile_joint_screened_and_straight_crack_preserved(self):
        # 1. Synthetic rotated orthogonal tile joints (35 deg T-joint, 45 deg cross-joint)
        for angle, kind in ((35.0, "T"), (45.0, "cross")):
            img = _concrete_bg(480, 480, seed=int(angle) + 10, noise_std=3.0)
            rad = np.deg2rad(angle)
            cx, cy = 240, 240
            dx, dy = np.cos(rad) * 260, np.sin(rad) * 260
            px, py = -np.sin(rad) * 260, np.cos(rad) * 260
            cv2.line(img, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), (45, 45, 45), 6)
            if kind == "cross":
                cv2.line(img, (int(cx - px), int(cy - py)), (int(cx + px), int(cy + py)), (45, 45, 45), 6)
            else:
                cv2.line(img, (cx, cy), (int(cx + px), int(cy + py)), (45, 45, 45), 6)
            res = analyze_image_array(img, PipelineConfig(segmentation_profile="auto"))
            rel = res["summary"]["reliability"]
            self.assertEqual(rel["status"], "uncertain_detection")
            self.assertIn("manufactured_joint_suspected", rel["flags"])

        # 2. Genuine straight real crack (00021.jpg) must NOT be rejected by joint screening
        straight_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "real_images",
            "00021.jpg",
        )
        if os.path.isfile(straight_path):
            bgr = cv2.imread(straight_path)
            res_straight = analyze_image_array(bgr, PipelineConfig(segmentation_profile="auto"))
            rel_straight = res_straight["summary"]["reliability"]
            self.assertEqual(rel_straight["status"], "crack_like_detected")
            self.assertNotIn("manufactured_joint_suspected", rel_straight["flags"])
