import unittest
import numpy as np
import cv2

from src.calibration import (
    assess_marker_geometry,
    calculate_mm_per_pixel,
    calibrate_measurements,
    detect_aruco_calibration,
    get_calibration_scale,
    rectify_aruco_marker,
    rectify_coplanar_image,
)


class TestCalibration(unittest.TestCase):
    def test_calculate_mm_per_pixel_valid(self):
        scale = calculate_mm_per_pixel(50.0, 1000.0)
        self.assertAlmostEqual(scale, 0.05)

    def test_calculate_mm_per_pixel_invalid(self):
        with self.assertRaises(ValueError):
            calculate_mm_per_pixel(0, 100)
        with self.assertRaises(ValueError):
            calculate_mm_per_pixel(50, 0)
        with self.assertRaises(ValueError):
            calculate_mm_per_pixel(-10, 100)

    def test_calibrate_measurements(self):
        mock_meas = {
            "max_width_px": 10.0,
            "mean_width_px": 5.0,
            "median_width_px": 4.0,
            "std_width_px": 1.0,
            "total_length_px": 200.0,
            "components": [
                {"id": 1, "length_px": 120.0},
                {"id": 2, "length_px": 80.0},
            ],
        }
        scale = 0.05
        calibrated = calibrate_measurements(mock_meas, scale)

        self.assertAlmostEqual(calibrated["max_width_mm"], 0.5)
        self.assertAlmostEqual(calibrated["mean_width_mm"], 0.25)
        self.assertAlmostEqual(calibrated["median_width_mm"], 0.20)
        self.assertAlmostEqual(calibrated["std_width_mm"], 0.05)
        self.assertAlmostEqual(calibrated["total_length_mm"], 10.0)

        # Ensure original pixel values are preserved
        self.assertEqual(calibrated["max_width_px"], 10.0)
        self.assertEqual(calibrated["total_length_px"], 200.0)

        # Check metadata
        self.assertTrue(calibrated["calibration"]["is_calibrated"])
        self.assertAlmostEqual(calibrated["calibration"]["mm_per_pixel"], 0.05)
        self.assertAlmostEqual(calibrated["calibration"]["pixels_per_mm"], 20.0)

        # Check components
        self.assertAlmostEqual(calibrated["components"][0]["length_mm"], 6.0)
        self.assertAlmostEqual(calibrated["components"][1]["length_mm"], 4.0)

    def test_get_calibration_scale(self):
        self.assertIsNone(get_calibration_scale())
        self.assertAlmostEqual(get_calibration_scale(mm_per_pixel=0.05), 0.05)
        self.assertAlmostEqual(
            get_calibration_scale(reference_length_mm=100.0, reference_length_px=2000.0),
            0.05,
        )

        with self.assertRaises(ValueError):
            get_calibration_scale(mm_per_pixel=0.05, reference_length_mm=100.0)

        with self.assertRaises(ValueError):
            get_calibration_scale(reference_length_mm=100.0)

        with self.assertRaises(ValueError):
            get_calibration_scale(mm_per_pixel=-1.0)

    def test_aruco_detection_and_rectification(self):
        # Generate marker with white border for robust detection
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        raw_marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 400)
        bordered = cv2.copyMakeBorder(raw_marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)

        res = detect_aruco_calibration(bordered, marker_size_mm=50.0)
        self.assertTrue(res["is_calibrated"])
        self.assertEqual(res["marker_id"], 0)
        self.assertIsNotNone(res["mm_per_pixel"])
        self.assertAlmostEqual(res["marker_size_mm"], 50.0)
        self.assertEqual(res["rectified_marker"].shape, (600, 600))

    def test_aruco_detection_and_rectification_color_bgr(self):
        # Generate 3-channel BGR marker image to test color channel preservation
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        raw_marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 400)
        bordered = cv2.copyMakeBorder(raw_marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
        bordered_bgr = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)
        # Add distinct color patch in the border area to ensure BGR channels are preserved
        bordered_bgr[:20, :20] = [255, 0, 0]  # Pure Blue

        res = detect_aruco_calibration(bordered_bgr, marker_size_mm=50.0)
        self.assertTrue(res["is_calibrated"])
        self.assertEqual(res["marker_id"], 0)
        self.assertIsNotNone(res["mm_per_pixel"])
        self.assertAlmostEqual(res["marker_size_mm"], 50.0)
        # Verify 3-channel BGR shape is preserved in rectified_marker
        self.assertEqual(res["rectified_marker"].shape, (600, 600, 3))

    def test_assess_marker_geometry_and_planar_rectification(self):
        """Planar homography rectification should warn on tilt and reject poor geometry."""
        poor_corners = np.array([[0, 0], [5, 0], [5, 20], [0, 2]], dtype=np.float32)
        geom = assess_marker_geometry(poor_corners)
        self.assertEqual(geom["calibration_quality"], "poor")
        self.assertGreater(len(geom["warnings"]), 0)

        blank = np.full((100, 100, 3), 200, dtype=np.uint8)
        rejected = rectify_coplanar_image(blank, poor_corners, marker_size_mm=50.0)
        self.assertFalse(rejected["applied"])

        # Moderate tilt on real synthetic marker
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        raw = cv2.aruco.generateImageMarker(aruco_dict, 0, 180)
        bordered = cv2.copyMakeBorder(raw, 36, 36, 36, 36, cv2.BORDER_CONSTANT, value=255)
        marker_bgr = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)
        canvas = np.full((600, 600, 3), 210, dtype=np.uint8)
        canvas[60:312, 174:426] = marker_bgr
        src_pts = np.float32([[0, 0], [599, 0], [599, 599], [0, 599]])
        dst_pts = np.float32([[120, 60], [479, 60], [599, 599], [0, 599]])
        tilted = cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src_pts, dst_pts), (600, 600), borderValue=(210, 210, 210))

        cal = detect_aruco_calibration(tilted, marker_size_mm=50.0)
        self.assertTrue(cal["is_calibrated"])
        self.assertIn(cal["calibration_quality"], ("moderate_tilt", "good"))
        plane = rectify_coplanar_image(tilted, cal["marker_corners"], marker_size_mm=50.0)
        self.assertTrue(plane["applied"])
        self.assertIsNotNone(plane["rectified_image"])
        self.assertGreater(plane["mm_per_pixel"], 0.0)
        self.assertIsNotNone(plane.get("rectified_marker_corners"))
        self.assertIsNotNone(plane.get("valid_mask"))

    def test_marker_and_warp_border_excluded_and_bridge_blocked(self):
        from src.measurement import _bridge_collinear_skeleton_gaps
        from src.pipeline_service import PipelineConfig, analyze_image_array
        from src.report import generate_pdf_report

        # 1. Tilted ArUco marker without any crack -> marker & warp borders must NOT be segmented
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        raw = cv2.aruco.generateImageMarker(aruco_dict, 0, 180)
        bordered = cv2.copyMakeBorder(raw, 36, 36, 36, 36, cv2.BORDER_CONSTANT, value=255)
        canvas = np.full((600, 600, 3), 245, dtype=np.uint8)
        canvas[60:312, 174:426] = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)
        src_pts = np.float32([[0, 0], [599, 0], [599, 599], [0, 599]])
        dst_pts = np.float32([[120, 60], [479, 60], [599, 599], [0, 599]])
        tilted = cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src_pts, dst_pts), (600, 600), borderValue=(245, 245, 245))

        res = analyze_image_array(tilted, PipelineConfig(segmentation_profile="auto", marker_size_mm=50.0))
        self.assertTrue(res["summary"]["calibration"]["is_calibrated"])
        self.assertEqual(res["summary"]["crack_pixels"], 0)
        self.assertIsNotNone(res["visuals"]["original"])

        # 2. Bridge across exclusion_mask must be blocked
        mask = np.zeros((100, 120), dtype=np.uint8)
        skel = np.zeros((100, 120), dtype=np.uint8)
        mask[48:53, 10:45] = 1
        mask[48:53, 55:90] = 1
        skel[50, 10:45] = 255
        skel[50, 55:90] = 255
        excl = np.zeros((100, 120), dtype=np.uint8)
        excl[:, 48:52] = 255
        _, _, segs_blocked = _bridge_collinear_skeleton_gaps(skel, mask, max_gap_px=15.0, exclusion_mask=excl)
        self.assertEqual(len(segs_blocked), 0)

        # 3. Report export generates valid PDF for unconfirmed/unsuitable detection
        pdf_simple = generate_pdf_report(res, report_mode="simple")
        pdf_eng = generate_pdf_report(res, report_mode="engineer")
        self.assertTrue(pdf_simple.startswith(b"%PDF"))
        self.assertTrue(pdf_eng.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
