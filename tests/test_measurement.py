import unittest
import numpy as np

from src.measurement import measure_crack_widths


class TestCrackWidth(unittest.TestCase):

    def test_empty_crack_mask(self):
        mask = np.zeros((100, 100), dtype=np.uint8)

        result = measure_crack_widths(mask)

        self.assertEqual(result["max_width_px"], 0.0)
        self.assertEqual(result["mean_width_px"], 0.0)
        self.assertEqual(result["median_width_px"], 0.0)
        self.assertEqual(result["skeleton_points"], 0)

    def test_horizontal_cracks_different_widths(self):
        thicknesses = [2, 3, 4, 5, 6, 7, 8, 9, 10]

        print("\n--- Horizontal Crack Width Evaluation ---")

        for thickness in thicknesses:
            with self.subTest(thickness=thickness):
                mask = np.zeros((100, 100), dtype=np.uint8)

                start_row = (100 - thickness) // 2
                mask[start_row:start_row + thickness, 10:90] = 255

                result = measure_crack_widths(mask)

                measured = result["median_width_px"]
                error = abs(thickness - measured)

                print(
                    f"Expected: {thickness:2d} px | "
                    f"Measured: {measured:.2f} px | "
                    f"Error: {error:.2f} px"
                )

                # Sanity check: the detected crack should have positive width.
                self.assertGreater(measured, 0)

    def test_vertical_crack_width(self):
        mask = np.zeros((100, 100), dtype=np.uint8)

        mask[10:90, 48:53] = 255

        result = measure_crack_widths(mask)

        measured = result["median_width_px"]
        error = abs(5 - measured)

        print("\n--- Vertical Crack Width Evaluation ---")
        print(f"Expected: 5 px | Measured: {measured:.2f} px")
        print(f"Absolute Error: {error:.2f} px")

        self.assertGreater(measured, 0)
        self.assertLessEqual(error, 1.0)

    def test_interior_width_and_junction_excluded_stats(self):
        """Interior width and junction-excluded max width should be populated."""
        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[62:66, 20:108] = 255  # 4px horizontal trunk
        res = measure_crack_widths(mask)
        self.assertAlmostEqual(res["interior_mean_width_px"], 4.0, places=2)
        self.assertAlmostEqual(res["interior_median_width_px"], 4.0, places=2)
        self.assertGreater(res["interior_point_count"], 0)
        self.assertAlmostEqual(res["junction_excluded_max_width_px"], 4.0, places=2)

    def test_narrow_image_hud_visualizations_do_not_crash(self):
        """Responsive HUD banners on narrow 200x200 images should render cleanly."""
        from src.measurement import (
            create_length_visualization_image,
            create_orientation_visualization_image,
        )
        img = np.full((200, 200, 3), 180, dtype=np.uint8)
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[98:102, 20:180] = 255
        skel = np.zeros((200, 200), dtype=np.uint8)
        skel[100, 20:180] = 255

        len_vis = create_length_visualization_image(
            img, mask, skel, [{"id": 1, "length_px": 160.0, "centroid": (100.0, 100.0), "bbox": (20, 98, 160, 4)}], 160.0, raw_component_count=2
        )
        self.assertEqual(len_vis.shape, (200, 200, 3))

        ori_vis = create_orientation_visualization_image(
            img,
            mask,
            skel,
            {
                "components": [],
                "dominant_angle_deg": 56.0,
                "dominant_type": "Diagonal / Oblique",
                "dominant_center": (100.0, 100.0),
                "dominant_eigenvector": np.array([0.56, 0.83], dtype=np.float32),
                "evaluated_component_count": 1,
            },
        )
        self.assertEqual(ori_vis.shape, (200, 200, 3))


if __name__ == "__main__":
    unittest.main()