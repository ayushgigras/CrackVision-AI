import unittest
import numpy as np

from src.measurement import measure_crack_lengths, compute_skeleton


class TestCrackLength(unittest.TestCase):

    def test_empty_crack_mask(self):
        """An empty mask should have zero length and zero components."""
        mask = np.zeros((100, 100), dtype=np.uint8)

        result = measure_crack_lengths(mask)

        self.assertEqual(result["total_length_px"], 0.0)
        self.assertEqual(result["component_count"], 0)

    def test_horizontal_line_length(self):
        """Automatically skeletonized horizontal crack should have positive length."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[49:52, 10:90] = 255

        result = measure_crack_lengths(
            mask,
            enable_gap_closing=False
        )

        measured = result["total_length_px"]

        self.assertGreater(measured, 0.0)

    def test_vertical_line_length(self):
        """Automatically skeletonized vertical crack should have positive length."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:90, 49:52] = 255

        skeleton = compute_skeleton(mask)

        ys, xs = np.where(skeleton > 0)

        # The generated skeleton should be non-empty and vertical.
        self.assertGreater(len(xs), 0)
        self.assertTrue(np.all(xs == 50))
        self.assertEqual(len(np.unique(ys)), len(ys))

        result = measure_crack_lengths(
            mask,
            skeleton=skeleton,
            enable_gap_closing=False
        )

        measured = result["total_length_px"]

        # A continuous straight path of N pixels has N - 1 pixel steps.
        expected_length = float(len(ys) - 1)
        self.assertAlmostEqual(measured, expected_length, places=2)

    def test_horizontal_known_skeleton_length(self):
        """A supplied horizontal skeleton should measure exactly 79 pixels."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[49:52, 10:90] = 255

        skeleton = np.zeros_like(mask)
        skeleton[50, 10:90] = 255

        result = measure_crack_lengths(
            mask,
            skeleton=skeleton,
            enable_gap_closing=False
        )

        measured = result["total_length_px"]

        self.assertAlmostEqual(measured, 79.0, places=2)

    def test_directional_bridging_preserves_parallel_cracks_and_bridges_collinear(self):
        """Directional bridging should bridge collinear 4px gaps without merging parallel cracks."""
        # Parallel 4px-separated horizontal cracks
        par_mask = np.zeros((128, 256), dtype=np.uint8)
        par_mask[50:54, 40:200] = 255
        par_mask[58:62, 40:200] = 255
        par_res = measure_crack_lengths(par_mask, enable_gap_closing=True, gap_closing_ksize=7)
        self.assertEqual(par_res["raw_component_count"], 2)
        self.assertEqual(par_res["component_count"], 2)
        self.assertEqual(par_res["reconstructed_gap_length_px"], 0.0)
        self.assertEqual(len(par_res["bridged_segments"]), 0)

        # Collinear 4px-separated horizontal segments
        col_mask = np.zeros((128, 256), dtype=np.uint8)
        col_mask[60:64, 40:118] = 255
        col_mask[60:64, 123:200] = 255
        col_res = measure_crack_lengths(col_mask, enable_gap_closing=True, gap_closing_ksize=7)
        self.assertEqual(col_res["raw_component_count"], 2)
        self.assertEqual(col_res["component_count"], 1)
        self.assertGreater(col_res["reconstructed_gap_length_px"], 0.0)
        self.assertEqual(len(col_res["bridged_segments"]), 1)
        self.assertGreater(col_res["total_length_px"], col_res["observed_length_px"])

    def test_vertical_known_skeleton_length(self):
        """A supplied vertical skeleton should measure exactly 79 pixels."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:90, 49:52] = 255

        skeleton = np.zeros_like(mask)
        skeleton[10:90, 50] = 255

        result = measure_crack_lengths(
            mask,
            skeleton=skeleton,
            enable_gap_closing=False
        )

        measured = result["total_length_px"]

        self.assertAlmostEqual(measured, 79.0, places=2)

    def test_directional_bridging_preserves_parallel_cracks_and_bridges_collinear(self):
        """Directional bridging should bridge collinear 4px gaps without merging parallel cracks."""
        # Parallel 4px-separated horizontal cracks
        par_mask = np.zeros((128, 256), dtype=np.uint8)
        par_mask[50:54, 40:200] = 255
        par_mask[58:62, 40:200] = 255
        par_res = measure_crack_lengths(par_mask, enable_gap_closing=True, gap_closing_ksize=7)
        self.assertEqual(par_res["raw_component_count"], 2)
        self.assertEqual(par_res["component_count"], 2)
        self.assertEqual(par_res["reconstructed_gap_length_px"], 0.0)
        self.assertEqual(len(par_res["bridged_segments"]), 0)

        # Collinear 4px-separated horizontal segments
        col_mask = np.zeros((128, 256), dtype=np.uint8)
        col_mask[60:64, 40:118] = 255
        col_mask[60:64, 123:200] = 255
        col_res = measure_crack_lengths(col_mask, enable_gap_closing=True, gap_closing_ksize=7)
        self.assertEqual(col_res["raw_component_count"], 2)
        self.assertEqual(col_res["component_count"], 1)
        self.assertGreater(col_res["reconstructed_gap_length_px"], 0.0)
        self.assertEqual(len(col_res["bridged_segments"]), 1)
        self.assertGreater(col_res["total_length_px"], col_res["observed_length_px"])


if __name__ == "__main__":
    unittest.main()