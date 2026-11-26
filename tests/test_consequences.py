"""Tests for src/consequences.py.

Verifies:
- All four environmental exposure categories (dry interior, humid outdoor, marine chemical, water retaining).
- Missing/uncalibrated width handling without treating pixels as millimetres.
- Invalid inputs, negative numbers, NaNs, and boundary values.
- Orientation classifications (Horizontal, Vertical, Diagonal, Undetermined).
- Mandatory safety disclaimers, uncertainty limitations, and reference citations.
- Stable output schema and JSON serializability.
- User-provided inspection observations (rust staining, efflorescence, spalling).
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest

# Ensure project root is on path so 'src.*' imports work from any cwd.
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.consequences import (
    DEFAULT_EXPOSURE,
    ENGINEERING_REFERENCES,
    SAFETY_DISCLAIMERS,
    SUPPORTED_EXPOSURES,
    TOLERABLE_CRACK_WIDTHS_MM,
    evaluate_crack_consequences,
)


class TestExposureCategories(unittest.TestCase):
    """Verify evaluation across all 4 standard environmental exposure conditions."""

    def test_all_supported_exposures_have_tolerable_widths(self):
        for exp in SUPPORTED_EXPOSURES:
            self.assertIn(exp, TOLERABLE_CRACK_WIDTHS_MM)
            self.assertGreater(TOLERABLE_CRACK_WIDTHS_MM[exp], 0.0)

    def test_dry_interior_exposure(self):
        # Limit is 0.41 mm
        res_within = evaluate_crack_consequences(
            max_width_mm=0.35,
            exposure_condition="dry_interior",
        )
        self.assertEqual(res_within["exposure_condition"], "dry_interior")
        self.assertEqual(res_within["calibration_status"], "calibrated")
        self.assertEqual(res_within["tolerable_width_assessment"]["status"], "within_tolerable_limit")
        self.assertEqual(res_within["tolerable_width_assessment"]["tolerable_limit_mm"], 0.41)
        self.assertEqual(res_within["reinforcement_corrosion"]["risk_level"], "low")

        res_exceeds = evaluate_crack_consequences(
            max_width_mm=0.50,
            exposure_condition="dry_interior",
        )
        self.assertEqual(res_exceeds["tolerable_width_assessment"]["status"], "exceeds_tolerable_limit")
        self.assertEqual(res_exceeds["reinforcement_corrosion"]["risk_level"], "moderate")

    def test_humid_outdoor_exposure(self):
        # Limit is 0.30 mm
        res_within = evaluate_crack_consequences(
            max_width_mm=0.25,
            exposure_condition="humid_outdoor",
        )
        self.assertEqual(res_within["tolerable_width_assessment"]["status"], "within_tolerable_limit")
        self.assertEqual(res_within["tolerable_width_assessment"]["tolerable_limit_mm"], 0.30)

        res_exceeds = evaluate_crack_consequences(
            max_width_mm=0.40,
            exposure_condition="humid_outdoor",
        )
        self.assertEqual(res_exceeds["tolerable_width_assessment"]["status"], "exceeds_tolerable_limit")
        self.assertEqual(res_exceeds["reinforcement_corrosion"]["risk_level"], "high")

    def test_marine_chemical_exposure(self):
        # Limit is 0.15 mm
        res_within = evaluate_crack_consequences(
            max_width_mm=0.12,
            exposure_condition="marine_chemical",
        )
        self.assertEqual(res_within["tolerable_width_assessment"]["status"], "within_tolerable_limit")
        self.assertEqual(res_within["tolerable_width_assessment"]["tolerable_limit_mm"], 0.15)
        self.assertEqual(res_within["reinforcement_corrosion"]["risk_level"], "high")

        res_exceeds = evaluate_crack_consequences(
            max_width_mm=0.25,
            exposure_condition="marine_chemical",
        )
        self.assertEqual(res_exceeds["tolerable_width_assessment"]["status"], "significantly_exceeds_limit")
        self.assertEqual(res_exceeds["overall_risk_category"], "high_concern")

    def test_water_retaining_exposure(self):
        # Limit is 0.10 mm
        res_within = evaluate_crack_consequences(
            max_width_mm=0.08,
            exposure_condition="water_retaining",
        )
        self.assertEqual(res_within["tolerable_width_assessment"]["status"], "within_tolerable_limit")
        self.assertEqual(res_within["tolerable_width_assessment"]["tolerable_limit_mm"], 0.10)
        self.assertEqual(res_within["water_ingress"]["risk_level"], "low")

        res_exceeds = evaluate_crack_consequences(
            max_width_mm=0.15,
            exposure_condition="water_retaining",
        )
        self.assertEqual(res_exceeds["tolerable_width_assessment"]["status"], "exceeds_tolerable_limit")
        self.assertEqual(res_exceeds["water_ingress"]["risk_level"], "high")
        # Check water retaining specific note
        notes = " ".join(res_exceeds["water_ingress"]["implications"])
        self.assertIn("Hydrostatic head", notes)

    def test_exposure_normalization(self):
        # Whitespace and case-insensitivity
        res = evaluate_crack_consequences(
            max_width_mm=0.20,
            exposure_condition="  Humid_Outdoor  ",
        )
        self.assertEqual(res["exposure_condition"], "humid_outdoor")


class TestUncalibratedWidth(unittest.TestCase):
    """Verify handling when image is uncalibrated (pixel measurements only)."""

    def test_uncalibrated_result_structure(self):
        res = evaluate_crack_consequences(
            max_width_mm=None,
            total_length_px=350.0,
            orientation_type="Horizontal",
            exposure_condition="humid_outdoor",
        )
        self.assertEqual(res["calibration_status"], "uncalibrated")
        self.assertIsNone(res["observed_facts"]["max_width_mm"])
        self.assertEqual(res["observed_facts"]["total_length_px"], 350.0)

        # Tolerable width assessment must be guidance-only
        width_ass = res["tolerable_width_assessment"]
        self.assertEqual(width_ass["status"], "uncalibrated_guidance_only")
        self.assertIsNone(width_ass["measured_max_width_mm"])
        self.assertEqual(width_ass["tolerable_limit_mm"], 0.30)
        self.assertIn("Uncalibrated image", width_ass["description"])

        # Risks should be qualitative
        self.assertEqual(res["water_ingress"]["risk_level"], "uncalibrated_qualitative")
        self.assertEqual(res["reinforcement_corrosion"]["risk_level"], "uncalibrated_qualitative")
        self.assertEqual(res["progressive_deterioration"]["spalling_risk"], "uncalibrated_qualitative")
        self.assertEqual(res["overall_risk_category"], "uncalibrated_screening")

        # Recommendations must include scale calibration advice
        recs_text = " ".join(res["recommendations"])
        self.assertIn("calibration", recs_text.lower())


class TestInvalidInputsAndBoundaries(unittest.TestCase):
    """Verify validation of invalid inputs and boundary conditions."""

    def test_negative_width_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(max_width_mm=-0.1)

    def test_negative_mean_width_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(max_width_mm=0.2, mean_width_mm=-0.05)

    def test_negative_length_mm_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(length_mm=-10.0)

    def test_negative_length_px_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(total_length_px=-50.0)

    def test_nan_width_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(max_width_mm=float("nan"))

    def test_inf_width_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(max_width_mm=float("inf"))

    def test_unsupported_exposure_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(exposure_condition="subterranean_volcano")

    def test_non_string_exposure_raises_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_crack_consequences(exposure_condition=123)  # type: ignore

    def test_zero_width_boundary(self):
        # A zero-width crack should evaluate cleanly as within tolerable limit
        res = evaluate_crack_consequences(max_width_mm=0.0)
        self.assertEqual(res["tolerable_width_assessment"]["status"], "within_tolerable_limit")
        self.assertEqual(res["tolerable_width_assessment"]["measured_max_width_mm"], 0.0)

    def test_very_large_width_boundary(self):
        # 5.0 mm crack significantly exceeds all standard limits
        res = evaluate_crack_consequences(max_width_mm=5.0)
        self.assertEqual(res["tolerable_width_assessment"]["status"], "significantly_exceeds_limit")
        self.assertEqual(res["overall_risk_category"], "high_concern")
        self.assertEqual(res["water_ingress"]["risk_level"], "high")
        self.assertEqual(res["reinforcement_corrosion"]["risk_level"], "high")
        self.assertEqual(res["progressive_deterioration"]["spalling_risk"], "high")


class TestOrientationMechanisms(unittest.TestCase):
    """Verify consequence assessment across different crack orientations."""

    def test_horizontal_orientation(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.20,
            orientation_deg=2.5,
            orientation_type="Horizontal",
        )
        struct = res["structural_mechanisms"]
        self.assertEqual(struct["orientation_type"], "Horizontal")
        self.assertEqual(struct["dominant_angle_deg"], 2.5)
        causes_text = " ".join(struct["possible_causes"])
        self.assertIn("Flexural", causes_text)

    def test_vertical_orientation(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.20,
            orientation_deg=88.0,
            orientation_type="Vertical",
        )
        struct = res["structural_mechanisms"]
        self.assertEqual(struct["orientation_type"], "Vertical")
        causes_text = " ".join(struct["possible_causes"])
        self.assertIn("shrinkage", causes_text.lower())
        sig_text = " ".join(struct["structural_significance"])
        self.assertIn("compressive", sig_text.lower())

    def test_diagonal_orientation_elevates_concern(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.25,
            orientation_deg=45.0,
            orientation_type="Diagonal",
        )
        struct = res["structural_mechanisms"]
        self.assertEqual(struct["orientation_type"], "Diagonal")
        causes_text = " ".join(struct["possible_causes"])
        self.assertIn("shear", causes_text.lower())

        # Diagonal cracks indicate shear distress; recommendations must prioritize shear review
        recs_text = " ".join(res["recommendations"])
        self.assertIn("shear", recs_text.lower())
        self.assertIn("structural engineer", recs_text.lower())

    def test_undetermined_orientation(self):
        """Without crack-pattern evidence, undetermined orientation displays a neutral explanation."""
        res = evaluate_crack_consequences(
            max_width_mm=0.20,
            orientation_deg=None,
            orientation_type="Undetermined",
        )
        struct = res["structural_mechanisms"]
        self.assertEqual(struct["orientation_type"], "Undetermined")
        causes_text = " ".join(struct["possible_causes"]).lower()
        self.assertIn("multiple potential causes", causes_text)
        self.assertNotIn("map cracking", causes_text)
        self.assertNotIn("alkali-silica", causes_text)
        self.assertNotIn("asr", causes_text)
        sig_text = " ".join(struct["structural_significance"]).lower()
        self.assertIn("cannot be inferred without field pattern evidence", sig_text)

    def test_undetermined_orientation_with_explicit_pattern_evidence(self):
        """When crack-pattern evidence is explicitly provided in field observations, note it conditionally."""
        res = evaluate_crack_consequences(
            max_width_mm=0.20,
            orientation_deg=None,
            orientation_type="Undetermined",
            observations={"notes": ["Surface shows interconnected polygonal map cracking network."]},
        )
        struct = res["structural_mechanisms"]
        self.assertEqual(struct["orientation_type"], "Undetermined")
        causes_text = " ".join(struct["possible_causes"]).lower()
        self.assertIn("multi-directional crack network noted in inspection observations", causes_text)
        self.assertIn("petrographic analysis is recommended", " ".join(struct["structural_significance"]).lower())

    def test_diagonal_56_deg_orientation_without_pattern_evidence(self):
        """A dominant PCA orientation of 56 deg must NOT diagnose map cracking or ASR without pattern evidence."""
        # Test with the raw string produced by PCA measurement ("Diagonal / Oblique")
        res = evaluate_crack_consequences(
            max_width_mm=0.25,
            orientation_deg=56.0,
            orientation_type="Diagonal / Oblique",
        )
        struct = res["structural_mechanisms"]
        self.assertEqual(struct["orientation_type"], "Diagonal")
        self.assertEqual(struct["dominant_angle_deg"], 56.0)

        causes_text = " ".join(struct["possible_causes"]).lower()
        sig_text = " ".join(struct["structural_significance"]).lower()

        # Must NOT infer map cracking, plastic shrinkage, ASR, or thermal shock as causes
        self.assertNotIn("map cracking", causes_text)
        self.assertNotIn("plastic shrinkage", causes_text)
        self.assertNotIn("alkali-silica", causes_text)
        self.assertNotIn("asr", causes_text)
        self.assertNotIn("thermal shock", causes_text)

        # Must display neutral explanation that multiple causes are possible and cannot be distinguished from orientation alone
        self.assertIn("multiple potential causes", causes_text)
        self.assertIn("geometric inclination alone cannot distinguish", causes_text)

        # Causes must use conditional wording ("possible")
        self.assertTrue(all("possible" in c.lower() or "multiple potential causes" in c.lower() for c in struct["possible_causes"]))

        # Significance must state PCA angle is geometric orientation only, not a diagnosis
        self.assertIn("geometric orientation only", sig_text)
        self.assertIn("not a confirmed structural diagnosis", sig_text)
        self.assertIn("does not indicate map cracking", sig_text)

    def test_diagonal_56_deg_inferred_from_numeric_angle_alone(self):
        """Numeric angle 56 deg alone without explicit orientation_type resolves geometrically to Diagonal."""
        res = evaluate_crack_consequences(
            max_width_mm=0.20,
            orientation_deg=56.0,
            orientation_type=None,
        )
        struct = res["structural_mechanisms"]
        self.assertEqual(struct["orientation_type"], "Diagonal")
        self.assertEqual(struct["dominant_angle_deg"], 56.0)
        causes_text = " ".join(struct["possible_causes"]).lower()
        self.assertNotIn("map cracking", causes_text)
        self.assertNotIn("asr", causes_text)

    def test_conditional_possible_cause_wording_across_all_orientations(self):
        """All orientation sectors must use conditional possible-cause phrasing and neutral multi-cause explanation."""
        for orient_type, deg in (
            ("Horizontal", 0.0),
            ("Vertical", 90.0),
            ("Diagonal", 45.0),
            ("Undetermined", None),
        ):
            res = evaluate_crack_consequences(
                max_width_mm=0.20,
                orientation_deg=deg,
                orientation_type=orient_type,
            )
            struct = res["structural_mechanisms"]
            self.assertGreater(len(struct["possible_causes"]), 0)
            # First entry must explain multiple potential causes
            self.assertIn("multiple potential causes", struct["possible_causes"][0].lower())
            # All other entries must use conditional phrasing
            for c in struct["possible_causes"][1:]:
                self.assertIn("possible", c.lower())


class TestSafetyDisclaimersAndReferences(unittest.TestCase):
    """Verify presence of safety disclaimers, engineering limitations, and citations."""

    def test_safety_disclaimers_present(self):
        res = evaluate_crack_consequences(max_width_mm=0.25)
        limitations = res["uncertainty_and_limitations"]
        self.assertIsInstance(limitations, list)
        self.assertGreaterEqual(len(limitations), 4)

        all_text = " ".join(limitations).lower()
        # Must state surface photos cannot determine depth or capacity
        self.assertIn("surface optical photography cannot determine crack depth", all_text)
        # Must state width alone does not establish structural safety
        self.assertIn("width alone does not establish structural safety", all_text)
        # Must explicitly state it does NOT predict failure dates or declare building safe/unsafe
        self.assertIn("not predict failure dates", all_text)
        # Must recommend professional review
        self.assertIn("licensed professional structural engineer", all_text)

    def test_engineering_references_comprehensive(self):
        res = evaluate_crack_consequences(max_width_mm=0.25)
        refs = res["engineering_references"]
        self.assertIn("ACI_224R_01", refs)
        self.assertIn("IS_456_2000", refs)
        self.assertIn("EN_1992_1_1", refs)
        self.assertIn("CIRIA_C766", refs)
        self.assertIn("ACI_201_2R", refs)
        self.assertIn("ACI_224_1R", refs)

        for key, ref_info in refs.items():
            self.assertIn("title", ref_info)
            self.assertIn("section", ref_info)
            self.assertIn("summary", ref_info)

    def test_each_consequence_section_cites_references(self):
        res = evaluate_crack_consequences(max_width_mm=0.25)
        self.assertTrue(len(res["tolerable_width_assessment"]["references"]) > 0)
        self.assertTrue(len(res["water_ingress"]["references"]) > 0)
        self.assertTrue(len(res["reinforcement_corrosion"]["references"]) > 0)
        self.assertTrue(len(res["progressive_deterioration"]["references"]) > 0)
        self.assertTrue(len(res["structural_mechanisms"]["references"]) > 0)


class TestObservationsHandling(unittest.TestCase):
    """Verify handling of optional user observations (rust, dampness, spalling)."""

    def test_rust_staining_observation(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.15,
            exposure_condition="dry_interior",
            observations={"rust_staining": True},
        )
        self.assertEqual(res["reinforcement_corrosion"]["risk_level"], "high")
        corrosion_text = " ".join(res["reinforcement_corrosion"]["implications"])
        self.assertIn("Surface rust bleeding confirms active subterranean corrosion", corrosion_text)

    def test_dampness_observation(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.08,
            exposure_condition="water_retaining",
            observations="Active dampness and efflorescence on surface",
        )
        water_text = " ".join(res["water_ingress"]["implications"])
        self.assertIn("Active dampness or efflorescence", water_text)

    def test_spalling_observation(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.20,
            observations={"spalling": True},
        )
        self.assertEqual(res["progressive_deterioration"]["spalling_risk"], "high")
        deterioration_text = " ".join(res["progressive_deterioration"]["implications"])
        self.assertIn("Active spalling or delamination detected", deterioration_text)


class TestStableOutputSchemaAndSerialization(unittest.TestCase):
    """Verify that the engine output schema is stable and strictly JSON-serializable."""

    def test_stable_schema_keys(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.28,
            mean_width_mm=0.18,
            length_mm=45.2,
            total_length_px=300.0,
            orientation_deg=15.0,
            orientation_type="Horizontal",
            exposure_condition="humid_outdoor",
        )
        expected_keys = {
            "evaluation_version",
            "exposure_condition",
            "calibration_status",
            "observed_facts",
            "tolerable_width_assessment",
            "water_ingress",
            "reinforcement_corrosion",
            "progressive_deterioration",
            "structural_mechanisms",
            "overall_risk_category",
            "recommendations",
            "uncertainty_and_limitations",
            "engineering_references",
        }
        self.assertEqual(set(res.keys()), expected_keys)

    def test_json_serializability(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.28,
            mean_width_mm=0.18,
            length_mm=45.2,
            total_length_px=300.0,
            orientation_deg=15.0,
            orientation_type="Horizontal",
            exposure_condition="humid_outdoor",
            observations={"notes": ["Fine hairline fracture"]},
        )
        serialized = json.dumps(res)
        deserialized = json.loads(serialized)
        self.assertEqual(deserialized["evaluation_version"], "1.0")
        self.assertEqual(deserialized["calibration_status"], "calibrated")
        self.assertEqual(deserialized["observed_facts"]["max_width_mm"], 0.28)

    def test_unknown_exposure_preserves_uncertainty(self):
        res = evaluate_crack_consequences(
            max_width_mm=0.25,
            mean_width_mm=0.20,
            length_mm=30.0,
            total_length_px=200.0,
            orientation_deg=56.0,
            orientation_type="Diagonal / Oblique",
            exposure_condition="unknown",
        )
        self.assertEqual(res["exposure_condition"], "unknown")
        self.assertEqual(res["overall_risk_category"], "exposure_unknown")
        self.assertEqual(res["tolerable_width_assessment"]["status"], "exposure_unknown")
        self.assertIsNone(res["tolerable_width_assessment"]["tolerable_limit_mm"])
        self.assertIsNone(res["tolerable_width_assessment"]["difference_mm"])
        self.assertEqual(res["water_ingress"]["risk_level"], "exposure_unknown")
        self.assertEqual(res["reinforcement_corrosion"]["risk_level"], "exposure_unknown")


if __name__ == "__main__":
    unittest.main()
