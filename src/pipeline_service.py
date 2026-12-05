"""CrackGauge In-Memory Pipeline Service (Step 1-5, no CLI dependency).

This module is the single reusable entry point for:
  - The FastAPI web server (src/api.py)
  - Future mobile/desktop integrations

It DOES NOT import or depend on main.py, argparse, or any CLI scaffolding.
All existing src/* modules are called with their real typed arguments so that
existing unit tests for those modules remain unaffected.

Usage example::

    import cv2
    from src.pipeline_service import PipelineConfig, analyze_image_array

    image = cv2.imread("data/sample_images/crack_synthetic_01.jpg")
    config = PipelineConfig(segmentation_profile="baseline")
    result = analyze_image_array(image, config)
    print(result["summary"])
    # result["visuals"]["overlay"] is a data: URL safe for an <img> tag
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Literal, Optional, Union

import cv2
import numpy as np

# Ensure project root is on sys.path when this module is imported directly.
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.preprocessing import run_preprocessing_pipeline
from src.segmentation import SEGMENTATION_PROFILES, create_crack_overlay, run_segmentation_pipeline
from src.measurement import (
    create_length_visualization_image,
    create_orientation_visualization_image,
    create_width_visualization_image,
    measure_crack_lengths,
    measure_crack_orientations,
    measure_crack_widths,
    classify_component_morphology,
    compute_skeleton,
    compute_distance_transform,
    run_measurement_pipeline,
)
from src.calibration import (
    calibrate_measurements,
    detect_aruco_calibration,
    get_calibration_scale,
    rectify_coplanar_image,
)
from src.consequences import (
    DEFAULT_EXPOSURE,
    SUPPORTED_EXPOSURES,
    evaluate_crack_consequences,
)
from src.auto_profile import select_initial_profile, should_trigger_fallback
from src.reliability import assess_detection_reliability, assess_input_suitability

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SUPPORTED_PROFILES = tuple(SEGMENTATION_PROFILES)
_SUPPORTED_PROFILE_INPUTS = ("auto",) + _SUPPORTED_PROFILES
_SUPPORTED_BIN_METHODS = ("otsu", "cutoff")
_SUPPORTED_FUSION_MODES = ("frangi_primary", "intersection", "union")
_SUPPORTED_EXPOSURES = tuple(SUPPORTED_EXPOSURES) + ("unknown",)
_SUPPORTED_ARUCO_DICTS = (
    "DICT_4X4_50",
    "DICT_5X5_50",
    "DICT_6X6_50",
    "DICT_7X7_50",
)

# Max long-edge (pixels) for preview images sent in JSON.
_PREVIEW_MAX_EDGE = 1280

# Default bounded long-edge (pixels) for CV pipeline processing (edge/Pi optimization).
# Set max_processing_edge=None in PipelineConfig to process at full native resolution.
_DEFAULT_MAX_PROCESSING_EDGE = 1280

# Safe computational limits for decoded input images to prevent OOM / timeout on edge devices.
_MAX_INPUT_PIXELS = 48_000_000   # 48 megapixels
_MAX_INPUT_DIMENSION = 12000     # 12,000 px on either axis


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """Typed configuration for one crack-analysis run.

    Attributes
    ----------
    segmentation_profile:
        One of ``"baseline"``, ``"adaptive_recovery"``, or
        ``"guided_recovery"``.  Default is ``"baseline"``.
    bin_method:
        Ridge binarisation method: ``"otsu"`` or ``"cutoff"``.
    fusion:
        Mask fusion mode used only by the ``baseline`` profile.
    min_area:
        Minimum component pixel area for the Frangi filter step.
    gap_closing_ksize:
        Morphological closing kernel size for Step 4A length measurement.
        Set to 0 or 1 to disable.
    gap_closing_iters:
        Number of closing iterations.
    marker_size_mm:
        Physical side-length of the ArUco marker visible in the image (mm).
        When provided, automatic ArUco calibration is attempted.
    mm_per_pixel:
        Direct physical scale (mm/px).  Mutually exclusive with the
        *reference_length_* pair and with ``marker_size_mm``.
    reference_length_mm:
        Physical length of a known reference object (mm).  Must be paired
        with ``reference_length_px``.
    reference_length_px:
        Pixel length of the same reference object.
    aruco_dictionary:
        OpenCV ArUco dictionary name.  Default is ``"DICT_4X4_50"``.
    save_to_disk:
        When *True* and ``output_dir`` is set, intermediate step images are
        written to disk (mirrors the CLI behaviour).  Defaults to *False*.
    output_dir:
        Filesystem directory for saved artifacts; ignored when
        ``save_to_disk`` is *False*.
    """

    segmentation_profile: Literal[
        "auto",
        "baseline",
        "adaptive_recovery",
        "guided_recovery",
        "hysteresis_recovery",
        "hybrid_recovery",
        "multiscale_fusion",
    ] = "baseline"
    bin_method: Literal["otsu", "cutoff"] = "otsu"
    fusion: Literal["frangi_primary", "intersection", "union"] = "frangi_primary"
    min_area: int = 80
    gap_closing_ksize: int = 7
    gap_closing_iters: int = 1
    marker_size_mm: Optional[float] = None
    mm_per_pixel: Optional[float] = None
    reference_length_mm: Optional[float] = None
    reference_length_px: Optional[float] = None
    aruco_dictionary: str = "DICT_4X4_50"
    exposure_condition: Literal[
        "dry_interior", "humid_outdoor", "marine_chemical", "water_retaining", "unknown"
    ] = "humid_outdoor"
    user_observations: Optional[Union[dict, list, str]] = None
    max_processing_edge: Optional[int] = _DEFAULT_MAX_PROCESSING_EDGE
    allow_ml_override: bool = False
    save_to_disk: bool = False
    output_dir: Optional[str] = None

    def validate(self) -> None:
        """Raise ``ValueError`` for contradictory or out-of-range settings."""
        if self.segmentation_profile not in _SUPPORTED_PROFILE_INPUTS:
            raise ValueError(
                f"segmentation_profile must be one of {_SUPPORTED_PROFILE_INPUTS}; "
                f"got {self.segmentation_profile!r}"
            )
        if self.bin_method not in _SUPPORTED_BIN_METHODS:
            raise ValueError(
                f"bin_method must be one of {_SUPPORTED_BIN_METHODS}; "
                f"got {self.bin_method!r}"
            )
        if self.fusion not in _SUPPORTED_FUSION_MODES:
            raise ValueError(
                f"fusion must be one of {_SUPPORTED_FUSION_MODES}; "
                f"got {self.fusion!r}"
            )
        if self.min_area < 1:
            raise ValueError("min_area must be a positive integer")
        if self.gap_closing_ksize < 0:
            raise ValueError("gap_closing_ksize must be >= 0")
        if self.gap_closing_iters < 1:
            raise ValueError("gap_closing_iters must be >= 1")
        if self.aruco_dictionary not in _SUPPORTED_ARUCO_DICTS:
            raise ValueError(
                f"aruco_dictionary must be one of {_SUPPORTED_ARUCO_DICTS}; "
                f"got {self.aruco_dictionary!r}"
            )
        if self.exposure_condition not in _SUPPORTED_EXPOSURES:
            raise ValueError(
                f"exposure_condition must be one of {_SUPPORTED_EXPOSURES}; "
                f"got {self.exposure_condition!r}"
            )
        if self.max_processing_edge is not None and (
            self.max_processing_edge < 128 or self.max_processing_edge > 4096
        ):
            raise ValueError(
                f"max_processing_edge must be None or between 128 and 4096; "
                f"got {self.max_processing_edge!r}"
            )

        # Calibration mutual-exclusion rules (mirrors get_calibration_scale logic)
        n_calibration_sources = sum(
            x is not None
            for x in (
                self.marker_size_mm,
                self.mm_per_pixel,
                self.reference_length_mm,
            )
        )
        if n_calibration_sources > 1:
            raise ValueError(
                "Specify at most one calibration source: marker_size_mm, "
                "mm_per_pixel, or the (reference_length_mm + reference_length_px) pair."
            )
        if (self.reference_length_mm is None) != (self.reference_length_px is None):
            raise ValueError(
                "reference_length_mm and reference_length_px must both be "
                "provided together or both omitted."
            )
        if self.mm_per_pixel is not None and self.mm_per_pixel <= 0:
            raise ValueError("mm_per_pixel must be positive")
        if self.marker_size_mm is not None and self.marker_size_mm <= 0:
            raise ValueError("marker_size_mm must be positive")
        if self.reference_length_mm is not None and self.reference_length_mm <= 0:
            raise ValueError("reference_length_mm must be positive")
        if self.reference_length_px is not None and self.reference_length_px <= 0:
            raise ValueError("reference_length_px must be positive")


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _safe_float(value) -> Optional[float]:
    """Convert a NumPy scalar or Python number to a JSON-safe float.

    Returns *None* for NaN, Infinity, or non-numeric types.
    Never raises.
    """
    try:
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def _safe_int(value) -> Optional[int]:
    """Convert a NumPy integer or Python int to a native Python int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bgr_to_png_dataurl(
    image_bgr: np.ndarray,
    max_edge: Optional[int] = None,
) -> str:
    """Encode a BGR NumPy array as a ``data:image/png;base64,…`` URL.

    Parameters
    ----------
    image_bgr:
        OpenCV BGR image array (uint8).
    max_edge:
        When given, down-scales the image so its longest edge equals this
        value (aspect-ratio preserved).  Used for preview thumbnails.

    Returns
    -------
    str
        RFC 2397 data URL; safe to assign directly to an ``<img src>``
        attribute in React.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot encode empty or None image array")

    img = image_bgr.copy()
    if max_edge is not None:
        h, w = img.shape[:2]
        long_edge = max(h, w)
        if long_edge > max_edge:
            scale = max_edge / long_edge
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("cv2.imencode failed: could not encode image as PNG")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _gray_to_png_dataurl(
    image_gray: np.ndarray,
    max_edge: Optional[int] = None,
) -> str:
    """Encode a single-channel grayscale array as a PNG data URL."""
    if image_gray is None or image_gray.size == 0:
        raise ValueError("Cannot encode empty or None grayscale array")
    bgr = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
    return _bgr_to_png_dataurl(bgr, max_edge=max_edge)


def _image_to_png_dataurl(
    image: np.ndarray,
    max_edge: Optional[int] = None,
) -> str:
    """Encode an image NumPy array (BGR or grayscale) as a PNG data URL.

    Parameters
    ----------
    image:
        NumPy image array (uint8). Supported shapes:
        - 2D grayscale: ``(H, W)``
        - 3D single-channel: ``(H, W, 1)``
        - 3D BGR color: ``(H, W, 3)``
    max_edge:
        Optional maximum long-edge constraint (pixels) for preview thumbnails.

    Returns
    -------
    str
        RFC 2397 ``data:image/png;base64,...`` data URL.

    Raises
    ------
    ValueError
        If image is None, empty, or has unsupported dimensions / channel count.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot encode empty or None image array")

    if image.ndim == 2:
        return _gray_to_png_dataurl(image, max_edge=max_edge)
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 3:
            return _bgr_to_png_dataurl(image, max_edge=max_edge)
        elif channels == 1:
            return _gray_to_png_dataurl(image[:, :, 0], max_edge=max_edge)
        else:
            raise ValueError(
                f"Unsupported number of channels for image encoding: {channels} "
                f"(expected 1 or 3 channels, shape: {image.shape})"
            )
    else:
        raise ValueError(
            f"Unsupported image dimensions for encoding: ndim={image.ndim} "
            f"(expected 2 or 3 dimensions, shape: {image.shape})"
        )


# ---------------------------------------------------------------------------
# Core public function
# ---------------------------------------------------------------------------

def analyze_image_array(
    image_bgr: np.ndarray,
    config: Optional[PipelineConfig] = None,
    *,
    image_name: str = "upload",
) -> dict:
    """Run the full CrackGauge pipeline on an in-memory BGR image.

    This function is the single entry point used by the API layer and tests.
    It does **not** read from or write to disk unless
    ``config.save_to_disk`` is *True* and ``config.output_dir`` is set.

    Parameters
    ----------
    image_bgr:
        Decoded BGR image as returned by ``cv2.imdecode`` or ``cv2.imread``.
        Must be a 3-channel, uint8 array.
    config:
        Pipeline configuration.  If *None*, all defaults apply.
    image_name:
        Human-readable identifier used in terminal progress prints and in the
        response ``image_name`` field.

    Returns
    -------
    dict
        A JSON-serializable dictionary.  All NumPy arrays have been replaced
        by base64 PNG data URLs.  All NumPy scalars have been cast to native
        Python types.  NaN and ±Infinity values are replaced with *None*.

        Top-level keys
        ~~~~~~~~~~~~~~
        * ``image_name``   – str
        * ``dimensions``   – {width: int, height: int}
        * ``summary``      – measurement + calibration scalars
        * ``components``   – per-crack-component list
        * ``visuals``      – base64 data URLs for all visual artifacts

    Raises
    ------
    ValueError
        For invalid images or contradictory configuration.
    RuntimeError
        If OpenCV cannot encode an output image.
    """
    if config is None:
        config = PipelineConfig()
    config.validate()

    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            "image_bgr must be a 3-channel BGR uint8 NumPy array "
            f"(received shape {getattr(image_bgr, 'shape', None)})"
        )
    if image_bgr.dtype != np.uint8:
        raise ValueError(
            f"image_bgr must have dtype uint8; got {image_bgr.dtype}"
        )

    t_total_start = time.perf_counter()

    h, w = image_bgr.shape[:2]
    if h < 16 or w < 16:
        raise ValueError(
            f"Image is too small for analysis ({w}×{h} px). "
            "Minimum supported size is 16×16 px."
        )
    total_pixels = h * w
    if w > _MAX_INPUT_DIMENSION or h > _MAX_INPUT_DIMENSION or total_pixels > _MAX_INPUT_PIXELS:
        raise ValueError(
            f"Image resolution ({w}×{h}, {total_pixels / 1_000_000:.1f} MP) exceeds the safe "
            f"processing limit ({_MAX_INPUT_PIXELS // 1_000_000} MP / {_MAX_INPUT_DIMENSION} px max edge). "
            "Please resize or crop the image before uploading."
        )

    # Resolve disk-saving options
    output_dir = config.output_dir if config.save_to_disk else None

    # ------------------------------------------------------------------
    # Bounded processing resolution (aspect-ratio preserved)
    # ------------------------------------------------------------------
    t_resize_start = time.perf_counter()
    orig_w, orig_h = w, h
    long_edge = max(orig_w, orig_h)
    if config.max_processing_edge is not None and long_edge > config.max_processing_edge:
        target_scale = float(config.max_processing_edge) / float(long_edge)
        proc_w = max(16, int(round(orig_w * target_scale)))
        proc_h = max(16, int(round(orig_h * target_scale)))
        # Exact mean scale factor across axes (aspect ratio preserved)
        resize_scale = ((proc_w / float(orig_w)) + (proc_h / float(orig_h))) * 0.5
        proc_bgr = cv2.resize(image_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        was_resized = True
    else:
        proc_w, proc_h = orig_w, orig_h
        resize_scale = 1.0
        proc_bgr = image_bgr
        was_resized = False
    resize_ms = (time.perf_counter() - t_resize_start) * 1000.0

    # ------------------------------------------------------------------
    # Steps 1-4: Preprocessing → Segmentation → Measurement
    # ------------------------------------------------------------------
    from src.preprocessing import (
        to_grayscale,
        reduce_noise,
        enhance_contrast,
        adaptive_threshold,
        morphological_cleanup,
    )

    # ------------------------------------------------------------------
    # Pre-check ArUco planar rectification if marker_size_mm is configured
    # ------------------------------------------------------------------
    t_aruco_start = time.perf_counter()
    aruco_result = {
        "is_calibrated": False,
        "status": "marker_not_configured",
        "mm_per_pixel": None,
        "mm_per_pixel_original": None,
        "marker_id": None,
        "marker_size_mm": None,
        "rectified_marker_data_url": None,
        "calibration_quality": None,
        "plane_rectified": False,
        "warnings": [],
    }

    calibration_scale: Optional[float] = None
    working_bgr = proc_bgr
    raw_aruco: Optional[dict] = None

    if config.marker_size_mm is not None:
        raw_aruco = detect_aruco_calibration(
            proc_bgr,
            marker_size_mm=config.marker_size_mm,
            dictionary_name=config.aruco_dictionary,
        )
        # Fallback to original resolution if downscaled image missed a small marker
        if not raw_aruco.get("is_calibrated") and was_resized:
            orig_aruco = detect_aruco_calibration(
                image_bgr,
                marker_size_mm=config.marker_size_mm,
                dictionary_name=config.aruco_dictionary,
            )
            if orig_aruco.get("is_calibrated") and orig_aruco.get("marker_corners") is not None:
                raw_aruco = orig_aruco
                raw_aruco["marker_corners"] = orig_aruco["marker_corners"] * np.float32(resize_scale)
                if orig_aruco.get("mm_per_pixel") is not None:
                    raw_aruco["mm_per_pixel"] = float(orig_aruco["mm_per_pixel"]) / resize_scale

        proc_mm_per_px = _safe_float(raw_aruco.get("mm_per_pixel"))
        orig_mm_per_px = (
            _safe_float(proc_mm_per_px * resize_scale) if proc_mm_per_px is not None else None
        )
        aruco_result = {
            "is_calibrated": raw_aruco.get("is_calibrated", False),
            "status": raw_aruco.get("status", "unknown"),
            "mm_per_pixel": proc_mm_per_px,
            "mm_per_pixel_original": orig_mm_per_px,
            "marker_id": _safe_int(raw_aruco.get("marker_id")),
            "marker_size_mm": _safe_float(config.marker_size_mm),
            "rectified_marker_data_url": None,
            "calibration_quality": raw_aruco.get("calibration_quality"),
            "plane_rectified": False,
            "warnings": list(raw_aruco.get("warnings") or []),
        }
        rectified = raw_aruco.get("rectified_marker")
        if raw_aruco.get("is_calibrated") and rectified is not None:
            aruco_result["rectified_marker_data_url"] = _image_to_png_dataurl(
                rectified, max_edge=_PREVIEW_MAX_EDGE
            )
            # Apply planar homography rectification to coplanar measurement region when tilted
            if (
                raw_aruco.get("side_cv", 0.0) > 0.02
                and raw_aruco.get("calibration_quality") != "poor"
                and raw_aruco.get("marker_corners") is not None
            ):
                rect_max_edge = config.max_processing_edge or 2048
                plane_rect = rectify_coplanar_image(
                    proc_bgr,
                    raw_aruco["marker_corners"],
                    config.marker_size_mm,
                    max_output_edge=rect_max_edge,
                )
                if plane_rect.get("applied") and plane_rect.get("rectified_image") is not None:
                    working_bgr = plane_rect["rectified_image"]
                    aruco_result["mm_per_pixel"] = _safe_float(plane_rect["mm_per_pixel"])
                    aruco_result["plane_rectified"] = True
                for w_msg in plane_rect.get("warnings", []):
                    if w_msg not in aruco_result["warnings"]:
                        aruco_result["warnings"].append(w_msg)

        calibration_scale = aruco_result["mm_per_pixel"]
    aruco_ms = (time.perf_counter() - t_aruco_start) * 1000.0

    # Build conservative ArUco marker polygon + perspective-warp border exclusion mask
    exclusion_mask: Optional[np.ndarray] = None
    analysis_bgr = working_bgr
    if raw_aruco is not None and raw_aruco.get("is_calibrated"):
        wh, ww = working_bgr.shape[:2]
        excl = np.zeros((wh, ww), dtype=np.uint8)
        active_corners = None
        if aruco_result.get("plane_rectified") and isinstance(plane_rect, dict):
            active_corners = plane_rect.get("rectified_marker_corners")
            valid_warp = plane_rect.get("valid_mask")
            if valid_warp is not None and valid_warp.shape[:2] == (wh, ww):
                excl[valid_warp == 0] = 255
        elif raw_aruco.get("marker_corners") is not None:
            active_corners = raw_aruco["marker_corners"]

        marker_poly_mask = np.zeros((wh, ww), dtype=np.uint8)
        if active_corners is not None:
            pts = np.asarray(active_corners, dtype=np.float32).reshape(4, 2)
            center = pts.mean(axis=0, keepdims=True)
            # Conservative 8% outward margin covers marker border + edge halo without clipping nearby cracks
            expanded = np.round(center + (pts - center) * 1.16).astype(np.int32)
            cv2.fillConvexPoly(marker_poly_mask, expanded, 255)
            excl[marker_poly_mask > 0] = 255

        if np.any(excl > 0):
            exclusion_mask = excl
            analysis_bgr = working_bgr.copy()
            ring = cv2.dilate(marker_poly_mask, np.ones((21, 21), np.uint8), iterations=1) & (excl == 0)
            if np.any(ring > 0):
                fill_bgr = tuple(int(round(v)) for v in np.median(working_bgr[ring > 0], axis=0))
            elif np.any(excl == 0):
                fill_bgr = tuple(int(round(v)) for v in np.median(working_bgr[excl == 0], axis=0))
            else:
                fill_bgr = (210, 210, 210)
            analysis_bgr[excl > 0] = fill_bgr

    # Step 1 sub-steps (in-memory) + Pre-Segmentation Input Suitability Gate
    t_prep_start = time.perf_counter()
    gray = to_grayscale(analysis_bgr)

    t_suit_start = time.perf_counter()
    suitability = assess_input_suitability(
        analysis_bgr,
        gray,
        allow_ml_override=config.allow_ml_override,
    )
    suitability_ms = (time.perf_counter() - t_suit_start) * 1000.0

    if not suitability.get("is_suitable", True):
        import platform
        import socket

        rel_out = suitability["reliability"]
        empty_mask = np.zeros((proc_h, proc_w), dtype=np.uint8)
        t_vis_start = time.perf_counter()
        orig_url = _bgr_to_png_dataurl(
            proc_bgr if (was_resized and max(proc_w, proc_h) <= _PREVIEW_MAX_EDGE) else image_bgr,
            max_edge=_PREVIEW_MAX_EDGE,
        )
        empty_mask_url = _gray_to_png_dataurl(empty_mask, max_edge=_PREVIEW_MAX_EDGE)
        visual_encoding_ms = (time.perf_counter() - t_vis_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        processing_dimensions = {
            "width": proc_w,
            "height": proc_h,
            "resize_scale": round(float(resize_scale), 6),
            "was_resized": was_resized,
            "max_processing_edge": config.max_processing_edge,
        }
        return {
            "image_name": image_name,
            "segmentation_profile": config.segmentation_profile,
            "requested_profile": config.segmentation_profile,
            "dimensions": {"width": orig_w, "height": orig_h},
            "processing_dimensions": processing_dimensions,
            "summary": {
                "crack_coverage_percent": 0.0,
                "crack_pixels": 0,
                "exposure_condition": str(config.exposure_condition),
                "gap_closing_method": "skipped_unsuitable_input",
                "processing_device": {
                    "hostname": socket.gethostname(),
                    "architecture": platform.machine(),
                    "platform": platform.platform(),
                    "python_version": platform.python_version(),
                    "opencv_version": getattr(cv2, "__version__", "unknown"),
                },
                "max_width_px": 0.0,
                "mean_width_px": 0.0,
                "median_width_px": 0.0,
                "std_width_px": 0.0,
                "total_length_px": 0.0,
                "observed_length_px": 0.0,
                "reconstructed_gap_length_px": 0.0,
                "component_count": 0,
                "raw_component_count": 0,
                "dominant_angle_deg": None,
                "dominant_type": "Undetermined",
                "calibration": aruco_result,
                "auto_selection": None,
                "reliability": rel_out,
                "engineering_diagnostics": {
                    "raw_max_width_px": 0.0,
                    "raw_mean_width_px": 0.0,
                    "raw_total_length_px": 0.0,
                    "raw_component_count": 0,
                    "raw_crack_coverage_percent": 0.0,
                    "reliability_status": rel_out["status"],
                    "reliability_flags": rel_out["flags"],
                },
                "processing_resolution": {
                    "original_width": orig_w,
                    "original_height": orig_h,
                    "processing_width": proc_w,
                    "processing_height": proc_h,
                    "resize_scale": round(float(resize_scale), 6),
                    "was_resized": was_resized,
                    "max_processing_edge": config.max_processing_edge,
                    "coordinate_space": "processing_image",
                },
                "timings_ms": {
                    "resize_ms": round(resize_ms, 2),
                    "aruco_calibration_ms": round(aruco_ms, 2),
                    "suitability_ms": round(suitability_ms, 2),
                    "ml_inference_ms": round(float((rel_out.get("ml_classification") or {}).get("inference_ms") or 0.0), 2),
                    "auto_routing_ms": 0.0,
                    "preprocessing_ms": 0.0,
                    "segmentation_ms": 0.0,
                    "measurement_ms": 0.0,
                    "reliability_ms": round(suitability_ms, 2),
                    "visual_encoding_ms": round(visual_encoding_ms, 2),
                    "consequences_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                },
            },
            "components": [],
            "visuals": {
                "original": orig_url,
                "crack_mask": empty_mask_url,
                "overlay": orig_url,
                "width_heatmap": orig_url,
                "length_map": orig_url,
                "orientation_map": orig_url,
                "rectified_marker": None,
            },
            "consequences": None,
        }

    t_auto_start = time.perf_counter()
    auto_selection_info: Optional[dict] = None
    if config.segmentation_profile == "auto":
        route = select_initial_profile(gray)
        active_profile = route["selected_profile"]
        auto_selection_info = {
            "requested_profile": "auto",
            "selected_profile": active_profile,
            "fallback_used": False,
            "fallback_from": None,
            "rationale": route["rationale"],
            "image_features": route["features"],
        }
    else:
        active_profile = config.segmentation_profile
    auto_routing_ms = (time.perf_counter() - t_auto_start) * 1000.0

    def _build_prep_results(profile_name: str) -> dict:
        if profile_name == "multiscale_fusion" and not config.save_to_disk:
            # multiscale_fusion operates directly on grayscale with its own bilateral +
            # mild CLAHE + macro-background pipeline; skip unused adaptive steps.
            b_img = gray
            e_img = gray
            bin_img = np.zeros_like(gray, dtype=np.uint8)
            cm_img = bin_img
        else:
            b_img = reduce_noise(gray, ksize=9)
            e_img = enhance_contrast(b_img, clip_limit=3.0)
            bin_img = adaptive_threshold(e_img, block_size=21, C=5)
            cm_img = morphological_cleanup(bin_img)
        return {
            "image_name": image_name,
            "image_path": "",          # no real path in API context
            "original": working_bgr,
            "gray": gray,
            "blurred": b_img,
            "enhanced": e_img,
            "binary": bin_img,
            "crack_mask": cm_img,
        }

    prep_results = _build_prep_results(active_profile)
    preprocessing_ms = (time.perf_counter() - t_prep_start) * 1000.0 - auto_routing_ms

    # Step 2: Segmentation
    t_seg_start = time.perf_counter()
    seg_results = run_segmentation_pipeline(
        preprocessed_results=prep_results,
        output_dir=output_dir,
        sigmas=(1, 2, 3, 4),
        binarize_method=config.bin_method,
        min_area=config.min_area,
        fusion_mode=config.fusion,
        segmentation_profile=active_profile,
        save_steps=config.save_to_disk,
    )

    if config.segmentation_profile == "auto" and auto_selection_info is not None:
        fallback_profile = should_trigger_fallback(
            seg_results,
            auto_selection_info["image_features"],
            active_profile,
        )
        if fallback_profile is not None:
            if active_profile == "multiscale_fusion" and not config.save_to_disk:
                prep_results = _build_prep_results(fallback_profile)
            seg_results = run_segmentation_pipeline(
                preprocessed_results=prep_results,
                output_dir=output_dir,
                sigmas=(1, 2, 3, 4),
                binarize_method=config.bin_method,
                min_area=config.min_area,
                fusion_mode=config.fusion,
                segmentation_profile=fallback_profile,
                save_steps=config.save_to_disk,
            )
            auto_selection_info["fallback_used"] = True
            auto_selection_info["fallback_from"] = active_profile
            auto_selection_info["selected_profile"] = fallback_profile
            auto_selection_info["rationale"] += (
                f" Bounded fallback triggered from {active_profile} to {fallback_profile}."
            )
            active_profile = fallback_profile
    if exclusion_mask is not None and seg_results.get("final_mask") is not None:
        seg_results["final_mask"][exclusion_mask > 0] = 0
        seg_results["overlay"] = create_crack_overlay(working_bgr, seg_results["final_mask"])
        cp = int(np.count_nonzero(seg_results["final_mask"] > 0))
        seg_results["crack_pixels"] = cp
        seg_results["crack_percent"] = (cp / float(max(1, seg_results["final_mask"].size))) * 100.0
    segmentation_ms = (time.perf_counter() - t_seg_start) * 1000.0

    # Steps 3, 4A, 4B: Width, Length, Orientation
    t_meas_start = time.perf_counter()
    meas_results = run_measurement_pipeline(
        segmentation_results=seg_results,
        output_dir=output_dir,
        gap_closing_ksize=config.gap_closing_ksize,
        gap_closing_iters=config.gap_closing_iters,
        enable_gap_closing=(config.gap_closing_ksize > 1),
        save_steps=config.save_to_disk,
        exclusion_mask=exclusion_mask,
    )
    measurement_ms = (time.perf_counter() - t_meas_start) * 1000.0

    # ------------------------------------------------------------------
    # Step 5: Calibration
    # ------------------------------------------------------------------
    if config.marker_size_mm is None:
        # Manual / reference-based calibration (defined in original image pixels)
        orig_calibration_scale = get_calibration_scale(
            mm_per_pixel=config.mm_per_pixel,
            reference_length_mm=config.reference_length_mm,
            reference_length_px=config.reference_length_px,
        )
        if orig_calibration_scale is not None:
            calibration_scale = float(orig_calibration_scale) / resize_scale
            aruco_result = {
                "is_calibrated": True,
                "status": "manual_scale",
                "mm_per_pixel": _safe_float(calibration_scale),
                "mm_per_pixel_original": _safe_float(orig_calibration_scale),
                "marker_id": None,
                "marker_size_mm": None,
                "rectified_marker_data_url": None,
                "calibration_quality": "manual",
                "plane_rectified": False,
                "warnings": [],
            }

    if calibration_scale is not None:
        meas_results = calibrate_measurements(meas_results, calibration_scale)
        if config.marker_size_mm is not None:
            # Merge ArUco detection metadata into the calibration sub-dict
            meas_results.setdefault("calibration", {}).update(aruco_result)
        else:
            meas_results.setdefault("calibration", {}).update(aruco_result)

    # ------------------------------------------------------------------
    # Build JSON-safe response
    # ------------------------------------------------------------------
    calibration_sub = meas_results.get("calibration", aruco_result)

    calibration_out = {
        "is_calibrated": bool(calibration_sub.get("is_calibrated", False)),
        "status": str(calibration_sub.get("status", "not_calibrated")),
        "mm_per_pixel": _safe_float(calibration_sub.get("mm_per_pixel")),
        "mm_per_pixel_original": _safe_float(calibration_sub.get("mm_per_pixel_original")),
        "marker_id": _safe_int(calibration_sub.get("marker_id")),
        "marker_size_mm": _safe_float(calibration_sub.get("marker_size_mm")),
        "calibration_quality": calibration_sub.get("calibration_quality"),
        "plane_rectified": bool(calibration_sub.get("plane_rectified", False)),
        "warnings": list(calibration_sub.get("warnings") or []),
    }

    # Per-component list
    # Length pipeline: components have keys id, length_px, skeleton_pixels,
    #                  mask_area, centroid, bbox
    # calibrate_measurements adds length_mm when calibrated.
    raw_components = meas_results.get("components", [])
    morph_annotations, morph_breakdown = classify_component_morphology(
        meas_results.get("closed_mask", seg_results["final_mask"]),
        raw_components,
        meas_results.get("dist_transform"),
    )
    components_out = []
    for idx, comp in enumerate(raw_components):
        comp_dict: dict = {
            "id": _safe_int(comp.get("id")),
            "length_px": _safe_float(comp.get("length_px")),
            "skeleton_pixels": _safe_int(comp.get("skeleton_pixels")),
            "mask_area_px": _safe_int(comp.get("mask_area")),
            "centroid_x": _safe_float(comp["centroid"][0]) if comp.get("centroid") else None,
            "centroid_y": _safe_float(comp["centroid"][1]) if comp.get("centroid") else None,
            "bbox_x": _safe_int(comp["bbox"][0]) if comp.get("bbox") else None,
            "bbox_y": _safe_int(comp["bbox"][1]) if comp.get("bbox") else None,
            "bbox_w": _safe_int(comp["bbox"][2]) if comp.get("bbox") else None,
            "bbox_h": _safe_int(comp["bbox"][3]) if comp.get("bbox") else None,
        }
        if idx < len(morph_annotations):
            comp_dict.update(morph_annotations[idx])
        if "length_mm" in comp:
            comp_dict["length_mm"] = _safe_float(comp["length_mm"])
        components_out.append(comp_dict)

    import platform
    import socket

    summary: dict = {
        # Segmentation
        "crack_coverage_percent": _safe_float(seg_results.get("crack_percent")),
        "crack_pixels": _safe_int(seg_results.get("crack_pixels")),
        "exposure_condition": str(config.exposure_condition),
        "gap_closing_method": str(meas_results.get("gap_closing_method", "directional")),
        "processing_device": {
            "hostname": socket.gethostname(),
            "architecture": platform.machine(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "opencv_version": getattr(cv2, "__version__", "unknown"),
        },
        # Width (Step 3)
        "max_width_px": _safe_float(meas_results.get("max_width_px")),
        "mean_width_px": _safe_float(meas_results.get("mean_width_px")),
        "median_width_px": _safe_float(meas_results.get("median_width_px")),
        "std_width_px": _safe_float(meas_results.get("std_width_px")),
        "interior_mean_width_px": _safe_float(meas_results.get("interior_mean_width_px")),
        "interior_median_width_px": _safe_float(meas_results.get("interior_median_width_px")),
        "junction_excluded_max_width_px": _safe_float(meas_results.get("junction_excluded_max_width_px")),
        "skeleton_points": _safe_int(meas_results.get("skeleton_points")),
        # Length (Step 4A)
        "total_length_px": _safe_float(meas_results.get("total_length_px")),
        "observed_length_px": _safe_float(meas_results.get("observed_length_px")),
        "reconstructed_gap_length_px": _safe_float(meas_results.get("reconstructed_gap_length_px")),
        "component_count": _safe_int(meas_results.get("component_count")),
        "raw_component_count": _safe_int(meas_results.get("raw_component_count")),
        # Orientation (Step 4B)
        "dominant_angle_deg": _safe_float(meas_results.get("dominant_angle_deg")),
        "dominant_type": str(meas_results.get("dominant_type", "Undetermined")),
        # Heuristic component morphology breakdown (preserves all regions)
        "morphology_breakdown": morph_breakdown,
        # Calibration: mm values only present when calibrated
        "calibration": calibration_out,
    }

    # Add _mm fields only when they actually exist in meas_results
    for px_key in ("max_width", "mean_width", "median_width", "std_width", "total_length"):
        mm_key = f"{px_key}_mm"
        if mm_key in meas_results:
            summary[mm_key] = _safe_float(meas_results[mm_key])

    # ------------------------------------------------------------------
    # Visual artifacts: encode as PNG data URLs
    # All visualizations are produced at the original image resolution.
    # Previews sent via JSON are scaled to ≤ PREVIEW_MAX_EDGE on their
    # longest side so payload size stays manageable.
    # ------------------------------------------------------------------
    t_vis_start = time.perf_counter()
    overlay_bgr = seg_results.get("overlay")          # BGR, processing resolution
    final_mask = seg_results.get("final_mask")         # grayscale
    width_vis_bgr = meas_results.get("width_vis")     # BGR heatmap
    length_vis_bgr = meas_results.get("length_vis")   # BGR annotated
    orient_vis_bgr = meas_results.get("orientation_vis")  # BGR PCA

    original_vis_src = proc_bgr if (was_resized and max(proc_w, proc_h) <= _PREVIEW_MAX_EDGE) else image_bgr
    visuals: dict = {
        "original": _bgr_to_png_dataurl(original_vis_src, max_edge=_PREVIEW_MAX_EDGE),
        "crack_mask": _gray_to_png_dataurl(final_mask, max_edge=_PREVIEW_MAX_EDGE),
        "overlay": _bgr_to_png_dataurl(overlay_bgr, max_edge=_PREVIEW_MAX_EDGE),
        "width_heatmap": _bgr_to_png_dataurl(width_vis_bgr, max_edge=_PREVIEW_MAX_EDGE),
        "length_map": _bgr_to_png_dataurl(length_vis_bgr, max_edge=_PREVIEW_MAX_EDGE),
        "orientation_map": _bgr_to_png_dataurl(orient_vis_bgr, max_edge=_PREVIEW_MAX_EDGE),
        "rectified_marker": aruco_result.get("rectified_marker_data_url"),
    }
    visual_encoding_ms = (time.perf_counter() - t_vis_start) * 1000.0

    # ------------------------------------------------------------------
    # Consequence evaluation (Phase 1)
    # ------------------------------------------------------------------
    t_cons_start = time.perf_counter()
    calibrated_max_w_mm = _safe_float(meas_results.get("max_width_mm"))
    calibrated_mean_w_mm = _safe_float(meas_results.get("mean_width_mm"))
    calibrated_len_mm = _safe_float(meas_results.get("total_length_mm"))
    total_len_px = _safe_float(meas_results.get("total_length_px"))
    dom_angle = _safe_float(meas_results.get("dominant_angle_deg"))
    dom_type = str(meas_results.get("dominant_type", "Undetermined"))

    # ------------------------------------------------------------------
    # Offline Reliability & False-Positive Screening (Module 3)
    # ------------------------------------------------------------------
    t_rel_start = time.perf_counter()
    reliability_out = assess_detection_reliability(
        analysis_bgr,
        gray,
        seg_results["final_mask"],
        raw_components,
        meas_results,
        suitability=suitability,
    )
    reliability_ms = (time.perf_counter() - t_rel_start) * 1000.0

    consequences = evaluate_crack_consequences(
        max_width_mm=calibrated_max_w_mm,
        mean_width_mm=calibrated_mean_w_mm,
        length_mm=calibrated_len_mm,
        total_length_px=total_len_px,
        orientation_deg=dom_angle,
        orientation_type=dom_type,
        exposure_condition=config.exposure_condition,
        observations=config.user_observations,
    )
    consequences_ms = (time.perf_counter() - t_cons_start) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    summary["auto_selection"] = auto_selection_info
    summary["reliability"] = reliability_out
    summary["engineering_diagnostics"] = {
        "raw_max_width_px": summary.get("max_width_px"),
        "raw_mean_width_px": summary.get("mean_width_px"),
        "raw_total_length_px": summary.get("total_length_px"),
        "raw_component_count": summary.get("component_count"),
        "raw_crack_coverage_percent": summary.get("crack_coverage_percent"),
        "reliability_status": reliability_out["status"],
        "reliability_flags": reliability_out["flags"],
    }

    processing_dimensions = {
        "width": proc_w,
        "height": proc_h,
        "resize_scale": round(float(resize_scale), 6),
        "was_resized": was_resized,
        "max_processing_edge": config.max_processing_edge,
    }
    summary["processing_resolution"] = {
        "original_width": orig_w,
        "original_height": orig_h,
        "processing_width": proc_w,
        "processing_height": proc_h,
        "resize_scale": round(float(resize_scale), 6),
        "was_resized": was_resized,
        "max_processing_edge": config.max_processing_edge,
        "coordinate_space": "processing_image",
    }
    summary["timings_ms"] = {
        "resize_ms": round(resize_ms, 2),
        "aruco_calibration_ms": round(aruco_ms, 2),
        "suitability_ms": round(suitability_ms, 2),
        "ml_inference_ms": round(float((reliability_out.get("ml_classification") or {}).get("inference_ms") or 0.0), 2),
        "auto_routing_ms": round(auto_routing_ms, 2),
        "preprocessing_ms": round(preprocessing_ms, 2),
        "segmentation_ms": round(segmentation_ms, 2),
        "measurement_ms": round(measurement_ms, 2),
        "reliability_ms": round(reliability_ms, 2),
        "visual_encoding_ms": round(visual_encoding_ms, 2),
        "consequences_ms": round(consequences_ms, 2),
        "total_ms": round(total_ms, 2),
    }

    return {
        "image_name": image_name,
        "segmentation_profile": active_profile,
        "requested_profile": config.segmentation_profile,
        "dimensions": {"width": orig_w, "height": orig_h},
        "processing_dimensions": processing_dimensions,
        "summary": summary,
        "components": components_out,
        "visuals": visuals,
        "consequences": consequences,
    }
