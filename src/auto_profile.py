"""Lightweight, explainable automatic segmentation profile router.

Selects one of CrackGauge's six existing segmentation profiles using fast
downscaled image statistics (texture roughness, illumination variation, local
dark deficit, and candidate width) and applies at most one bounded fallback
when the initial profile produces a degenerate mask.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np

from src.segmentation import SEGMENTATION_PROFILES


def extract_routing_features(gray: np.ndarray) -> Dict[str, float]:
    """Compute lightweight image features on a <=320 px copy of ``gray``."""
    h, w = gray.shape[:2]
    long_edge = max(h, w)
    if long_edge > 320:
        scale = 320.0 / float(long_edge)
        small = cv2.resize(
            gray,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scale = 1.0
        small = gray

    small_f = small.astype(np.float32)
    mean_intensity = float(np.mean(small_f))
    std_intensity = float(np.std(small_f))
    p10, p90 = np.percentile(small_f, [10, 90])
    dynamic_range = float(p90 - p10)

    # Local texture roughness via median-residual MAD
    med = cv2.medianBlur(small, 5)
    texture_roughness = float(np.mean(np.abs(small_f - med.astype(np.float32))))

    # Macro-scale background illumination
    bg_blur = cv2.GaussianBlur(small_f, (31, 31), 0)
    illum_std = float(np.std(bg_blur))

    # Local dark deficit relative to macro illumination
    deficit = np.clip(bg_blur - small_f, 0.0, 255.0)
    dark_deficit_p99 = float(np.percentile(deficit, 99))
    dark_deficit_ratio = float(np.mean(deficit > 22.0))

    # Approximate candidate width from distance transform on dark deficit mask
    cand_thresh = max(18.0, dark_deficit_p99 * 0.45)
    cand_mask = (deficit > cand_thresh).astype(np.uint8)
    est_max_width_px = 0.0
    if np.any(cand_mask):
        dist = cv2.distanceTransform(cand_mask, cv2.DIST_L2, 5)
        est_max_width_px = float(np.max(dist) * 2.0 / max(scale, 1e-6))

    return {
        "mean_intensity": round(mean_intensity, 2),
        "std_intensity": round(std_intensity, 2),
        "dynamic_range": round(dynamic_range, 2),
        "texture_roughness": round(texture_roughness, 2),
        "illum_std": round(illum_std, 2),
        "dark_deficit_p99": round(dark_deficit_p99, 2),
        "dark_deficit_ratio": round(dark_deficit_ratio, 4),
        "est_max_width_px": round(est_max_width_px, 2),
    }


def select_initial_profile(gray: np.ndarray) -> Dict[str, Any]:
    """Select an initial segmentation profile and human-readable rationale."""
    feats = extract_routing_features(gray)

    est_w = feats["est_max_width_px"]
    deficit_p99 = feats["dark_deficit_p99"]
    deficit_ratio = feats["dark_deficit_ratio"]
    rough = feats["texture_roughness"]
    illum_std = feats["illum_std"]
    dyn_range = feats["dynamic_range"]

    if est_w >= 9.0 or (deficit_ratio >= 0.015 and deficit_p99 >= 35.0):
        profile = "multiscale_fusion"
        rationale = (
            "Wide or irregular dark feature candidate detected "
            f"(estimated width ~{est_w:.1f} px); routed to multiscale_fusion "
            "dual-branch segmentation."
        )
    elif dyn_range < 55.0 or (deficit_p99 < 30.0 and rough < 6.0):
        profile = "hysteresis_recovery"
        rationale = (
            "Low-contrast or faint hairline surface features "
            f"(dynamic range {dyn_range:.1f}, dark deficit p99 {deficit_p99:.1f}); "
            "routed to hysteresis_recovery."
        )
    elif illum_std >= 22.0 or rough >= 5.5:
        profile = "hybrid_recovery"
        rationale = (
            "Uneven illumination or textured surface detected "
            f"(illumination std {illum_std:.1f}, roughness {rough:.1f}); "
            "routed to hybrid_recovery."
        )
    elif deficit_p99 >= 28.0 and est_w >= 4.0:
        profile = "guided_recovery"
        rationale = (
            "Moderate-width crack candidate with local contrast variation; "
            "routed to guided_recovery."
        )
    else:
        profile = "baseline"
        rationale = (
            "Clean high-contrast surface with sharp narrow ridge characteristics; "
            "routed to baseline."
        )

    assert profile in SEGMENTATION_PROFILES
    return {
        "selected_profile": profile,
        "rationale": rationale,
        "features": feats,
    }


def should_trigger_fallback(
    seg_results: Dict[str, Any],
    features: Dict[str, float],
    initial_profile: str,
) -> Optional[str]:
    """Return a single bounded fallback profile if initial output looks degenerate."""
    crack_pixels = int(seg_results.get("crack_pixels") or 0)
    crack_pct = float(seg_results.get("crack_percent") or 0.0)
    deficit_p99 = float(features.get("dark_deficit_p99") or 0.0)
    est_w = float(features.get("est_max_width_px") or 0.0)

    # Missed prominent dark candidate -> recover once
    if crack_pixels == 0 and deficit_p99 >= 32.0:
        if est_w >= 7.0 and initial_profile != "multiscale_fusion":
            return "multiscale_fusion"
        if initial_profile != "hysteresis_recovery":
            return "hysteresis_recovery"

    # Excessive mask blowup -> fall back to a more conservative profile
    if crack_pct > 18.0:
        if initial_profile != "multiscale_fusion":
            return "multiscale_fusion"
        if initial_profile != "baseline":
            return "baseline"

    return None
