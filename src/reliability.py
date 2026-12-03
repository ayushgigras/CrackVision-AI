"""Conservative offline input suitability & detection reliability layer.

Provides two stages:
1. ``assess_input_suitability(image_bgr, gray)`` — fast pre-segmentation gate
   that checks image quality (blank/exposure/blur), prominent human faces via
   local OpenCV Haar cascades (without facial identification or biometric
   storage), and coarse multi-object color/scene heterogeneity. When input is
   clearly unsuitable, expensive segmentation can be skipped immediately.
2. ``assess_detection_reliability(...)`` — post-segmentation screening across
   four explicit states:
     - ``crack_like_detected``
     - ``uncertain_detection``
     - ``no_reliable_crack_detected``
     - ``unsuitable_input``

Design principles:
- Never reject genuine hairline cracks based on low coverage alone.
- Never reject genuine wide/rough concrete cracks due to isolated Haar noise.
- Never present heuristic indicators as calibrated confidence percentages.
- Never interpret unsuccessful detection as confirmation of structural safety.
- Preserve diagnostic masks and measurements for explicit engineering review.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

RELIABILITY_STATES = (
    "crack_like_detected",
    "uncertain_detection",
    "no_reliable_crack_detected",
    "unsuitable_input",
)

_FACE_CASCADE_DEFAULT: Optional[cv2.CascadeClassifier] = None
_FACE_CASCADE_ALT2: Optional[cv2.CascadeClassifier] = None
_CASCADES_LOADED = False


def _load_face_cascades() -> Tuple[Optional[cv2.CascadeClassifier], Optional[cv2.CascadeClassifier]]:
    """Lazily load local OpenCV Haar face cascades without network access."""
    global _FACE_CASCADE_DEFAULT, _FACE_CASCADE_ALT2, _CASCADES_LOADED
    if _CASCADES_LOADED:
        return _FACE_CASCADE_DEFAULT, _FACE_CASCADE_ALT2

    search_dirs: List[str] = []
    cv_data = getattr(cv2, "data", None)
    if cv_data is not None and getattr(cv_data, "haarcascades", None):
        search_dirs.append(cv_data.haarcascades)
    search_dirs.append("/usr/share/opencv4/haarcascades/")
    search_dirs.append("/usr/share/opencv/haarcascades/")

    for d in search_dirs:
        p_def = os.path.join(d, "haarcascade_frontalface_default.xml")
        if _FACE_CASCADE_DEFAULT is None and os.path.isfile(p_def):
            c = cv2.CascadeClassifier(p_def)
            if not c.empty():
                _FACE_CASCADE_DEFAULT = c
        p_alt = os.path.join(d, "haarcascade_frontalface_alt2.xml")
        if _FACE_CASCADE_ALT2 is None and os.path.isfile(p_alt):
            c = cv2.CascadeClassifier(p_alt)
            if not c.empty():
                _FACE_CASCADE_ALT2 = c

    _CASCADES_LOADED = True
    return _FACE_CASCADE_DEFAULT, _FACE_CASCADE_ALT2


def _detect_prominent_human_face(
    small_bgr: np.ndarray,
    small_gray: np.ndarray,
) -> Tuple[bool, int]:
    """Conservatively detect prominent human faces to avoid false positives on concrete.

    Returns ``(has_prominent_face, confirmed_count)``. Does not identify faces
    or store any biometric features.
    """
    c_def, c_alt = _load_face_cascades()
    if c_def is None and c_alt is None:
        return False, 0

    sh, sw = small_gray.shape[:2]
    min_dim = max(36, int(min(sh, sw) * 0.10))
    frame_area = float(max(1, sh * sw))

    eq_gray = cv2.equalizeHist(small_gray)
    candidates = []
    if c_def is not None:
        rects = c_def.detectMultiScale(
            eq_gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(min_dim, min_dim),
        )
        if len(rects) > 0:
            candidates.extend(rects)
    elif c_alt is not None:
        rects = c_alt.detectMultiScale(
            eq_gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(min_dim, min_dim),
        )
        if len(rects) > 0:
            candidates.extend(rects)

    if not candidates:
        return False, 0

    ycrcb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    is_grayscale_like = float(np.mean(hsv[:, :, 1])) < 8.0

    confirmed = 0
    for (fx, fy, fw, fh) in candidates:
        area_frac = float(fw * fh) / frame_area
        if area_frac < 0.015:
            continue

        # Corroborate candidate to prevent isolated false detections on concrete textures
        alt_confirmed = False
        if c_alt is not None and c_def is not None:
            pad = int(0.15 * max(fw, fh))
            x0, y0 = max(0, fx - pad), max(0, fy - pad)
            x1, y1 = min(sw, fx + fw + pad), min(sh, fy + fh + pad)
            roi = eq_gray[y0:y1, x0:x1]
            if roi.shape[0] >= min_dim and roi.shape[1] >= min_dim:
                alt_rects = c_alt.detectMultiScale(
                    roi,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(max(24, int(min_dim * 0.7)), max(24, int(min_dim * 0.7))),
                )
                alt_confirmed = len(alt_rects) > 0

        skin_confirmed = False
        if not is_grayscale_like:
            roi_ycc = ycrcb[fy : fy + fh, fx : fx + fw]
            skin_mask = (
                (roi_ycc[:, :, 1] >= 133)
                & (roi_ycc[:, :, 1] <= 178)
                & (roi_ycc[:, :, 2] >= 77)
                & (roi_ycc[:, :, 2] <= 130)
            )
            skin_confirmed = float(np.mean(skin_mask)) >= 0.22

        if (c_alt is None or alt_confirmed) and (is_grayscale_like or skin_confirmed or area_frac >= 0.04):
            confirmed += 1

    return confirmed > 0, confirmed


_MESSAGES: Dict[str, Dict[str, str]] = {
    "crack_like_detected": {
        "label_en": "Crack-like feature detected",
        "label_hi": "दरार जैसी आकृति मिली",
        "guidance_en": (
            "Coherent dark linear/crack-like feature detected. Verify scale "
            "calibration and confirm critical dimensions on site."
        ),
        "guidance_hi": (
            "स्पष्ट गहरी दरार जैसी आकृति मिली है। माप स्केल की जांच करें और "
            "साइट पर प्रत्यक्ष निरीक्षण से पुष्टि करें।"
        ),
        "safety_notice_en": (
            "Preliminary optical screening only; not a certified structural assessment."
        ),
        "safety_notice_hi": (
            "यह केवल प्रारंभिक ऑप्टिकल जांच है; प्रमाणित संरचनात्मक मूल्यांकन नहीं है।"
        ),
    },
    "uncertain_detection": {
        "label_en": "Uncertain detection",
        "label_hi": "अनिश्चित पहचान",
        "guidance_en": (
            "Surface suitability or detected features are uncertain (low contrast, "
            "fragmentation, or non-typical surface patterns). Retake a sharp, evenly "
            "lit close-up photograph of the concrete surface or review diagnostics in Engineer Mode."
        ),
        "guidance_hi": (
            "सतह की उपयुक्तता या मिली आकृति अनिश्चित है (कम कंट्रास्ट, बिखराव या असामान्य सतह पैटर्न)। "
            "समान रोशनी में कंक्रीट सतह की स्पष्ट नज़दीकी फ़ोटो दोबारा लें या इंजीनियर मोड में जांचें।"
        ),
        "safety_notice_en": (
            "Uncertain optical result does not confirm structural safety or absence of damage."
        ),
        "safety_notice_hi": (
            "अनिश्चित परिणाम का अर्थ यह नहीं है कि संरचना पूरी तरह सुरक्षित है।"
        ),
    },
    "no_reliable_crack_detected": {
        "label_en": "No reliable crack detected",
        "label_hi": "कोई विश्वसनीय दरार नहीं मिली",
        "guidance_en": (
            "No coherent concrete crack pattern was reliably isolated (surface "
            "appears uncracked, or detected edges resemble repetitive texture/noise). "
            "Primary measurements are withheld; diagnostic overlays remain available "
            "for engineering review."
        ),
        "guidance_hi": (
            "कोई स्पष्ट कंक्रीट दरार विश्वसनीय रूप से अलग नहीं की जा सकी (सतह बिना दरार की हो सकती है "
            "या किनारे दोहराव वाली बनावट/शोर जैसे हैं)। मुख्य माप छिपाए गए हैं; "
            "इंजीनियर मोड में डायग्नोस्टिक ओवरले उपलब्ध हैं।"
        ),
        "safety_notice_en": (
            "Absence of an automated crack detection does NOT prove structural safety."
        ),
        "safety_notice_hi": (
            "ऑटोमेटिक जांच में दरार न मिलना संरचना की सुरक्षा का प्रमाण नहीं है।"
        ),
    },
    "unsuitable_input": {
        "label_en": "Unsuitable input",
        "label_hi": "अनुपयुक्त इनपुट छवि",
        "guidance_en": (
            "This photograph does not appear suitable for close-up concrete crack "
            "inspection (e.g., human face/scene clutter, blank frame, severe blur, or "
            "extreme exposure). Please capture a close-up photograph of the concrete surface."
        ),
        "guidance_hi": (
            "यह फ़ोटो नज़दीकी कंक्रीट दरार निरीक्षण के लिए उपयुक्त नहीं दिखती "
            "(जैसे मानव चेहरा/अन्य वस्तुएं, खाली फ़्रेम, अत्यधिक धुंधलापन या खराब रोशनी)। "
            "कृपया कंक्रीट सतह की स्पष्ट नज़दीकी फ़ोटो लें।"
        ),
        "safety_notice_en": (
            "Unsuitable image input prevents screening and does NOT indicate structural safety."
        ),
        "safety_notice_hi": (
            "अनुपयुक्त छवि के कारण जांच संभव नहीं है; यह सुरक्षा का संकेत नहीं है।"
        ),
    },
}


def assess_input_suitability(
    image_bgr: np.ndarray,
    gray: np.ndarray,
) -> Dict[str, Any]:
    """Run fast pre-segmentation input suitability checks before profile routing.

    Checks image quality, prominent human faces (Haar cascade), and coarse
    scene/color heterogeneity so clearly non-concrete scenes skip segmentation.
    """
    h, w = gray.shape[:2]
    gray_f = gray.astype(np.float32)
    mean_intensity = float(np.mean(gray_f))
    gray_std = float(np.std(gray_f))

    long_edge = max(h, w)
    if long_edge > 420:
        scale = 420.0 / float(long_edge)
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small_gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        small_bgr = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small_gray = gray
        small_bgr = image_bgr

    lap_var = float(cv2.Laplacian(small_gray, cv2.CV_32F).var())
    flags: List[str] = []

    # 1. Basic quality gate (blank / extreme exposure / severe blur)
    if (
        gray_std < 4.5
        or mean_intensity < 12.0
        or mean_intensity > 248.0
        or (lap_var < 8.0 and gray_std < 16.0)
    ):
        flags.append("unsuitable_image_quality")
        return {
            "is_suitable": False,
            "uncertain_surface": False,
            "flags": flags,
            "diagnostics": {
                "mean_intensity": round(mean_intensity, 2),
                "gray_std": round(gray_std, 2),
                "laplacian_var": round(lap_var, 2),
            },
            "reliability": _build_output(
                "unsuitable_input",
                flags,
                {
                    "mean_intensity": round(mean_intensity, 2),
                    "gray_std": round(gray_std, 2),
                    "laplacian_var": round(lap_var, 2),
                },
            ),
        }

    # 2. Prominent human face check (local Haar cascades, no biometric storage)
    has_face, face_count = _detect_prominent_human_face(small_bgr, small_gray)
    if has_face:
        flags.append("prominent_face_detected")
        diag = {
            "mean_intensity": round(mean_intensity, 2),
            "gray_std": round(gray_std, 2),
            "laplacian_var": round(lap_var, 2),
            "detected_face_count": face_count,
        }
        return {
            "is_suitable": False,
            "uncertain_surface": False,
            "flags": flags,
            "diagnostics": diag,
            "reliability": _build_output("unsuitable_input", flags, diag),
        }

    # 3. Coarse multi-object color & scene heterogeneity across a 4x4 grid
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    p90_sat = float(np.percentile(hsv[:, :, 1], 90))
    std_a_lab = float(np.std(lab[:, :, 1].astype(np.float32)))
    std_b_lab = float(np.std(lab[:, :, 2].astype(np.float32)))
    chroma_spread = std_a_lab + std_b_lab

    sh_s, sw_s = small_gray.shape[:2]
    bh, bw = max(4, sh_s // 4), max(4, sw_s // 4)
    block_lums: List[float] = []
    block_as: List[float] = []
    block_bs: List[float] = []
    for r in range(4):
        for c in range(4):
            y0, y1 = r * bh, min(sh_s, (r + 1) * bh)
            x0, x1 = c * bw, min(sw_s, (c + 1) * bw)
            block_lums.append(float(np.mean(small_gray[y0:y1, x0:x1])))
            block_as.append(float(np.mean(lab[y0:y1, x0:x1, 1])))
            block_bs.append(float(np.mean(lab[y0:y1, x0:x1, 2])))
    block_lum_std = float(np.std(block_lums))
    block_chroma_std = float(np.std(block_as) + np.std(block_bs))

    diag = {
        "mean_intensity": round(mean_intensity, 2),
        "gray_std": round(gray_std, 2),
        "laplacian_var": round(lap_var, 2),
        "mean_saturation": round(mean_sat, 2),
        "p90_saturation": round(p90_sat, 2),
        "chroma_spread": round(chroma_spread, 2),
        "block_lum_std": round(block_lum_std, 2),
        "block_chroma_std": round(block_chroma_std, 2),
    }

    # Strongly heterogeneous multi-color scene (e.g., indoor room, clothing, furniture)
    if chroma_spread > 16.0 and p90_sat > 85.0 and block_chroma_std > 7.5:
        flags.append("heterogeneous_non_concrete_scene")
        return {
            "is_suitable": False,
            "uncertain_surface": True,
            "flags": flags,
            "diagnostics": diag,
            "reliability": _build_output("unsuitable_input", flags, diag),
        }

    uncertain_surface = False
    if (chroma_spread > 11.0 and block_lum_std > 35.0) or (mean_sat > 55.0 and block_chroma_std > 6.0):
        uncertain_surface = True
        flags.append("uncertain_surface_suitability")

    return {
        "is_suitable": True,
        "uncertain_surface": uncertain_surface,
        "flags": flags,
        "diagnostics": diag,
        "reliability": None,
    }


def assess_detection_reliability(
    image_bgr: np.ndarray,
    gray: np.ndarray,
    final_mask: np.ndarray,
    components: List[Dict[str, Any]],
    meas_results: Dict[str, Any],
    suitability: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run conservative offline reliability and false-positive screening."""
    if suitability is None:
        suitability = assess_input_suitability(image_bgr, gray)

    if not suitability.get("is_suitable", True) and suitability.get("reliability") is not None:
        return suitability["reliability"]

    h, w = gray.shape[:2]
    total_pixels = max(1, h * w)
    gray_f = gray.astype(np.float32)

    mean_intensity = float(np.mean(gray_f))
    gray_std = float(np.std(gray_f))

    long_edge = max(h, w)
    if long_edge > 320:
        scale = 320.0 / float(long_edge)
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small_gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        small_bgr = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small_gray = gray
        small_bgr = image_bgr

    lap_var = float(cv2.Laplacian(small_gray, cv2.CV_32F).var())
    flags: List[str] = list(suitability.get("flags") or [])

    mask_bin = (final_mask > 0).astype(np.uint8)
    crack_pixels = int(np.count_nonzero(mask_bin))
    comp_count = len(components)
    lengths = [float(c.get("length_px") or 0.0) for c in components]
    max_comp_len = max(lengths) if lengths else 0.0
    total_len = float(meas_results.get("total_length_px") or sum(lengths))

    # Zero / trivial detection
    if crack_pixels == 0 or comp_count == 0 or max_comp_len < 8.0:
        flags.append("no_coherent_crack_component")
        return _build_output(
            "no_reliable_crack_detected",
            flags,
            {
                "crack_pixels": crack_pixels,
                "component_count": comp_count,
                "max_component_length_px": round(max_comp_len, 2),
            },
        )

    # Local dark contrast drop around detected mask
    k3 = np.ones((3, 3), np.uint8)
    k9 = np.ones((9, 9), np.uint8)
    ring = cv2.dilate(mask_bin, k9, iterations=1) - cv2.dilate(mask_bin, k3, iterations=1)
    crack_mean = float(np.mean(gray_f[mask_bin > 0]))
    if np.any(ring > 0):
        ring_mean = float(np.mean(gray_f[ring > 0]))
        local_contrast_drop = ring_mean - crack_mean
    else:
        local_contrast_drop = mean_intensity - crack_mean

    if local_contrast_drop < 8.0:
        flags.append("low_local_contrast")

    # Fragmentation & continuity geometry
    top1_len_frac = (max_comp_len / total_len) if total_len > 1e-6 else 0.0
    median_comp_len = float(np.median(lengths)) if lengths else 0.0

    ys, xs = np.where(mask_bin > 0)
    bbox_spread = (
        float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / float(total_pixels)
        if len(xs) > 0
        else 0.0
    )

    high_fragmentation = (
        comp_count >= 25
        and top1_len_frac < 0.14
        and median_comp_len < 48.0
    )
    moderate_fragmentation = (
        comp_count >= 15
        and top1_len_frac < 0.22
        and median_comp_len < 55.0
    )
    if high_fragmentation:
        flags.append("high_fragmentation")
    elif moderate_fragmentation:
        flags.append("moderate_fragmentation")

    # Repetitive parallel / grid texture check (wood grain, fabric weave, tiles)
    repetitive_linear_texture = False
    if comp_count >= 12 and bbox_spread >= 0.35:
        angles: List[float] = []
        for comp in components[:80]:
            bx, by, bw, bh = comp.get("bbox") or (0, 0, 0, 0)
            if bw >= 3 or bh >= 3:
                angles.append(float(np.degrees(np.arctan2(bh, max(bw, 1)))))
        if len(angles) >= 10:
            ang_arr = np.array(angles, dtype=np.float32)
            med_ang = float(np.median(ang_arr))
            diff = np.abs(ang_arr - med_ang)
            aligned = float(np.mean((diff <= 20.0) | (np.abs(diff - 90.0) <= 20.0)))
            if aligned >= 0.65 and top1_len_frac < 0.18:
                repetitive_linear_texture = True
                flags.append("repetitive_linear_texture")

    # Orthogonal regular grid / tile-joint pattern check
    # Require continuous axis-spanning lines (>=45% coverage) with periodic spacing
    regular_grid_pattern = False
    if bbox_spread >= 0.55 and total_len >= max(h, w) * 2.5:
        row_frac = np.mean(mask_bin, axis=1)
        col_frac = np.mean(mask_bin, axis=0)

        def _periodic_grid_bands(frac: np.ndarray, thresh: float = 0.45) -> bool:
            active = frac >= thresh
            padded = np.concatenate(([False], active, [False]))
            starts = np.where(~padded[:-1] & padded[1:])[0]
            ends = np.where(padded[:-1] & ~padded[1:])[0]
            if len(starts) < 3:
                return False
            widths = ends - starts
            if float(np.median(widths)) > max(14.0, 0.03 * len(frac)):
                return False
            centers = (starts + ends) * 0.5
            spacings = np.diff(centers)
            mean_sp = float(np.mean(spacings))
            if mean_sp <= 1e-6:
                return False
            cv_sp = float(np.std(spacings)) / mean_sp
            return cv_sp <= 0.35

        if _periodic_grid_bands(row_frac) and _periodic_grid_bands(col_frac):
            regular_grid_pattern = True
            flags.append("regular_grid_pattern")

    # Advisory chromatic / non-mineral surface cue (wood / warm fabric)
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    mean_b_lab = float(np.mean(lab[:, :, 2]))
    non_mineral_surface_cue = mean_sat > 42.0 and mean_b_lab > 138.0
    if non_mineral_surface_cue:
        flags.append("non_mineral_surface_cue")

    # Bright-core parallel shadow cue (e.g., white cable casting side shadows)
    bright_core_shadow_cue = False
    if 2 <= comp_count <= 20:
        bright_ratio = float(np.mean(small_gray > min(245.0, mean_intensity + 38.0)))
        if 0.015 <= bright_ratio <= 0.25 and local_contrast_drop < 24.0 and high_fragmentation:
            bright_core_shadow_cue = True
            flags.append("bright_core_shadow_cue")

    # Conservative decision rules (never reject hairline cracks by low coverage alone)
    if (
        regular_grid_pattern
        or (high_fragmentation and (local_contrast_drop < 22.0 or repetitive_linear_texture or non_mineral_surface_cue))
        or (repetitive_linear_texture and non_mineral_surface_cue)
        or (local_contrast_drop < 4.0 and top1_len_frac < 0.25)
    ):
        state = "no_reliable_crack_detected"
    elif (
        suitability.get("uncertain_surface", False)
        or "low_local_contrast" in flags
        or moderate_fragmentation
        or repetitive_linear_texture
        or non_mineral_surface_cue
        or bright_core_shadow_cue
    ):
        state = "uncertain_detection"
    else:
        state = "crack_like_detected"

    return _build_output(
        state,
        flags,
        {
            "mean_intensity": round(mean_intensity, 2),
            "gray_std": round(gray_std, 2),
            "laplacian_var": round(lap_var, 2),
            "component_count": comp_count,
            "max_component_length_px": round(max_comp_len, 2),
            "top1_length_fraction": round(top1_len_frac, 3),
            "median_component_length_px": round(median_comp_len, 2),
            "bbox_spread_ratio": round(bbox_spread, 3),
            "local_contrast_drop": round(local_contrast_drop, 2),
            "mean_saturation": round(mean_sat, 2),
        },
    )


def _build_output(
    state: str,
    flags: List[str],
    diagnostics: Dict[str, Any],
) -> Dict[str, Any]:
    msg = _MESSAGES[state]
    suppress = state in ("uncertain_detection", "no_reliable_crack_detected", "unsuitable_input")
    return {
        "status": state,
        "label_en": msg["label_en"],
        "label_hi": msg["label_hi"],
        "guidance_en": msg["guidance_en"],
        "guidance_hi": msg["guidance_hi"],
        "safety_notice_en": msg["safety_notice_en"],
        "safety_notice_hi": msg["safety_notice_hi"],
        "measurements_suppressed_in_primary_view": suppress,
        "flags": flags,
        "diagnostics": diagnostics,
    }
