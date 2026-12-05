"""Step 5: Convert pixel measurements to millimetres.

The calibration scale is defined as millimetres per pixel. It can be supplied
directly or calculated from a known reference length measured in the image.
"""

from copy import deepcopy

import cv2
import numpy as np


def calculate_mm_per_pixel(reference_length_mm: float,
                           reference_length_px: float) -> float:
    """Calculate a physical scale from a reference object in an image."""
    if reference_length_mm <= 0:
        raise ValueError("reference_length_mm must be greater than zero")
    if reference_length_px <= 0:
        raise ValueError("reference_length_px must be greater than zero")
    return float(reference_length_mm) / float(reference_length_px)


def calibrate_measurements(measurements: dict,
                            mm_per_pixel: float) -> dict:
    """Add millimetre measurements while preserving the original pixel values."""
    if mm_per_pixel <= 0:
        raise ValueError("mm_per_pixel must be greater than zero")

    calibrated = deepcopy(measurements)
    pixel_fields = (
        'max_width_px',
        'mean_width_px',
        'median_width_px',
        'std_width_px',
        'total_length_px',
    )
    for field in pixel_fields:
        if field in calibrated:
            calibrated[field.replace('_px', '_mm')] = float(calibrated[field]) * mm_per_pixel

    calibrated['calibration'] = {
        'mm_per_pixel': float(mm_per_pixel),
        'pixels_per_mm': 1.0 / float(mm_per_pixel),
        'is_calibrated': True,
    }

    calibrated['components'] = [
        {
            **component,
            'length_mm': float(component['length_px']) * mm_per_pixel,
        }
        for component in calibrated.get('components', [])
    ]
    return calibrated


def _get_aruco_dictionary(dictionary_name: str):
    """Resolve an OpenCV predefined ArUco dictionary by name."""
    if not hasattr(cv2, 'aruco'):
        raise RuntimeError("OpenCV ArUco support is unavailable; install opencv-contrib-python")
    dictionary_id = getattr(cv2.aruco, dictionary_name, None)
    if dictionary_id is None:
        raise ValueError(f"Unknown ArUco dictionary: {dictionary_name}")
    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def _marker_side_lengths(corners: np.ndarray) -> np.ndarray:
    """Return the four detected marker side lengths in pixels."""
    return np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)


def assess_marker_geometry(corners: np.ndarray) -> dict:
    """Assess ArUco marker geometry quality for perspective distortion and degeneracy."""
    side_lengths_px = _marker_side_lengths(corners)
    mean_side = float(np.mean(side_lengths_px))
    min_side = float(np.min(side_lengths_px))
    std_side = float(np.std(side_lengths_px))
    side_cv = std_side / mean_side if mean_side > 1e-6 else 1.0

    # Opposite side ratios: (top vs bottom) and (right vs left)
    r_tb = max(side_lengths_px[0], side_lengths_px[2]) / max(1e-6, min(side_lengths_px[0], side_lengths_px[2]))
    r_rl = max(side_lengths_px[1], side_lengths_px[3]) / max(1e-6, min(side_lengths_px[1], side_lengths_px[3]))
    opposite_ratio = float(max(r_tb, r_rl))

    warnings = []
    if min_side < 8.0 or side_cv > 0.35 or opposite_ratio > 2.5:
        quality = "poor"
        warnings.append(
            f"Degenerate or severely distorted ArUco geometry (min_side={min_side:.1f}px, "
            f"cv={side_cv:.2f}, opposite_ratio={opposite_ratio:.2f}); metric measurements may be unreliable."
        )
    elif side_cv > 0.04 or opposite_ratio > 1.10:
        quality = "moderate_tilt"
        warnings.append(
            f"Perspective tilt detected on ArUco marker (cv={side_cv:.2f}, "
            f"opposite_ratio={opposite_ratio:.2f}); coplanar homography rectification recommended."
        )
    else:
        quality = "good"

    return {
        'side_lengths_px': side_lengths_px,
        'min_side_px': min_side,
        'side_cv': float(side_cv),
        'opposite_ratio': opposite_ratio,
        'calibration_quality': quality,
        'warnings': warnings,
    }


def rectify_coplanar_image(
    image: np.ndarray,
    marker_corners: np.ndarray,
    marker_size_mm: float,
    max_output_edge: int = 2048,
) -> dict:
    """Apply planar homography rectification to the entire coplanar image using the ArUco marker."""
    geom = assess_marker_geometry(marker_corners)
    if geom['calibration_quality'] == 'poor':
        return {
            'applied': False,
            'rectified_image': None,
            'mm_per_pixel': None,
            'homography': None,
            'warnings': list(geom['warnings']),
        }

    mean_side_px = float(np.mean(geom['side_lengths_px']))
    target_px_per_mm = float(np.clip(mean_side_px / float(marker_size_mm), 0.25, 50.0))
    marker_out_px = float(marker_size_mm) * target_px_per_mm

    dst_marker = np.array([
        [0.0, 0.0],
        [marker_out_px, 0.0],
        [marker_out_px, marker_out_px],
        [0.0, marker_out_px],
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(marker_corners.astype(np.float32), dst_marker)
    h_in, w_in = image.shape[:2]
    img_corners = np.array(
        [[[0.0, 0.0]], [[w_in - 1.0, 0.0]], [[w_in - 1.0, h_in - 1.0]], [[0.0, h_in - 1.0]]],
        dtype=np.float32,
    )
    warped_corners = cv2.perspectiveTransform(img_corners, H).reshape(-1, 2)
    if not np.all(np.isfinite(warped_corners)):
        return {
            'applied': False,
            'rectified_image': None,
            'mm_per_pixel': None,
            'homography': None,
            'warnings': ['Planar homography produced non-finite bounds; skipping rectification.'],
        }

    min_xy = np.min(warped_corners, axis=0)
    max_xy = np.max(warped_corners, axis=0)
    raw_w = float(max_xy[0] - min_xy[0])
    raw_h = float(max_xy[1] - min_xy[1])
    if raw_w < 16.0 or raw_h < 16.0 or raw_w > max_output_edge * 4 or raw_h > max_output_edge * 4:
        return {
            'applied': False,
            'rectified_image': None,
            'mm_per_pixel': None,
            'homography': None,
            'warnings': [
                f'Perspective extrapolation bounds ({raw_w:.0f}x{raw_h:.0f}) exceed safe limits; '
                'skipping planar rectification.'
            ],
        }

    scale_adj = 1.0
    if max(raw_w, raw_h) > max_output_edge:
        scale_adj = float(max_output_edge) / max(raw_w, raw_h)

    out_w = max(16, int(round(raw_w * scale_adj)))
    out_h = max(16, int(round(raw_h * scale_adj)))

    # Translate so min_xy maps to (0, 0) and scale if clamped
    T = np.array([
        [scale_adj, 0.0, -min_xy[0] * scale_adj],
        [0.0, scale_adj, -min_xy[1] * scale_adj],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    H_full = T @ H
    effective_px_per_mm = target_px_per_mm * scale_adj
    rectified_mm_per_pixel = 1.0 / effective_px_per_mm

    border_val = (210, 210, 210) if image.ndim == 3 else 210
    warped = cv2.warpPerspective(
        image, H_full, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    src_valid = np.full((h_in, w_in), 255, dtype=np.uint8)
    valid_mask = cv2.warpPerspective(
        src_valid, H_full, (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_mask = cv2.erode(valid_mask, np.ones((11, 11), np.uint8), iterations=1)
    rectified_marker_corners = cv2.perspectiveTransform(
        marker_corners.astype(np.float32).reshape(1, 4, 2), H_full
    ).reshape(4, 2)
    return {
        'applied': True,
        'rectified_image': warped,
        'mm_per_pixel': float(rectified_mm_per_pixel),
        'homography': H_full,
        'rectified_marker_corners': rectified_marker_corners,
        'valid_mask': valid_mask,
        'warnings': list(geom['warnings']),
    }


def rectify_aruco_marker(image: np.ndarray,
                         corners: np.ndarray,
                         output_size: int = 600) -> np.ndarray:
    """Perspective-correct a detected marker into a square image."""
    destination = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1],
    ], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    return cv2.warpPerspective(image, homography, (output_size, output_size))


def detect_aruco_calibration(image: np.ndarray,
                             marker_size_mm: float,
                             dictionary_name: str = 'DICT_4X4_50') -> dict:
    """Detect one ArUco marker and calculate its physical image scale.

    The marker's physical side length must be supplied by the caller. No scale
    is returned when detection fails.
    """
    if marker_size_mm <= 0:
        raise ValueError("marker_size_mm must be greater than zero")

    dictionary = _get_aruco_dictionary(dictionary_name)
    parameters = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, 'ArucoDetector'):
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        corners, ids, _ = detector.detectMarkers(image)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(image, dictionary, parameters=parameters)

    if ids is None or not corners:
        return {
            'is_calibrated': False,
            'status': 'marker_not_detected',
            'mm_per_pixel': None,
            'marker_id': None,
            'marker_corners': None,
            'rectified_marker': None,
        }

    marker_corners = np.asarray(corners[0], dtype=np.float32).reshape(4, 2)
    geom = assess_marker_geometry(marker_corners)
    side_lengths_px = geom['side_lengths_px']
    marker_width_px = float(np.mean(side_lengths_px))
    mm_per_pixel = calculate_mm_per_pixel(marker_size_mm, marker_width_px)

    return {
        'is_calibrated': True,
        'status': 'calibrated',
        'mm_per_pixel': mm_per_pixel,
        'marker_id': int(ids[0][0]),
        'marker_corners': marker_corners,
        'side_lengths_px': side_lengths_px,
        'marker_width_px': marker_width_px,
        'marker_size_mm': float(marker_size_mm),
        'dictionary': dictionary_name,
        'calibration_quality': geom['calibration_quality'],
        'side_cv': geom['side_cv'],
        'opposite_ratio': geom['opposite_ratio'],
        'warnings': geom['warnings'],
        'rectified_marker': rectify_aruco_marker(image, marker_corners),
    }


def get_calibration_scale(mm_per_pixel: float = None,
                          reference_length_mm: float = None,
                          reference_length_px: float = None) -> float:
    """Resolve direct or reference-based calibration CLI inputs."""
    if mm_per_pixel is not None:
        if reference_length_mm is not None or reference_length_px is not None:
            raise ValueError("Use either --mm-per-pixel or both reference lengths, not both")
        if mm_per_pixel <= 0:
            raise ValueError("mm_per_pixel must be greater than zero")
        return float(mm_per_pixel)

    if (reference_length_mm is None) != (reference_length_px is None):
        raise ValueError("Both reference length values are required for calibration")
    if reference_length_mm is None:
        return None
    return calculate_mm_per_pixel(reference_length_mm, reference_length_px)
