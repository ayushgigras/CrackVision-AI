"""CrackGauge FastAPI web server.

Endpoints
---------
GET  /api/health      — Liveness probe; returns server version and capabilities.
POST /api/analyze     — Upload one image, receive full crack-measurement results.

Start the server
----------------
    pip install -r requirements.txt       # installs fastapi + uvicorn
    uvicorn src.api:app --reload --port 8000

Or from the project root:
    python -m uvicorn src.api:app --reload --port 8000

Sample cURL request
-------------------
    curl -X POST http://localhost:8000/api/analyze \\
         -F "file=@data/sample_images/crack_synthetic_01.jpg" \\
         -F "segmentation_profile=baseline"
"""

from __future__ import annotations

import base64
import io
import logging
import os
import platform
import socket
import sys
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, Optional

import cv2
import numpy as np

# Ensure project root is on sys.path so ``src.*`` imports resolve when uvicorn
# is launched from inside or outside the project directory.
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from src import __version__
from src.auth import (
    SESSION_COOKIE_NAME,
    compute_session_expiry,
    generate_csrf_token,
    generate_session_token,
    hash_password,
    hash_session_token,
    is_timestamp_expired,
    login_rate_limiter,
    validate_username,
    verify_csrf_token,
    verify_password,
)
from src.db import (
    _validate_id,
    create_session,
    create_user,
    delete_analysis,
    get_analysis,
    get_session_by_token_hash,
    get_user_by_username,
    list_analyses,
    revoke_session,
    save_analysis,
    update_user_last_login,
)
from src.pipeline_service import (
    PipelineConfig,
    _DEFAULT_MAX_PROCESSING_EDGE,
    _MAX_INPUT_DIMENSION,
    _MAX_INPUT_PIXELS,
    _SUPPORTED_ARUCO_DICTS,
    _SUPPORTED_BIN_METHODS,
    _SUPPORTED_EXPOSURES,
    _SUPPORTED_PROFILE_INPUTS,
    _SUPPORTED_PROFILES,
    analyze_image_array,
)
from src.report import (
    generate_analysis_csv,
    generate_history_csv,
    generate_pdf_report,
)
from src.segmentation import SEGMENTATION_PROFILES

logger = logging.getLogger("crackvision.api")

# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CrackGauge API",
    description=(
        "Computer Vision crack-measurement pipeline exposed as a REST API.\n\n"
        "Upload a concrete-surface image and receive crack width, length, "
        "orientation and (optionally) physical calibration in millimetres."
    ),
    version=__version__,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

def _get_cors_origins() -> list[str]:
    """Return allowed CORS origins from env vars, defaulting to ['*'] for local dev."""
    raw = os.getenv("CRACKGAUGE_CORS_ORIGINS") or os.getenv("ALLOWED_ORIGINS") or ""
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins if origins else ["*"]


_CORS_ORIGINS = _get_cors_origins()
_HAS_EXPLICIT_CORS = _CORS_ORIGINS != ["*"]

# CORS: configurable via CRACKGAUGE_CORS_ORIGINS (or ALLOWED_ORIGINS); defaults to
# wildcard during local development. Same-origin Vite/Nginx proxy is recommended
# so HttpOnly session cookies work cleanly over local LAN HTTP.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=_HAS_EXPLICIT_CORS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)

_ALLOWED_VISUAL_KEYS = frozenset((
    "original",
    "crack_mask",
    "overlay",
    "width_heatmap",
    "length_map",
    "orientation_map",
    "rectified_marker",
))


_PREVIEW_CACHE: OrderedDict[tuple[str, str, str], tuple[bytes, str]] = OrderedDict()
_PREVIEW_CACHE_MAX_ITEMS = 64
_PREVIEW_CACHE_LOCK = threading.Lock()


def _encode_preview_bytes(raw_bytes: bytes, max_edge: int = 960) -> tuple[bytes, str]:
    """Transcode lossless PNG bytes to a lightweight WebP (or JPEG) preview."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return raw_bytes, "image/png"
    h, w = img.shape[:2]
    if max(h, w) > max_edge:
        scale = float(max_edge) / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".webp", img, [int(cv2.IMWRITE_WEBP_QUALITY), 80])
    if ok:
        return buf.tobytes(), "image/webp"
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if ok:
        return buf.tobytes(), "image/jpeg"
    return raw_bytes, "image/png"


def _strip_visuals_to_urls(payload: Dict[str, Any], analysis_id: str) -> Dict[str, Any]:
    """Replace inline Base64 data URLs with authenticated binary visual URLs."""
    vis = payload.get("visuals")
    if not isinstance(vis, dict):
        return payload
    out = dict(payload)
    out["visuals"] = {
        k: (f"/api/history/{analysis_id}/visual/{k}" if v else None)
        for k, v in vis.items()
    }
    return out

# ---------------------------------------------------------------------------
# Validation constants
# ---------------------------------------------------------------------------

_MAX_UPLOAD_BYTES = 20 * 1024 * 1024   # 20 MB
_ALLOWED_CONTENT_TYPES = frozenset(
    ("image/jpeg", "image/png", "image/bmp", "image/webp")
)
_ALLOWED_EXTENSIONS = frozenset(
    (".jpg", ".jpeg", ".png", ".bmp", ".webp")
)
_MIN_IMAGE_EDGE = 16    # px  — matches pipeline_service lower bound
_MAX_IMAGE_EDGE = 8000  # px  — practical sanity cap for web uploads
_HTTP_422_STATUS = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


def _validate_client_id(x_client_id: Optional[str]) -> Optional[str]:
    """Validate optional X-Client-Id header, raising HTTP 400 if malformed."""
    if x_client_id is None:
        return None
    cleaned = x_client_id.strip()
    if not cleaned:
        return None
    try:
        _validate_id(cleaned, "client_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_client_id", "message": str(exc)},
        ) from exc
    return cleaned


def _extract_raw_session_token(request: Request) -> Optional[str]:
    """Extract session token from HttpOnly cookie (or Bearer header)."""
    cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    auth_hdr = request.headers.get("authorization") or ""
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return None


def _get_optional_session(request: Request) -> Optional[Dict[str, Any]]:
    """Return active session+user dict if authenticated, else None."""
    raw_tok = _extract_raw_session_token(request)
    if not raw_tok:
        return None
    sess = get_session_by_token_hash(hash_session_token(raw_tok))
    if not sess:
        return None
    if sess.get("revoked") or is_timestamp_expired(sess.get("expires_at", "")):
        return None
    if not sess.get("user", {}).get("is_active", False):
        return None
    sess["_via_cookie"] = bool(request.cookies.get(SESSION_COOKIE_NAME))
    return sess


def _require_auth(request: Request) -> Dict[str, Any]:
    """FastAPI dependency requiring an active authenticated session."""
    sess = _get_optional_session(request)
    if not sess:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "authentication_required",
                "message": "Authentication required. Please log in to access your private records.",
            },
        )
    return sess


def _require_csrf(request: Request, session: Dict[str, Any]) -> None:
    """Enforce CSRF token header on cookie-authenticated state-changing requests."""
    if session.get("_via_cookie"):
        provided = request.headers.get("x-csrf-token")
        if not verify_csrf_token(session.get("csrf_token", ""), provided):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "csrf_invalid",
                    "message": "Missing or invalid CSRF token.",
                },
            )


def _set_session_cookie(response: Response, raw_token: str) -> None:
    """Attach the HttpOnly session cookie (Secure flag controlled by env)."""
    cookie_secure = os.getenv("CRACKGAUGE_COOKIE_SECURE", "0").strip() == "1"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=cookie_secure,
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    """Expire and clear the session cookie."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _decode_upload(file_bytes: bytes, filename: str) -> np.ndarray:
    """Decode raw upload bytes to a BGR NumPy array.

    Raises HTTPException(422) for corrupted or unreadable files.
    """
    buf = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=_HTTP_422_STATUS,
            detail={
                "error": "image_decode_failed",
                "message": (
                    f"The uploaded file '{filename}' could not be decoded as an image. "
                    "Ensure the file is a valid JPEG, PNG, BMP, or WebP image."
                ),
            },
        )
    return image


def _validate_upload(upload: UploadFile, raw_bytes: bytes) -> None:
    """Validate file size, extension, and reported content-type.

    Raises HTTPException(413) or HTTPException(415) on rejection.
    """
    # File size
    n_bytes = len(raw_bytes)
    if n_bytes == 0:
        raise HTTPException(
            status_code=_HTTP_422_STATUS,
            detail={"error": "empty_file", "message": "Uploaded file is empty."},
        )
    if n_bytes > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "error": "file_too_large",
                "message": (
                    f"File size {n_bytes / 1024 / 1024:.1f} MB exceeds the "
                    f"{_MAX_UPLOAD_BYTES // 1024 // 1024} MB limit."
                ),
            },
        )
    # Extension
    if upload.filename:
        ext = os.path.splitext(upload.filename)[-1].lower()
        if ext not in _ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail={
                    "error": "unsupported_extension",
                    "message": (
                        f"File extension '{ext}' is not supported. "
                        f"Allowed: {sorted(_ALLOWED_EXTENSIONS)}"
                    ),
                },
            )
    # Content-type header (advisory; we still try to decode regardless)
    if upload.content_type and upload.content_type not in _ALLOWED_CONTENT_TYPES:
        logger.warning(
            "Upload '%s' has unexpected content-type '%s'; "
            "proceeding with pixel-level decode.",
            upload.filename,
            upload.content_type,
        )


def _validate_image_dimensions(image: np.ndarray) -> None:
    """Raise HTTPException(422) if decoded image dimensions are out of range."""
    h, w = image.shape[:2]
    if h < _MIN_IMAGE_EDGE or w < _MIN_IMAGE_EDGE:
        raise HTTPException(
            status_code=_HTTP_422_STATUS,
            detail={
                "error": "image_too_small",
                "message": (
                    f"Decoded image ({w}×{h} px) is too small. "
                    f"Minimum supported size is {_MIN_IMAGE_EDGE}×{_MIN_IMAGE_EDGE} px."
                ),
            },
        )
    if h > _MAX_IMAGE_EDGE or w > _MAX_IMAGE_EDGE:
        raise HTTPException(
            status_code=_HTTP_422_STATUS,
            detail={
                "error": "image_too_large",
                "message": (
                    f"Decoded image ({w}×{h} px) exceeds the "
                    f"{_MAX_IMAGE_EDGE}×{_MAX_IMAGE_EDGE} px limit."
                ),
            },
        )


def _build_config(
    segmentation_profile: str,
    bin_method: str,
    fusion: str,
    min_area: int,
    gap_closing_ksize: int,
    gap_closing_iters: int,
    marker_size_mm: Optional[float],
    mm_per_pixel: Optional[float],
    reference_length_mm: Optional[float],
    reference_length_px: Optional[float],
    aruco_dictionary: str,
    exposure_condition: str = "humid_outdoor",
    allow_ml_override: bool = False,
) -> PipelineConfig:
    """Construct and validate a PipelineConfig; raise HTTPException(422) on error."""
    try:
        cfg = PipelineConfig(
            segmentation_profile=segmentation_profile,
            bin_method=bin_method,
            fusion=fusion,
            min_area=min_area,
            gap_closing_ksize=gap_closing_ksize,
            gap_closing_iters=gap_closing_iters,
            marker_size_mm=marker_size_mm,
            mm_per_pixel=mm_per_pixel,
            reference_length_mm=reference_length_mm,
            reference_length_px=reference_length_px,
            aruco_dictionary=aruco_dictionary,
            exposure_condition=exposure_condition,
            allow_ml_override=allow_ml_override,
            save_to_disk=False,
        )
        cfg.validate()
        return cfg
    except ValueError as exc:
        raise HTTPException(
            status_code=_HTTP_422_STATUS,
            detail={"error": "invalid_configuration", "message": str(exc)},
        ) from exc


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/api/health",
    summary="Health check",
    tags=["Utility"],
)
async def health() -> dict:
    """Return server liveness and capability information.

    This endpoint never calls the pipeline and never fails unless the
    server process itself is unhealthy.
    """
    try:
        aruco_available = hasattr(cv2, "aruco")
    except Exception:
        aruco_available = False

    return {
        "status": "healthy",
        "version": __version__,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "opencv_version": getattr(cv2, "__version__", "unknown"),
        "hostname": socket.gethostname(),
        "supported_segmentation_profiles": list(_SUPPORTED_PROFILES),
        "supported_profile_inputs": list(_SUPPORTED_PROFILE_INPUTS),
        "supports_auto_profile": True,
        "offline_auth_enabled": True,
        "supported_bin_methods": list(_SUPPORTED_BIN_METHODS),
        "supported_aruco_dictionaries": list(_SUPPORTED_ARUCO_DICTS),
        "supported_exposure_conditions": list(_SUPPORTED_EXPOSURES),
        "aruco_available": aruco_available,
        "max_upload_bytes": _MAX_UPLOAD_BYTES,
        "default_max_processing_edge": _DEFAULT_MAX_PROCESSING_EDGE,
        "max_input_pixels": _MAX_INPUT_PIXELS,
        "max_input_dimension": _MAX_INPUT_DIMENSION,
        "allowed_extensions": sorted(_ALLOWED_EXTENSIONS),
    }


# ---------------------------------------------------------------------------
# Offline Authentication & Session Endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/api/auth/register",
    summary="Register a new local user account",
    tags=["Auth"],
    status_code=status.HTTP_201_CREATED,
)
async def auth_register(
    payload: Annotated[Dict[str, Any], Body(...)],
    response: Response,
) -> dict:
    """Create a local user account with Argon2id password hashing and start a session."""
    raw_username = str(payload.get("username") or "")
    raw_password = str(payload.get("password") or "")
    raw_role = str(payload.get("role") or "operator").strip().lower()

    try:
        username = validate_username(raw_username)
        pw_hash = hash_password(raw_password)
    except ValueError as exc:
        raise HTTPException(
            status_code=_HTTP_422_STATUS,
            detail={"error": "invalid_credentials_format", "message": str(exc)},
        ) from exc

    if get_user_by_username(username) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "username_taken",
                "message": "An account with that username already exists.",
            },
        )

    user = create_user(username=username, password_hash=pw_hash, role=raw_role)
    raw_token, token_hash = generate_session_token()
    csrf_token = generate_csrf_token()
    expires_at = compute_session_expiry()
    create_session(
        token_hash=token_hash,
        user_id=user["id"],
        csrf_token=csrf_token,
        expires_at=expires_at,
    )
    _set_session_cookie(response, raw_token)
    return {
        "authenticated": True,
        "user": user,
        "csrf_token": csrf_token,
        "expires_at": expires_at,
    }


@app.post(
    "/api/auth/login",
    summary="Authenticate a local user",
    tags=["Auth"],
)
async def auth_login(
    payload: Annotated[Dict[str, Any], Body(...)],
    request: Request,
    response: Response,
) -> dict:
    """Verify username and password locally, enforce rate limits, and issue session cookie."""
    client_ip = request.client.host if request.client else "unknown"
    raw_username = str(payload.get("username") or "").strip()
    raw_password = str(payload.get("password") or "")

    allowed, retry_after = login_rate_limiter.check_allowed(client_ip, raw_username)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
            detail={
                "error": "rate_limited",
                "message": f"Too many failed login attempts. Try again in {retry_after} seconds.",
                "retry_after_seconds": retry_after,
            },
        )

    user_row = get_user_by_username(raw_username) if raw_username else None
    if (
        not user_row
        or not user_row.get("is_active", False)
        or not verify_password(raw_password, user_row.get("password_hash", ""))
    ):
        login_rate_limiter.record_failure(client_ip, raw_username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "invalid_credentials",
                "message": "Invalid username or password.",
            },
        )

    login_rate_limiter.reset_success(client_ip, raw_username)
    update_user_last_login(user_row["id"])

    raw_token, token_hash = generate_session_token()
    csrf_token = generate_csrf_token()
    expires_at = compute_session_expiry()
    create_session(
        token_hash=token_hash,
        user_id=user_row["id"],
        csrf_token=csrf_token,
        expires_at=expires_at,
    )
    _set_session_cookie(response, raw_token)
    public_user = {
        "id": user_row["id"],
        "username": user_row["username"],
        "role": user_row["role"],
        "created_at": user_row["created_at"],
    }
    return {
        "authenticated": True,
        "user": public_user,
        "csrf_token": csrf_token,
        "expires_at": expires_at,
    }


@app.post(
    "/api/auth/logout",
    summary="Log out current session",
    tags=["Auth"],
)
async def auth_logout(request: Request, response: Response) -> dict:
    """Revoke the current session in SQLite and clear the session cookie."""
    sess = _get_optional_session(request)
    if sess is not None:
        _require_csrf(request, sess)
        raw_tok = _extract_raw_session_token(request)
        if raw_tok:
            revoke_session(hash_session_token(raw_tok))
    _clear_session_cookie(response)
    return {"authenticated": False, "logged_out": True}


@app.get(
    "/api/auth/me",
    summary="Get current authenticated session info",
    tags=["Auth"],
)
async def auth_me(session: Dict[str, Any] = Depends(_require_auth)) -> dict:
    """Return the authenticated user's metadata and CSRF token."""
    return {
        "authenticated": True,
        "user": session["user"],
        "csrf_token": session["csrf_token"],
        "expires_at": session["expires_at"],
    }


@app.post(
    "/api/analyze",
    summary="Analyze a crack image",
    tags=["Analysis"],
    status_code=status.HTTP_200_OK,
)
async def analyze(
    request: Request,
    file: Annotated[UploadFile, File(description="Concrete surface image (JPEG/PNG/BMP/WebP, ≤20 MB)")],
    segmentation_profile: Annotated[
        str,
        Form(description=f"Segmentation profile. One of: {', '.join(_SUPPORTED_PROFILE_INPUTS)}"),
    ] = "baseline",
    bin_method: Annotated[
        str,
        Form(description="Ridge binarisation method: 'otsu' or 'cutoff'"),
    ] = "otsu",
    fusion: Annotated[
        str,
        Form(description="Mask fusion mode for baseline profile: 'frangi_primary', 'intersection', or 'union'"),
    ] = "frangi_primary",
    min_area: Annotated[
        int,
        Form(description="Minimum crack component area in pixels (default 80)", ge=1),
    ] = 80,
    gap_closing_ksize: Annotated[
        int,
        Form(description="Morphological closing kernel size for length measurement (0 = disabled, default 7)", ge=0),
    ] = 7,
    gap_closing_iters: Annotated[
        int,
        Form(description="Morphological closing iterations (default 1)", ge=1),
    ] = 1,
    marker_size_mm: Annotated[
        Optional[float],
        Form(description="Physical side-length of the ArUco marker in mm (enables auto ArUco calibration)"),
    ] = None,
    mm_per_pixel: Annotated[
        Optional[float],
        Form(description="Direct physical scale (mm per pixel). Mutually exclusive with marker_size_mm and reference_length_* pair"),
    ] = None,
    reference_length_mm: Annotated[
        Optional[float],
        Form(description="Physical length of a reference object (mm). Must be paired with reference_length_px"),
    ] = None,
    reference_length_px: Annotated[
        Optional[float],
        Form(description="Pixel length of the same reference object. Must be paired with reference_length_mm"),
    ] = None,
    aruco_dictionary: Annotated[
        str,
        Form(description=f"ArUco dictionary name. One of: {', '.join(_SUPPORTED_ARUCO_DICTS)}"),
    ] = "DICT_4X4_50",
    x_client_id: Annotated[
        Optional[str],
        Header(description="Optional client / operator identifier for history ownership"),
    ] = None,
    exposure_condition: Annotated[
        str,
        Form(description=f"Environmental exposure condition. One of: {', '.join(_SUPPORTED_EXPOSURES)}"),
    ] = "humid_outdoor",
    include_visuals: Annotated[
        bool,
        Form(description="Include inline Base64 PNG visualizations in JSON (set false for lazy binary URLs)"),
    ] = True,
    allow_ml_override: Annotated[
        bool,
        Form(description="Engineer Mode diagnostic override: proceed with geometric inspection on ML non-concrete disagreement (retains hard face/quality checks)"),
    ] = False,
) -> JSONResponse:
    """Upload a concrete-surface image and receive crack measurements.

    **Processing steps**

    1. Preprocessing (grayscale → Gaussian blur → CLAHE → adaptive threshold → morphological cleanup)
    2. Segmentation (Frangi ridge filter → binarisation → component filtering → profile selection)
    3. Width measurement (skeletonisation + distance transform)
    4A. Length measurement (skeleton path traversal with optional gap-closing)
    4B. Orientation measurement (PCA on crack pixels)
    5. Calibration (ArUco marker or manual scale → mm conversion)
    6. Persistence (Save analysis metadata and results to SQLite history)

    **Response**

    All image artifacts are returned as `data:image/png;base64,…` URLs ready
    for assignment to React `<img src>` attributes.  Pixel measurements are
    always present; millimetre measurements are only present when calibration
    succeeds.  Never returns NumPy arrays or internal filesystem paths.

    **Calibration rules**

    Specify at most **one** of:
    - `marker_size_mm`  → automatic ArUco detection
    - `mm_per_pixel`    → direct scale
    - `reference_length_mm` + `reference_length_px`  → reference-object scale

    Specifying more than one source is rejected with HTTP 422.
    """
    # 0. Check optional authenticated session (enforce CSRF if cookie-authenticated)
    session = _get_optional_session(request)
    if session is not None:
        _require_csrf(request, session)

    # Validate optional client ID header before doing work
    validated_client_id = _validate_client_id(x_client_id)

    # 1. Read upload bytes
    try:
        raw_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "read_failed", "message": "Could not read uploaded file."},
        ) from exc

    # 2. Validate upload metadata + byte size
    _validate_upload(file, raw_bytes)

    # 3. Validate configuration before spending compute on decoding
    config = _build_config(
        segmentation_profile=segmentation_profile,
        bin_method=bin_method,
        fusion=fusion,
        min_area=min_area,
        gap_closing_ksize=gap_closing_ksize,
        gap_closing_iters=gap_closing_iters,
        marker_size_mm=marker_size_mm,
        mm_per_pixel=mm_per_pixel,
        reference_length_mm=reference_length_mm,
        reference_length_px=reference_length_px,
        aruco_dictionary=aruco_dictionary,
        exposure_condition=exposure_condition,
        allow_ml_override=allow_ml_override,
    )

    # 4. Decode image (pure bytes → NumPy array; no disk I/O)
    image_name = os.path.splitext(file.filename or "upload")[0]
    image_bgr = _decode_upload(raw_bytes, file.filename or "upload")
    _validate_image_dimensions(image_bgr)

    # 5. Run CPU-bound pipeline in thread pool so async event loop stays free
    try:
        result = await run_in_threadpool(
            analyze_image_array,
            image_bgr,
            config,
            image_name=image_name,
        )
    except ValueError as exc:
        # Configuration / image errors raised inside the service
        raise HTTPException(
            status_code=_HTTP_422_STATUS,
            detail={"error": "pipeline_error", "message": str(exc)},
        ) from exc
    except Exception as exc:
        # Unexpected errors: log detail internally, return opaque 500
        logger.exception("Unexpected pipeline error for file '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "internal_error",
                "message": "An unexpected error occurred during analysis. "
                           "Please check server logs.",
            },
        ) from exc

    # 6. Assign persistent identity and save to SQLite history
    analysis_id = uuid.uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat()
    result["analysis_id"] = analysis_id
    result["timestamp"] = timestamp
    if not result.get("segmentation_profile"):
        result["segmentation_profile"] = segmentation_profile

    owner_user_id = session["user_id"] if session is not None else None
    saved_ok = False
    try:
        save_analysis(
            result,
            client_id=validated_client_id or (owner_user_id or "default"),
            user_id=owner_user_id,
        )
        saved_ok = True
    except Exception as exc:
        logger.warning("Could not persist analysis %s to SQLite: %s", analysis_id, exc)

    if not include_visuals and saved_ok:
        result = _strip_visuals_to_urls(result, analysis_id)

    return JSONResponse(content=result)


# ---------------------------------------------------------------------------
# History & Reporting Endpoints (Authenticated & Ownership-Scoped)
# ---------------------------------------------------------------------------

@app.get(
    "/api/history",
    summary="List analysis history",
    tags=["History"],
)
async def get_history(
    session: Dict[str, Any] = Depends(_require_auth),
    limit: Annotated[int, Query(description="Maximum records to return", ge=1, le=200)] = 50,
    offset: Annotated[int, Query(description="Number of records to skip", ge=0)] = 0,
    x_client_id: Annotated[Optional[str], Header()] = None,
) -> dict:
    """Return past analysis records owned by the authenticated user."""
    validated_client_id = _validate_client_id(x_client_id)
    try:
        items, total = list_analyses(
            client_id=validated_client_id,
            limit=limit,
            offset=offset,
            user_id=session["user_id"],
        )
        return {"analyses": items, "total": total, "limit": limit, "offset": offset}
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_client_id", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Failed to query analysis history: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "history_query_failed", "message": str(exc)},
        ) from exc


@app.get(
    "/api/history/export/csv",
    summary="Export all analysis history as CSV",
    tags=["Reporting"],
)
async def export_all_history_csv(
    session: Dict[str, Any] = Depends(_require_auth),
    x_client_id: Annotated[Optional[str], Header()] = None,
) -> Response:
    """Export summary metrics of all saved analyses owned by the authenticated user."""
    validated_client_id = _validate_client_id(x_client_id)
    try:
        items, _ = list_analyses(
            client_id=validated_client_id,
            limit=200,
            user_id=session["user_id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_client_id", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Failed to export history CSV: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "export_failed", "message": str(exc)},
        ) from exc
    csv_content = generate_history_csv(items)
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="crackgauge_history.csv"'},
    )


@app.get(
    "/api/history/{analysis_id}",
    summary="Get full analysis record by ID",
    tags=["History"],
)
async def get_history_item(
    analysis_id: str,
    session: Dict[str, Any] = Depends(_require_auth),
    x_client_id: Annotated[Optional[str], Header()] = None,
    include_visuals: bool = Query(default=True, description="Include inline Base64 visuals (false returns lazy binary URLs)"),
) -> dict:
    """Retrieve full analysis result owned by the authenticated user."""
    validated_client_id = _validate_client_id(x_client_id)
    try:
        record = get_analysis(
            analysis_id,
            client_id=validated_client_id,
            user_id=session["user_id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_id", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Failed to fetch analysis %s: %s", analysis_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "fetch_failed", "message": str(exc)},
        ) from exc

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "not_found", "message": f"Analysis '{analysis_id}' not found."},
        )
    if not include_visuals:
        return _strip_visuals_to_urls(record, analysis_id)
    return record


@app.get(
    "/api/history/{analysis_id}/visual/{visual_key}",
    summary="Get single binary visualization image for an owned analysis",
    tags=["History"],
)
async def get_history_visual(
    analysis_id: str,
    visual_key: str,
    session: Dict[str, Any] = Depends(_require_auth),
    x_client_id: Annotated[Optional[str], Header()] = None,
    variant: str = Query(default="full", pattern="^(full|preview)$", description="'full' for original lossless download, 'preview' for fast WebP/JPEG"),
) -> Response:
    """Serve a single stored visualization as binary image bytes for the authenticated owner."""
    if visual_key not in _ALLOWED_VISUAL_KEYS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_visual_key", "message": f"Unsupported visual key '{visual_key}'."},
        )
    use_preview = variant == "preview" and visual_key != "crack_mask"
    cache_key = (str(session["user_id"]), analysis_id, visual_key)
    if use_preview:
        with _PREVIEW_CACHE_LOCK:
            cached = _PREVIEW_CACHE.get(cache_key)
            if cached is not None:
                _PREVIEW_CACHE.move_to_end(cache_key)
                return Response(
                    content=cached[0],
                    media_type=cached[1],
                    headers={"Cache-Control": "private, max-age=3600"},
                )

    validated_client_id = _validate_client_id(x_client_id)
    try:
        record = get_analysis(
            analysis_id,
            client_id=validated_client_id,
            user_id=session["user_id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_id", "message": str(exc)},
        ) from exc

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "not_found", "message": f"Analysis '{analysis_id}' not found."},
        )
    data_url = (record.get("visuals") or {}).get(visual_key)
    if not data_url or "," not in str(data_url):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "visual_not_found", "message": f"Visual '{visual_key}' unavailable."},
        )
    header, b64_payload = str(data_url).split(",", 1)
    media_type = "image/jpeg" if "jpeg" in header or "jpg" in header else "image/png"
    raw_bytes = base64.b64decode(b64_payload)
    if use_preview:
        raw_bytes, media_type = await run_in_threadpool(_encode_preview_bytes, raw_bytes)
        with _PREVIEW_CACHE_LOCK:
            _PREVIEW_CACHE[cache_key] = (raw_bytes, media_type)
            _PREVIEW_CACHE.move_to_end(cache_key)
            while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX_ITEMS:
                _PREVIEW_CACHE.popitem(last=False)

    return Response(
        content=raw_bytes,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.delete(
    "/api/history/{analysis_id}",
    summary="Delete an analysis record",
    tags=["History"],
)
async def delete_history_item(
    analysis_id: str,
    request: Request,
    session: Dict[str, Any] = Depends(_require_auth),
    x_client_id: Annotated[Optional[str], Header()] = None,
) -> dict:
    """Safely delete an analysis record owned by the authenticated user."""
    _require_csrf(request, session)
    validated_client_id = _validate_client_id(x_client_id)
    try:
        deleted = delete_analysis(
            analysis_id,
            client_id=validated_client_id,
            user_id=session["user_id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_id", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Failed to delete analysis %s: %s", analysis_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "delete_failed", "message": str(exc)},
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "not_found", "message": f"Analysis '{analysis_id}' not found."},
        )
    return {"deleted": True, "analysis_id": analysis_id}


@app.get(
    "/api/history/{analysis_id}/pdf",
    summary="Download PDF report for an existing analysis",
    tags=["Reporting"],
)
async def download_history_pdf(
    analysis_id: str,
    session: Dict[str, Any] = Depends(_require_auth),
    report_mode: Annotated[str, Query(description="Report format: 'simple' or 'engineer'")] = "engineer",
    x_client_id: Annotated[Optional[str], Header()] = None,
) -> Response:
    """Generate and download a professional PDF inspection report (owner-scoped)."""
    validated_client_id = _validate_client_id(x_client_id)
    try:
        record = get_analysis(
            analysis_id,
            client_id=validated_client_id,
            user_id=session["user_id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_id", "message": str(exc)},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "fetch_failed", "message": str(exc)},
        ) from exc

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "not_found", "message": f"Analysis '{analysis_id}' not found."},
        )

    try:
        pdf_bytes = await run_in_threadpool(generate_pdf_report, record, report_mode)
    except Exception as exc:
        logger.exception("Failed to generate PDF for %s: %s", analysis_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "pdf_generation_failed", "message": str(exc)},
        ) from exc

    filename = f"crackgauge_report_{record.get('image_name', analysis_id)}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post(
    "/api/report/pdf",
    summary="Generate PDF report from current analysis payload",
    tags=["Reporting"],
)
async def generate_pdf_from_payload(
    payload: Annotated[Dict[str, Any], Body(description="Full analysis JSON payload")],
    report_mode: Annotated[str, Query(description="Report format: 'simple' or 'engineer'")] = "engineer",
) -> Response:
    """Generate a PDF report directly from the current analysis payload."""
    try:
        pdf_bytes = await run_in_threadpool(generate_pdf_report, payload, report_mode)
    except Exception as exc:
        logger.exception("Failed to generate PDF from payload: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "pdf_generation_failed", "message": str(exc)},
        ) from exc

    safe_name = payload.get("image_name") or payload.get("analysis_id") or "scan"
    filename = f"crackgauge_report_{safe_name}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get(
    "/api/history/{analysis_id}/csv",
    summary="Download CSV for an analysis record",
    tags=["Reporting"],
)
async def download_history_csv(
    analysis_id: str,
    session: Dict[str, Any] = Depends(_require_auth),
    x_client_id: Annotated[Optional[str], Header()] = None,
) -> Response:
    """Export quantitative measurement values for an analysis as CSV (owner-scoped)."""
    validated_client_id = _validate_client_id(x_client_id)
    try:
        record = get_analysis(
            analysis_id,
            client_id=validated_client_id,
            user_id=session["user_id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_id", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Failed to fetch analysis %s for CSV: %s", analysis_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "fetch_failed", "message": str(exc)},
        ) from exc
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "not_found", "message": f"Analysis '{analysis_id}' not found."},
        )

    csv_content = generate_analysis_csv(record)
    filename = f"crackgauge_{record.get('image_name', analysis_id)}_measurements.csv"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


