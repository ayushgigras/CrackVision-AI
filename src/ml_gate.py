"""Offline MobileNetV3-Small ONNX 3-class input classifier using OpenCV DNN.

Loads ``models/mobilenetv3_3class.onnx`` and ``models/model_metadata.json``
once per process, verifies the ONNX SHA-256 hash against metadata, and runs
thread-safe CPU inference without network access or extra ML dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_MODEL_PATH = os.path.join(_PROJECT_ROOT, "models", "mobilenetv3_3class.onnx")
_DEFAULT_META_PATH = os.path.join(_PROJECT_ROOT, "models", "model_metadata.json")

_CACHE_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_CACHED_KEY: Optional[Tuple[str, str]] = None
_CACHED_NET: Optional[Any] = None
_CACHED_META: Optional[Dict[str, Any]] = None
_CACHED_ERROR: Optional[str] = None


def reset_ml_gate_cache() -> None:
    """Clear cached ONNX net and metadata (used in tests)."""
    global _CACHED_KEY, _CACHED_NET, _CACHED_META, _CACHED_ERROR
    with _CACHE_LOCK:
        _CACHED_KEY = None
        _CACHED_NET = None
        _CACHED_META = None
        _CACHED_ERROR = None


def _resolve_paths() -> Tuple[str, str]:
    model_path = os.getenv("CRACKGAUGE_ML_GATE_MODEL", _DEFAULT_MODEL_PATH)
    meta_path = os.getenv("CRACKGAUGE_ML_GATE_META", _DEFAULT_META_PATH)
    return os.path.abspath(model_path), os.path.abspath(meta_path)


def _load_model_and_meta() -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    global _CACHED_KEY, _CACHED_NET, _CACHED_META, _CACHED_ERROR
    model_path, meta_path = _resolve_paths()
    key = (model_path, meta_path)

    with _CACHE_LOCK:
        if _CACHED_KEY == key and (_CACHED_NET is not None or _CACHED_ERROR is not None):
            return _CACHED_NET, _CACHED_META, _CACHED_ERROR

        _CACHED_KEY = key
        _CACHED_NET = None
        _CACHED_META = None
        _CACHED_ERROR = None

        if not os.path.isfile(meta_path):
            _CACHED_ERROR = f"Model metadata not found: {meta_path}"
            return None, None, _CACHED_ERROR
        if not os.path.isfile(model_path):
            _CACHED_ERROR = f"ONNX model not found: {model_path}"
            return None, None, _CACHED_ERROR

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            _CACHED_ERROR = f"Failed to parse model metadata: {exc}"
            return None, None, _CACHED_ERROR

        expected_sha = meta.get("onnx_sha256")
        if expected_sha:
            try:
                h = hashlib.sha256()
                with open(model_path, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
                actual_sha = h.hexdigest()
                if actual_sha != expected_sha:
                    _CACHED_ERROR = "ONNX model SHA-256 mismatch (corrupted or tampered model)."
                    return None, None, _CACHED_ERROR
            except Exception as exc:
                _CACHED_ERROR = f"Failed to verify ONNX model hash: {exc}"
                return None, None, _CACHED_ERROR

        try:
            net = cv2.dnn.readNetFromONNX(model_path)
            if net.empty():
                _CACHED_ERROR = "OpenCV DNN loaded an empty ONNX network."
                return None, None, _CACHED_ERROR
        except Exception as exc:
            _CACHED_ERROR = f"Failed to load ONNX model via OpenCV DNN: {exc}"
            return None, None, _CACHED_ERROR

        _CACHED_NET = net
        _CACHED_META = meta
        return _CACHED_NET, _CACHED_META, None


def _preprocess_bgr(image_bgr: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Resize to 224x224, convert BGR->RGB, and apply ImageNet normalization."""
    in_h, in_w = meta.get("input_size", [224, 224])
    resized = cv2.resize(image_bgr, (int(in_w), int(in_h)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    mean = np.array(meta["normalization"]["mean"], dtype=np.float32)
    std = np.array(meta["normalization"]["std"], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, :, :, :]


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits.astype(np.float32) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def classify_input_ml(image_bgr: np.ndarray) -> Dict[str, Any]:
    """Run offline 3-class MobileNetV3-Small screening on a BGR image."""
    t0 = time.perf_counter()
    net, meta, load_err = _load_model_and_meta()
    if net is None or meta is None:
        return {
            "available": False,
            "error": load_err or "ML classifier unavailable.",
            "raw_class": None,
            "decision_class": "unavailable",
            "calibrated_score": None,
            "second_best_margin": None,
            "probabilities": {},
            "temperature": None,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model_name": "mobilenet_v3_small_3class_gate",
        }

    try:
        blob = _preprocess_bgr(image_bgr, meta)
        with _INFER_LOCK:
            net.setInput(blob)
            logits = net.forward()[0]
    except Exception as exc:
        return {
            "available": False,
            "error": f"OpenCV DNN inference failed: {exc}",
            "raw_class": None,
            "decision_class": "unavailable",
            "calibrated_score": None,
            "second_best_margin": None,
            "probabilities": {},
            "temperature": None,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model_name": meta.get("model_name", "mobilenet_v3_small_3class_gate"),
        }

    temp = float(meta.get("temperature", 1.0))
    probs = _softmax(logits, temp)
    classes = list(meta["class_names"])
    thresholds = meta["uncertainty_thresholds"]
    margin_req = float(thresholds.get("margin", 0.15))

    order = np.argsort(probs)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    p1, p2 = float(probs[top1]), float(probs[top2])
    raw_class = classes[top1]
    margin = p1 - p2
    tau = float(thresholds.get(raw_class, 0.75))

    accepted = (p1 >= tau) and (margin >= margin_req)
    decision_class = raw_class if accepted else "uncertain"

    return {
        "available": True,
        "error": None,
        "raw_class": raw_class,
        "decision_class": decision_class,
        "calibrated_score": round(p1, 4),
        "second_best_margin": round(margin, 4),
        "probabilities": {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))},
        "temperature": round(temp, 4),
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "model_name": meta.get("model_name", "mobilenet_v3_small_3class_gate"),
    }
