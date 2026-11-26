"""End-to-end live HTTP smoke test for CrackGauge backend deployment.

Verifies:
1. GET  /api/health (version, platform, architecture, python, opencv, aruco, hostname)
2. POST /api/analyze (sample crack image -> valid measurements + analysis_id)
3. GET  /api/history & GET /api/history/{id} (SQLite persistence)
4. GET  /api/history/{id}/pdf & /csv (PDF %PDF header + CSV content)
5. DELETE /api/history/{id} (cleanup unless --keep is passed)

Usage:
    python tools/smoke_test_pi_backend.py --base-url http://<pi-hostname>.local:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = _PROJECT_ROOT / "data" / "sample_images" / "crack_synthetic_01.jpg"


def _multipart_body(field_name: str, file_path: Path, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = f"----CrackGaugeBoundary{uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
        )
    file_bytes = file_path.read_bytes()
    chunks.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _request(url: str, method: str = "GET", data: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {exc.read().decode('utf-8', 'replace')}") from exc


def run_smoke_test(base_url: str, image_path: Path, keep: bool = False) -> None:
    base = base_url.rstrip("/")
    client_id = "smoke_test_pi"

    print(f"=== CrackGauge Deployment Smoke Test ({base}) ===")

    # 1. Health check
    status_code, raw_health = _request(f"{base}/api/health")
    assert status_code == 200
    health = json.loads(raw_health.decode("utf-8"))
    print(
        f"[1/5] Health OK | host={health.get('hostname')} | arch={health.get('architecture')} | "
        f"py={health.get('python_version')} | cv2={health.get('opencv_version')} | aruco={health.get('aruco_available')}"
    )
    assert health.get("status") == "healthy"
    assert health.get("aruco_available") is True, "ArUco must be available on target backend"

    # 2. Sample image analysis
    if not image_path.exists():
        raise FileNotFoundError(f"Sample image not found: {image_path}")
    body, content_type = _multipart_body(
        "file",
        image_path,
        {"segmentation_profile": "guided_recovery", "exposure_condition": "humid_outdoor"},
    )
    status_code, raw_analyze = _request(
        f"{base}/api/analyze",
        method="POST",
        data=body,
        headers={"Content-Type": content_type, "X-Client-Id": client_id},
    )
    assert status_code == 200
    res = json.loads(raw_analyze.decode("utf-8"))
    analysis_id = res["analysis_id"]
    summary = res["summary"]
    assert summary["max_width_px"] > 0.0
    assert summary["total_length_px"] > 0.0
    print(
        f"[2/5] Analyze OK | id={analysis_id} | max_w={summary['max_width_px']:.2f}px | "
        f"len={summary['total_length_px']:.2f}px"
    )

    # 3. History persistence
    _, raw_hist = _request(f"{base}/api/history?limit=10", headers={"X-Client-Id": client_id})
    hist = json.loads(raw_hist.decode("utf-8"))
    assert any(item["analysis_id"] == analysis_id for item in hist.get("analyses", []))
    _, raw_item = _request(f"{base}/api/history/{analysis_id}", headers={"X-Client-Id": client_id})
    item = json.loads(raw_item.decode("utf-8"))
    assert item["analysis_id"] == analysis_id
    print(f"[3/5] History persistence OK | total_for_client={hist.get('total')}")

    # 4. PDF & CSV reports
    _, pdf_bytes = _request(f"{base}/api/history/{analysis_id}/pdf", headers={"X-Client-Id": client_id})
    assert pdf_bytes.startswith(b"%PDF") and len(pdf_bytes) > 1000
    _, csv_bytes = _request(f"{base}/api/history/{analysis_id}/csv", headers={"X-Client-Id": client_id})
    csv_text = csv_bytes.decode("utf-8")
    assert "analysis_id" in csv_text and analysis_id in csv_text
    print(f"[4/5] Reporting OK | pdf={len(pdf_bytes)} bytes | csv={len(csv_bytes)} bytes")

    # 5. Cleanup
    if not keep:
        _, del_raw = _request(
            f"{base}/api/history/{analysis_id}",
            method="DELETE",
            headers={"X-Client-Id": client_id},
        )
        assert json.loads(del_raw.decode("utf-8")).get("deleted") is True
        print("[5/5] Cleanup OK (smoke-test record deleted)")
    else:
        print(f"[5/5] Kept record {analysis_id} (--keep)")

    print("=== Smoke Test PASSED ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CrackGauge backend deployment smoke test")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target backend base URL")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Sample image path")
    parser.add_argument("--keep", action="store_true", help="Keep created history record")
    args = parser.parse_args()
    run_smoke_test(args.base_url, args.image, keep=args.keep)
