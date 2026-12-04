"""Tests for CrackGauge offline local authentication, SQLite migration, CSRF, rate limiting, and cross-user isolation."""

from __future__ import annotations

import io
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.auth import hash_password, login_rate_limiter, verify_password
from src.db import init_db, list_analyses, save_analysis


def _png_bytes(h: int = 96, w: int = 96) -> bytes:
    img = np.full((h, w, 3), 185, dtype=np.uint8)
    img[h // 2 - 1 : h // 2 + 2, 10 : w - 10] = (30, 30, 30)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class TestAuthAndMigration(unittest.TestCase):
    """Verify Argon2id hashing, non-destructive DB migration, legacy isolation, CSRF, and cross-user privacy."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "auth_test.db")
        self._prev_db = os.environ.get("CRACKGAUGE_DB_PATH")
        os.environ["CRACKGAUGE_DB_PATH"] = self.db_path
        login_rate_limiter.clear()

    def tearDown(self):
        if self._prev_db is not None:
            os.environ["CRACKGAUGE_DB_PATH"] = self._prev_db
        else:
            os.environ.pop("CRACKGAUGE_DB_PATH", None)
        login_rate_limiter.clear()
        self.tmp_dir.cleanup()

    def test_argon2id_password_hashing(self):
        pw = "ConcreteSafety#2026"
        hashed = hash_password(pw)
        self.assertTrue(hashed.startswith("$argon2id$"))
        self.assertTrue(verify_password(pw, hashed))
        self.assertFalse(verify_password("WrongPassword!", hashed))

    def test_non_destructive_legacy_migration_and_isolation(self):
        # Create a legacy database schema WITHOUT users/sessions or analyses.user_id
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TABLE analyses (
                id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                image_name TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                segmentation_profile TEXT NOT NULL,
                is_calibrated INTEGER NOT NULL,
                calibration_status TEXT NOT NULL,
                mm_per_pixel REAL,
                max_width_px REAL NOT NULL,
                max_width_mm REAL,
                mean_width_px REAL NOT NULL,
                mean_width_mm REAL,
                median_width_px REAL,
                median_width_mm REAL,
                std_width_px REAL,
                total_length_px REAL NOT NULL,
                total_length_mm REAL,
                component_count INTEGER NOT NULL,
                dominant_angle_deg REAL,
                dominant_type TEXT,
                crack_coverage_percent REAL,
                crack_pixels INTEGER,
                dimensions_width INTEGER NOT NULL,
                dimensions_height INTEGER NOT NULL,
                summary_json TEXT NOT NULL,
                components_json TEXT NOT NULL,
                visuals_json TEXT NOT NULL,
                consequences_json TEXT
            );
            """
        )
        conn.execute(
            """
            INSERT INTO analyses (
                id, client_id, image_name, timestamp, segmentation_profile,
                is_calibrated, calibration_status, mm_per_pixel,
                max_width_px, max_width_mm, mean_width_px, mean_width_mm,
                median_width_px, median_width_mm, std_width_px,
                total_length_px, total_length_mm, component_count,
                dominant_angle_deg, dominant_type, crack_coverage_percent,
                crack_pixels, dimensions_width, dimensions_height,
                summary_json, components_json, visuals_json, consequences_json
            ) VALUES (
                'legacy-rec-1', 'default', 'legacy_wall', '2026-10-01T10:00:00Z', 'baseline',
                0, 'not_calibrated', NULL,
                3.0, NULL, 2.5, NULL,
                2.5, NULL, 0.2,
                50.0, NULL, 1,
                0.0, 'Horizontal', 1.0,
                100, 100, 100,
                '{}', '[]', '{}', NULL
            );
            """
        )
        conn.commit()
        conn.close()

        # Run migration
        init_db(self.db_path)

        # Legacy record is still preserved in SQLite
        all_rows, total = list_analyses(db_path=self.db_path)
        self.assertEqual(total, 1)
        self.assertEqual(all_rows[0]["analysis_id"], "legacy-rec-1")

        # Register a new user -> legacy record MUST NOT be exposed to them
        client = TestClient(app)
        reg = client.post(
            "/api/auth/register",
            json={"username": "alice_eng", "password": "Password123!", "role": "engineer"},
        )
        self.assertEqual(reg.status_code, 201)
        hist = client.get("/api/history")
        self.assertEqual(hist.status_code, 200)
        self.assertEqual(hist.json()["total"], 0)
        self.assertEqual(client.get("/api/history/legacy-rec-1").status_code, 404)

    def test_unauthorized_cross_user_isolation_and_csrf(self):
        unauth = TestClient(app)
        self.assertEqual(unauth.get("/api/auth/me").status_code, 401)
        self.assertEqual(unauth.get("/api/history").status_code, 401)
        self.assertEqual(unauth.get("/api/history/export/csv").status_code, 401)
        self.assertEqual(unauth.get("/api/history/any-id").status_code, 401)
        self.assertEqual(unauth.get("/api/history/any-id/pdf").status_code, 401)
        self.assertEqual(unauth.get("/api/history/any-id/csv").status_code, 401)
        self.assertEqual(unauth.delete("/api/history/any-id").status_code, 401)

        # User A registers & creates an analysis
        client_a = TestClient(app)
        reg_a = client_a.post(
            "/api/auth/register",
            json={"username": "user_alpha", "password": "AlphaPassword1!"},
        )
        self.assertEqual(reg_a.status_code, 201)
        csrf_a = reg_a.json()["csrf_token"]

        # Missing CSRF on cookie-authenticated POST /api/analyze -> 403
        res_no_csrf = client_a.post(
            "/api/analyze",
            files={"file": ("crack.png", io.BytesIO(_png_bytes()), "image/png")},
        )
        self.assertEqual(res_no_csrf.status_code, 403)

        # With valid CSRF -> 200 and saved under user A
        res_a = client_a.post(
            "/api/analyze",
            files={"file": ("crack_a.png", io.BytesIO(_png_bytes()), "image/png")},
            headers={"X-CSRF-Token": csrf_a},
        )
        self.assertEqual(res_a.status_code, 200)
        aid_a = res_a.json()["analysis_id"]

        # User B registers -> cannot list, read, export, or delete User A's record
        client_b = TestClient(app)
        reg_b = client_b.post(
            "/api/auth/register",
            json={"username": "user_beta", "password": "BetaPassword1!"},
        )
        self.assertEqual(reg_b.status_code, 201)
        csrf_b = reg_b.json()["csrf_token"]

        self.assertEqual(client_b.get("/api/history").json()["total"], 0)
        self.assertEqual(client_b.get(f"/api/history/{aid_a}").status_code, 404)
        self.assertEqual(client_b.get(f"/api/history/{aid_a}/pdf").status_code, 404)
        self.assertEqual(client_b.get(f"/api/history/{aid_a}/csv").status_code, 404)
        self.assertEqual(
            client_b.delete(f"/api/history/{aid_a}", headers={"X-CSRF-Token": csrf_b}).status_code,
            404,
        )

        # User A still has it and can delete it with CSRF
        self.assertEqual(client_a.get(f"/api/history/{aid_a}").status_code, 200)
        self.assertEqual(
            client_a.delete(f"/api/history/{aid_a}", headers={"X-CSRF-Token": csrf_a}).status_code,
            200,
        )

        # Logout revokes session
        self.assertEqual(
            client_a.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_a}).status_code,
            200,
        )
        self.assertEqual(client_a.get("/api/auth/me").status_code, 401)
        self.assertEqual(client_a.get("/api/history").status_code, 401)

    def test_login_rate_limiting_and_session_expiry(self):
        client = TestClient(app)
        reg = client.post(
            "/api/auth/register",
            json={"username": "rate_user", "password": "ValidPassword1!"},
        )
        self.assertEqual(reg.status_code, 201)

        # 5 failed logins -> 6th returns 429
        for _ in range(5):
            r = client.post(
                "/api/auth/login",
                json={"username": "rate_user", "password": "WrongPassword!"},
            )
            self.assertEqual(r.status_code, 401)

        r_blocked = client.post(
            "/api/auth/login",
            json={"username": "rate_user", "password": "ValidPassword1!"},
        )
        self.assertEqual(r_blocked.status_code, 429)

        # Force-expire active session in DB and verify 401
        past = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        conn = sqlite3.connect(self.db_path)
        conn.execute("UPDATE sessions SET expires_at = ?;", (past,))
        conn.commit()
        conn.close()
        self.assertEqual(client.get("/api/auth/me").status_code, 401)

    def test_lazy_visuals_and_binary_endpoint_isolation(self):
        import cv2
        import numpy as np

        img = np.full((240, 240, 3), 180, dtype=np.uint8)
        cv2.line(img, (20, 120), (220, 120), (35, 35, 35), 4)
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)

        client_a = TestClient(app)
        reg_a = client_a.post("/api/auth/register", json={"username": "vis_owner", "password": "ValidPassword1!"})
        self.assertEqual(reg_a.status_code, 201)
        csrf_a = reg_a.json()["csrf_token"]

        res = client_a.post(
            "/api/analyze",
            files={"file": ("crack.png", buf.tobytes(), "image/png")},
            data={"segmentation_profile": "auto", "include_visuals": "false"},
            headers={"X-CSRF-Token": csrf_a},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        aid = body["analysis_id"]
        self.assertTrue(body["visuals"]["overlay"].endswith(f"/api/history/{aid}/visual/overlay"))
        self.assertLess(len(res.content), 25_000)

        # History with include_visuals=false vs include_visuals=true
        lean = client_a.get(f"/api/history/{aid}?include_visuals=false")
        full = client_a.get(f"/api/history/{aid}?include_visuals=true")
        self.assertEqual(lean.status_code, 200)
        self.assertEqual(full.status_code, 200)
        self.assertLess(len(lean.content), len(full.content))

        # Binary visual endpoint returns PNG for owner (full) and WebP preview when variant=preview
        vis_ok = client_a.get(f"/api/history/{aid}/visual/overlay")
        self.assertEqual(vis_ok.status_code, 200)
        self.assertEqual(vis_ok.headers["content-type"], "image/png")
        self.assertTrue(vis_ok.content.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("private", vis_ok.headers.get("cache-control", ""))

        vis_prev = client_a.get(f"/api/history/{aid}/visual/overlay?variant=preview")
        self.assertEqual(vis_prev.status_code, 200)
        self.assertIn(vis_prev.headers["content-type"], ("image/webp", "image/jpeg", "image/png"))
        self.assertLessEqual(len(vis_prev.content), len(vis_ok.content))

        # Binary crack_mask stays lossless PNG even when variant=preview
        mask_prev = client_a.get(f"/api/history/{aid}/visual/crack_mask?variant=preview")
        self.assertEqual(mask_prev.status_code, 200)
        self.assertEqual(mask_prev.headers["content-type"], "image/png")

        # Invalid visual key -> 400
        self.assertEqual(client_a.get(f"/api/history/{aid}/visual/bad_key").status_code, 400)

        # Different user -> 404; unauthenticated -> 401
        client_b = TestClient(app)
        client_b.post("/api/auth/register", json={"username": "vis_other", "password": "ValidPassword1!"})
        self.assertEqual(client_b.get(f"/api/history/{aid}/visual/overlay").status_code, 404)
        self.assertEqual(TestClient(app).get(f"/api/history/{aid}/visual/overlay").status_code, 401)
