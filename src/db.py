"""CrackGauge SQLite Persistence Layer for Analysis History.

Provides lightweight, thread-safe, and persistent storage of crack analysis
results with safe identifier validation, parameterized queries, and client
ownership rules.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("crackvision.db")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DB_PATH = os.path.join(_PROJECT_ROOT, "data", "crackgauge.db")

_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")


def _validate_id(identifier: str, name: str = "Identifier") -> None:
    """Ensure identifier matches safe alphanumeric/dash/underscore rules."""
    if not identifier or not _ID_PATTERN.match(identifier):
        raise ValueError(
            f"Invalid {name}: must be 1-64 alphanumeric characters, hyphens, or underscores."
        )


def get_db_path(custom_path: Optional[str] = None) -> str:
    """Return the absolute path to the SQLite database file."""
    if custom_path:
        return os.path.abspath(custom_path)
    env_path = os.getenv("CRACKGAUGE_DB_PATH")
    if env_path:
        return os.path.abspath(env_path)
    return _DEFAULT_DB_PATH


@contextlib.contextmanager
def _get_connection(db_path: Optional[str] = None):
    """Yield an open sqlite3 connection and guarantee it is closed on exit."""
    resolved_path = get_db_path(db_path)
    parent_dir = os.path.dirname(resolved_path)
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(resolved_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        wal_row = conn.execute("PRAGMA journal_mode = WAL;").fetchone()
        if not wal_row or str(wal_row[0]).lower() != "wal":
            logger.warning(
                "SQLite WAL mode unavailable for %s (active mode: %s); falling back.",
                resolved_path,
                wal_row[0] if wal_row else "unknown",
            )
    except Exception as exc:
        logger.warning(
            "Failed to enable SQLite WAL mode for %s: %s",
            resolved_path,
            exc,
        )
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    """Create necessary tables and indices if they do not exist (non-destructive)."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'operator',
                created_at TEXT NOT NULL,
                last_login_at TEXT,
                is_active INTEGER NOT NULL DEFAULT 1
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                token_hash TEXT NOT NULL UNIQUE,
                user_id TEXT NOT NULL,
                csrf_token TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                user_id TEXT,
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
        cols = {r[1] for r in conn.execute("PRAGMA table_info(analyses);").fetchall()}
        if "consequences_json" not in cols:
            conn.execute("ALTER TABLE analyses ADD COLUMN consequences_json TEXT;")
        if "user_id" not in cols:
            conn.execute("ALTER TABLE analyses ADD COLUMN user_id TEXT;")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_timestamp ON analyses(timestamp DESC);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_client ON analyses(client_id, timestamp DESC);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id, timestamp DESC);"
        )
        conn.commit()


# ---------------------------------------------------------------------------
# User & Session Persistence (Offline Authentication)
# ---------------------------------------------------------------------------


def create_user(
    username: str,
    password_hash: str,
    role: str = "operator",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert a new local user account and return its public metadata."""
    init_db(db_path)
    user_id = f"usr_{uuid.uuid4().hex[:24]}"
    created_at = datetime.now(timezone.utc).isoformat()
    clean_username = username.strip()
    safe_role = role if role in ("operator", "engineer") else "operator"
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO users (id, username, password_hash, role, created_at, is_active)
            VALUES (?, ?, ?, ?, ?, 1);
            """,
            (user_id, clean_username, password_hash, safe_role, created_at),
        )
        conn.commit()
    return {
        "id": user_id,
        "username": clean_username,
        "role": safe_role,
        "created_at": created_at,
        "is_active": True,
    }


def get_user_by_username(
    username: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Look up a user record by username (case-insensitive)."""
    init_db(db_path)
    clean = (username or "").strip()
    if not clean:
        return None
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, role, created_at, last_login_at, is_active FROM users WHERE username = ? COLLATE NOCASE;",
            (clean,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "password_hash": row["password_hash"],
        "role": row["role"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
        "is_active": bool(row["is_active"]),
    }


def get_user_by_id(
    user_id: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Look up a user's public metadata by user ID."""
    init_db(db_path)
    _validate_id(user_id, "user_id")
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, role, created_at, last_login_at, is_active FROM users WHERE id = ?;",
            (user_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
        "is_active": bool(row["is_active"]),
    }


def update_user_last_login(user_id: str, db_path: Optional[str] = None) -> None:
    """Record the latest login timestamp for a user."""
    init_db(db_path)
    _validate_id(user_id, "user_id")
    now_iso = datetime.now(timezone.utc).isoformat()
    with _get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?;",
            (now_iso, user_id),
        )
        conn.commit()


def create_session(
    token_hash: str,
    user_id: str,
    csrf_token: str,
    expires_at: str,
    db_path: Optional[str] = None,
) -> str:
    """Persist a new authenticated session in SQLite."""
    init_db(db_path)
    _validate_id(user_id, "user_id")
    session_id = f"ses_{uuid.uuid4().hex[:24]}"
    created_at = datetime.now(timezone.utc).isoformat()
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (id, token_hash, user_id, csrf_token, created_at, expires_at, revoked)
            VALUES (?, ?, ?, ?, ?, ?, 0);
            """,
            (session_id, token_hash, user_id, csrf_token, created_at, expires_at),
        )
        conn.commit()
    return session_id


def get_session_by_token_hash(
    token_hash: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch an active, non-revoked session joined with its user record."""
    init_db(db_path)
    if not token_hash:
        return None
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                s.id AS session_id,
                s.user_id,
                s.csrf_token,
                s.created_at AS session_created_at,
                s.expires_at,
                s.revoked,
                u.username,
                u.role,
                u.created_at AS user_created_at,
                u.is_active
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?;
            """,
            (token_hash,),
        ).fetchone()
    if not row:
        return None
    return {
        "session_id": row["session_id"],
        "user_id": row["user_id"],
        "csrf_token": row["csrf_token"],
        "session_created_at": row["session_created_at"],
        "expires_at": row["expires_at"],
        "revoked": bool(row["revoked"]),
        "user": {
            "id": row["user_id"],
            "username": row["username"],
            "role": row["role"],
            "created_at": row["user_created_at"],
            "is_active": bool(row["is_active"]),
        },
    }


def revoke_session(token_hash: str, db_path: Optional[str] = None) -> bool:
    """Mark a session as revoked in SQLite."""
    init_db(db_path)
    if not token_hash:
        return False
    with _get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE sessions SET revoked = 1 WHERE token_hash = ?;",
            (token_hash,),
        )
        conn.commit()
        return cur.rowcount > 0


def save_analysis(
    data: Dict[str, Any],
    client_id: Optional[str] = None,
    db_path: Optional[str] = None,
    user_id: Optional[str] = None,
) -> str:
    """Save an analysis dictionary into SQLite and return its analysis ID.

    Parameters
    ----------
    data:
        Result dictionary produced by ``analyze_image_array`` or REST API.
    client_id:
        Optional client / operator identifier for ownership scoping.
        Defaults to ``"default"``.
    db_path:
        Optional SQLite database file path.
    user_id:
        Authenticated owner user ID (``None`` for legacy/anonymous CLI calls).
    """
    init_db(db_path)

    analysis_id = data.get("analysis_id") or uuid.uuid4().hex
    _validate_id(analysis_id, "analysis_id")

    safe_client_id = (client_id or "default").strip()
    if not safe_client_id:
        safe_client_id = "default"
    _validate_id(safe_client_id, "client_id")

    safe_user_id: Optional[str] = None
    if user_id and user_id.strip():
        safe_user_id = user_id.strip()
        _validate_id(safe_user_id, "user_id")

    image_name = str(data.get("image_name") or "upload").strip()
    # Strip directory traversal characters
    image_name = os.path.basename(image_name) or "upload"

    timestamp = data.get("timestamp") or datetime.now(timezone.utc).isoformat()
    summary = data.get("summary") or {}
    dimensions = data.get("dimensions") or {"width": 0, "height": 0}
    components = data.get("components") or []
    visuals = data.get("visuals") or {}
    consequences = data.get("consequences")
    calibration = summary.get("calibration") or {}

    is_calibrated = 1 if calibration.get("is_calibrated") else 0
    calibration_status = str(calibration.get("status") or "not_calibrated")
    mm_per_pixel = calibration.get("mm_per_pixel")
    segmentation_profile = str(data.get("segmentation_profile") or "baseline")

    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analyses (
                id, client_id, user_id, image_name, timestamp, segmentation_profile,
                is_calibrated, calibration_status, mm_per_pixel,
                max_width_px, max_width_mm,
                mean_width_px, mean_width_mm,
                median_width_px, median_width_mm,
                std_width_px,
                total_length_px, total_length_mm,
                component_count, dominant_angle_deg, dominant_type,
                crack_coverage_percent, crack_pixels,
                dimensions_width, dimensions_height,
                summary_json, components_json, visuals_json, consequences_json
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?,
                ?,
                ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?, ?, ?
            );
            """,
            (
                analysis_id,
                safe_client_id,
                safe_user_id,
                image_name,
                timestamp,
                segmentation_profile,
                is_calibrated,
                calibration_status,
                mm_per_pixel,
                summary.get("max_width_px", 0.0),
                summary.get("max_width_mm"),
                summary.get("mean_width_px", 0.0),
                summary.get("mean_width_mm"),
                summary.get("median_width_px"),
                summary.get("median_width_mm"),
                summary.get("std_width_px"),
                summary.get("total_length_px", 0.0),
                summary.get("total_length_mm"),
                summary.get("component_count", 0),
                summary.get("dominant_angle_deg"),
                summary.get("dominant_type"),
                summary.get("crack_coverage_percent"),
                summary.get("crack_pixels"),
                int(dimensions.get("width", 0)),
                int(dimensions.get("height", 0)),
                json.dumps(summary),
                json.dumps(components),
                json.dumps(visuals),
                json.dumps(consequences) if consequences is not None else None,
            ),
        )
        conn.commit()

    return analysis_id


def list_analyses(
    client_id: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Return lightweight summary records for history listing (without base64 blobs)."""
    init_db(db_path)
    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    clauses: List[str] = []
    params: List[Any] = []
    if user_id and user_id.strip():
        safe_user = user_id.strip()
        _validate_id(safe_user, "user_id")
        clauses.append("user_id = ?")
        params.append(safe_user)
    if client_id and client_id.strip():
        safe_client = client_id.strip()
        _validate_id(safe_client, "client_id")
        clauses.append("client_id = ?")
        params.append(safe_client)

    where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with _get_connection(db_path) as conn:
        count_query = f"SELECT COUNT(*) FROM analyses {where_clause};"
        total = conn.execute(count_query, params).fetchone()[0]

        query = f"""
            SELECT
                id, client_id, user_id, image_name, timestamp, segmentation_profile,
                is_calibrated, calibration_status, mm_per_pixel,
                max_width_px, max_width_mm,
                mean_width_px, mean_width_mm,
                median_width_px, median_width_mm,
                total_length_px, total_length_mm,
                component_count, dominant_angle_deg, dominant_type,
                crack_coverage_percent, crack_pixels,
                dimensions_width, dimensions_height,
                summary_json
            FROM analyses
            {where_clause}
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?;
        """
        rows = conn.execute(query, params + [limit, offset]).fetchall()

    results = []
    for r in rows:
        selected_profile = r["segmentation_profile"]
        reliability_status = None
        try:
            s_obj = json.loads(r["summary_json"]) if r["summary_json"] else {}
            if isinstance(s_obj, dict):
                auto_sel = s_obj.get("auto_selection") or {}
                if isinstance(auto_sel, dict) and auto_sel.get("selected_profile"):
                    selected_profile = auto_sel.get("selected_profile")
                rel_obj = s_obj.get("reliability") or {}
                if isinstance(rel_obj, dict):
                    reliability_status = rel_obj.get("status")
        except Exception:
            pass
        results.append(
            {
                "analysis_id": r["id"],
                "client_id": r["client_id"],
                "user_id": r["user_id"],
                "image_name": r["image_name"],
                "timestamp": r["timestamp"],
                "segmentation_profile": r["segmentation_profile"],
                "selected_profile": selected_profile,
                "reliability_status": reliability_status,
                "is_calibrated": bool(r["is_calibrated"]),
                "calibration_status": r["calibration_status"],
                "mm_per_pixel": r["mm_per_pixel"],
                "max_width_px": r["max_width_px"],
                "max_width_mm": r["max_width_mm"],
                "mean_width_px": r["mean_width_px"],
                "mean_width_mm": r["mean_width_mm"],
                "median_width_px": r["median_width_px"],
                "median_width_mm": r["median_width_mm"],
                "total_length_px": r["total_length_px"],
                "total_length_mm": r["total_length_mm"],
                "component_count": r["component_count"],
                "dominant_angle_deg": r["dominant_angle_deg"],
                "dominant_type": r["dominant_type"],
                "crack_coverage_percent": r["crack_coverage_percent"],
                "crack_pixels": r["crack_pixels"],
                "dimensions": {
                    "width": r["dimensions_width"],
                    "height": r["dimensions_height"],
                },
            }
        )
    return results, total


def get_analysis(
    analysis_id: str,
    client_id: Optional[str] = None,
    db_path: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return the complete analysis result matching pipeline structure."""
    init_db(db_path)
    _validate_id(analysis_id, "analysis_id")

    query = "SELECT * FROM analyses WHERE id = ?"
    params: List[Any] = [analysis_id]
    if user_id and user_id.strip():
        safe_user = user_id.strip()
        _validate_id(safe_user, "user_id")
        query += " AND user_id = ?"
        params.append(safe_user)
    if client_id and client_id.strip():
        safe_client = client_id.strip()
        _validate_id(safe_client, "client_id")
        query += " AND client_id = ?"
        params.append(safe_client)

    with _get_connection(db_path) as conn:
        row = conn.execute(query, params).fetchone()

    if not row:
        return None

    try:
        summary = json.loads(row["summary_json"])
    except Exception:
        summary = {}
    try:
        components = json.loads(row["components_json"])
    except Exception:
        components = []
    try:
        visuals = json.loads(row["visuals_json"])
    except Exception:
        visuals = {}
    consequences = None
    if "consequences_json" in row.keys() and row["consequences_json"]:
        try:
            consequences = json.loads(row["consequences_json"])
        except Exception:
            consequences = None

    proc_res = summary.get("processing_resolution") if isinstance(summary, dict) else None
    record = {
        "analysis_id": row["id"],
        "client_id": row["client_id"],
        "user_id": row["user_id"] if "user_id" in row.keys() else None,
        "image_name": row["image_name"],
        "timestamp": row["timestamp"],
        "segmentation_profile": row["segmentation_profile"],
        "dimensions": {
            "width": row["dimensions_width"],
            "height": row["dimensions_height"],
        },
        "summary": summary,
        "components": components,
        "visuals": visuals,
        "consequences": consequences,
    }
    if isinstance(proc_res, dict):
        record["processing_dimensions"] = {
            "width": proc_res.get("processing_width"),
            "height": proc_res.get("processing_height"),
            "resize_scale": proc_res.get("resize_scale"),
            "was_resized": proc_res.get("was_resized"),
            "max_processing_edge": proc_res.get("max_processing_edge"),
        }
    return record


def delete_analysis(
    analysis_id: str,
    client_id: Optional[str] = None,
    db_path: Optional[str] = None,
    user_id: Optional[str] = None,
) -> bool:
    """Delete an analysis record. Returns True if deleted, False if not found."""
    init_db(db_path)
    _validate_id(analysis_id, "analysis_id")

    query = "DELETE FROM analyses WHERE id = ?"
    params: List[Any] = [analysis_id]
    if user_id and user_id.strip():
        safe_user = user_id.strip()
        _validate_id(safe_user, "user_id")
        query += " AND user_id = ?"
        params.append(safe_user)
    if client_id and client_id.strip():
        safe_client = client_id.strip()
        _validate_id(safe_client, "client_id")
        query += " AND client_id = ?"
        params.append(safe_client)

    with _get_connection(db_path) as conn:
        cursor = conn.execute(query, params)
        conn.commit()
        return cursor.rowcount > 0
