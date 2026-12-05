"""CrackGauge Offline Local Authentication, Session, Rate-Limiting & CSRF Module.

All authentication state is stored locally in SQLite with zero external
network dependencies. Password hashing uses Argon2id (via ``argon2-cffi``)
with a ``hashlib.scrypt`` fallback only if ``argon2-cffi`` is unavailable.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, Optional, Tuple

try:
    from argon2 import PasswordHasher, Type as Argon2Type
    from argon2.exceptions import InvalidHashError, VerifyMismatchError

    _ARGON2_HASHER = PasswordHasher(
        time_cost=2,
        memory_cost=65536,
        parallelism=2,
        hash_len=32,
        salt_len=16,
        type=Argon2Type.ID,
    )
    _HAS_ARGON2 = True
except ImportError:  # pragma: no cover - fallback for stripped environments
    _ARGON2_HASHER = None
    _HAS_ARGON2 = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SESSION_COOKIE_NAME = "crackgauge_session"
DEFAULT_SESSION_TTL_HOURS = 24
USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
MIN_PASSWORD_LEN = 8
MAX_PASSWORD_LEN = 128

# Rate limiting defaults: 5 failed attempts per 5 minutes per (ip, username)
RATE_LIMIT_MAX_ATTEMPTS = 5
RATE_LIMIT_WINDOW_SECONDS = 300
RATE_LIMIT_IP_MAX_ATTEMPTS = 25


# ---------------------------------------------------------------------------
# Password Hashing & Verification
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id (or scrypt fallback)."""
    validate_password(password)
    if _HAS_ARGON2 and _ARGON2_HASHER is not None:
        return _ARGON2_HASHER.hash(password)
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    return "scrypt$16384$8$1$" + base64.b64encode(salt).decode("ascii") + "$" + base64.b64encode(dk).decode("ascii")


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2id or scrypt hash."""
    if not password or not stored_hash:
        return False
    if stored_hash.startswith("$argon2"):
        if not _HAS_ARGON2 or _ARGON2_HASHER is None:
            return False
        try:
            return bool(_ARGON2_HASHER.verify(stored_hash, password))
        except (VerifyMismatchError, InvalidHashError):
            return False
    if stored_hash.startswith("scrypt$"):
        try:
            _, n_s, r_s, p_s, salt_b64, dk_b64 = stored_hash.split("$", 5)
            salt = base64.b64decode(salt_b64)
            expected_dk = base64.b64decode(dk_b64)
            actual_dk = hashlib.scrypt(
                password.encode("utf-8"),
                salt=salt,
                n=int(n_s),
                r=int(r_s),
                p=int(p_s),
                dklen=len(expected_dk),
            )
            return hmac.compare_digest(actual_dk, expected_dk)
        except Exception:
            return False
    return False


# ---------------------------------------------------------------------------
# Input Validation
# ---------------------------------------------------------------------------


def validate_username(username: str) -> str:
    """Validate and normalize a local username."""
    cleaned = (username or "").strip()
    if not USERNAME_PATTERN.match(cleaned):
        raise ValueError(
            "Username must be 3-32 characters and contain only letters, "
            "numbers, underscores (_), hyphens (-), or dots (.)."
        )
    return cleaned


def validate_password(password: str) -> None:
    """Enforce baseline password length bounds."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LEN} characters long.")
    if len(password) > MAX_PASSWORD_LEN:
        raise ValueError(f"Password must not exceed {MAX_PASSWORD_LEN} characters.")


# ---------------------------------------------------------------------------
# Token Helpers
# ---------------------------------------------------------------------------


def generate_session_token() -> Tuple[str, str]:
    """Return ``(raw_token, sha256_hex_digest)`` for a new session."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_session_token(raw)


def hash_session_token(raw_token: str) -> str:
    """Hash a raw bearer/cookie session token with SHA-256 for DB storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_csrf_token() -> str:
    """Generate a high-entropy CSRF token bound to a session."""
    return secrets.token_urlsafe(24)


def verify_csrf_token(expected: str, provided: Optional[str]) -> bool:
    """Constant-time comparison of expected vs provided CSRF token."""
    if not expected or not provided:
        return False
    return hmac.compare_digest(expected, provided.strip())


def compute_session_expiry(ttl_hours: Optional[int] = None) -> str:
    """Return ISO-8601 UTC expiry timestamp for a new session."""
    hours = ttl_hours
    if hours is None:
        try:
            hours = int(os.getenv("CRACKGAUGE_SESSION_TTL_HOURS", str(DEFAULT_SESSION_TTL_HOURS)))
        except ValueError:
            hours = DEFAULT_SESSION_TTL_HOURS
    hours = max(1, min(hours, 24 * 30))
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def is_timestamp_expired(expires_at_iso: str) -> bool:
    """Return True if an ISO-8601 UTC timestamp is in the past or invalid."""
    try:
        dt = datetime.fromisoformat(expires_at_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt <= datetime.now(timezone.utc)
    except Exception:
        return True


# ---------------------------------------------------------------------------
# In-Memory Login Rate Limiter
# ---------------------------------------------------------------------------


class LoginRateLimiter:
    """Thread-safe sliding-window rate limiter for local login attempts."""

    def __init__(
        self,
        max_attempts: int = RATE_LIMIT_MAX_ATTEMPTS,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
        ip_max_attempts: int = RATE_LIMIT_IP_MAX_ATTEMPTS,
    ) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.ip_max_attempts = ip_max_attempts
        self._lock = threading.Lock()
        self._user_failures: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)
        self._ip_failures: Dict[str, Deque[float]] = defaultdict(deque)

    def _prune(self, q: Deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()

    def check_allowed(self, client_ip: str, username: str) -> Tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)`` without recording a failure."""
        now = time.monotonic()
        ip = client_ip or "unknown"
        uname = (username or "").strip().lower()
        with self._lock:
            uq = self._user_failures[(ip, uname)]
            iq = self._ip_failures[ip]
            self._prune(uq, now)
            self._prune(iq, now)
            if len(uq) >= self.max_attempts:
                retry_after = max(1, int(self.window_seconds - (now - uq[0])) + 1)
                return False, retry_after
            if len(iq) >= self.ip_max_attempts:
                retry_after = max(1, int(self.window_seconds - (now - iq[0])) + 1)
                return False, retry_after
            return True, 0

    def record_failure(self, client_ip: str, username: str) -> None:
        """Record a failed login attempt."""
        now = time.monotonic()
        ip = client_ip or "unknown"
        uname = (username or "").strip().lower()
        with self._lock:
            uq = self._user_failures[(ip, uname)]
            iq = self._ip_failures[ip]
            self._prune(uq, now)
            self._prune(iq, now)
            uq.append(now)
            iq.append(now)

    def reset_success(self, client_ip: str, username: str) -> None:
        """Clear per-(ip, username) failure history after a successful login."""
        ip = client_ip or "unknown"
        uname = (username or "").strip().lower()
        with self._lock:
            self._user_failures.pop((ip, uname), None)

    def clear(self) -> None:
        """Reset all tracked rate-limit state (primarily for tests)."""
        with self._lock:
            self._user_failures.clear()
            self._ip_failures.clear()


login_rate_limiter = LoginRateLimiter()
