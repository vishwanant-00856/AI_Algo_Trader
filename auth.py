"""Groww authentication with cascading fallback.

Three credential paths, tried in order:

  1. GROWW_ACCESS_TOKEN  — pre-generated. Simplest, but Groww tokens often
                            expire daily. If the token is stale, we fall
                            through automatically (no manual intervention).
  2. GROWW_TOTP_SECRET   — base32 only (A-Z, 2-7). Generates a fresh access
                            token on each call → no daily login required.
  3. GROWW_API_SECRET    — needs daily web approval; last resort.

Each path is validated with a cheap `get_user_profile()` probe. If the call
raises GrowwAPIAuthenticationException, that path is skipped and the next
one is tried. If all paths fail, the most informative error is surfaced.

The validated client is cached at module level so the probe only runs once
per process. Call `reset_client()` to force a re-auth (e.g. after rotating
credentials in .env).
"""
from __future__ import annotations
import logging
import re
from typing import Optional

import pyotp
from growwapi import GrowwAPI
from growwapi.groww.exceptions import (
    GrowwAPIAuthenticationException,
    GrowwAPIAuthorisationException,
    GrowwAPIException,
)

from config import cfg

log = logging.getLogger(__name__)

_BASE32_RE = re.compile(r"^[A-Za-z2-7]+=*$")

# Module-level cache so we only auth once per process.
_cached_client: Optional[GrowwAPI] = None


def _looks_like_base32(s: str) -> bool:
    return bool(s) and bool(_BASE32_RE.fullmatch(s.strip()))


def _probe(client: GrowwAPI) -> None:
    """Cheap auth check: fetch user profile. Raises if token is bad.

    Raises GrowwAPIAuthenticationException on auth failure (any reason —
    expired, invalid, revoked). Other exceptions bubble up unchanged.
    """
    client.get_user_profile()  # tiny user-scoped call, requires valid auth


def _try_access_token() -> Optional[GrowwAPI]:
    """Path 1: pre-generated access token. Returns None if not set or stale."""
    if not cfg.access_token:
        return None
    try:
        client = GrowwAPI(cfg.access_token.strip())
        _probe(client)
        log.info("Auth OK via GROWW_ACCESS_TOKEN.")
        return client
    except (GrowwAPIAuthenticationException, GrowwAPIAuthorisationException) as e:
        log.warning("GROWW_ACCESS_TOKEN failed (%s) — falling back.", type(e).__name__)
        return None


def _try_totp() -> Optional[GrowwAPI]:
    """Path 2: API key + TOTP base32 seed. Returns None if not configured."""
    if not (cfg.api_key and cfg.totp_secret and _looks_like_base32(cfg.totp_secret)):
        return None
    try:
        totp = pyotp.TOTP(cfg.totp_secret.strip()).now()
        access_token = GrowwAPI.get_access_token(api_key=cfg.api_key, totp=totp)
        client = GrowwAPI(access_token)
        _probe(client)
        log.info("Auth OK via API key + TOTP.")
        return client
    except (GrowwAPIAuthenticationException, GrowwAPIAuthorisationException) as e:
        log.warning("API key + TOTP failed (%s) — falling back.", type(e).__name__)
        return None


def _try_api_secret() -> Optional[GrowwAPI]:
    """Path 3: API key + secret (requires daily web approval)."""
    if not (cfg.api_key and cfg.api_secret):
        return None
    try:
        access_token = GrowwAPI.get_access_token(
            api_key=cfg.api_key, secret=cfg.api_secret
        )
        client = GrowwAPI(access_token)
        _probe(client)
        log.info("Auth OK via API key + secret.")
        return client
    except (GrowwAPIAuthenticationException, GrowwAPIAuthorisationException) as e:
        log.warning("API key + secret failed (%s) — no fallback left.", type(e).__name__)
        return None


def _diagnose_missing() -> str:
    """Build a precise message about what's missing/broken in .env."""
    issues = []
    if cfg.access_token:
        issues.append("GROWW_ACCESS_TOKEN is set but expired or invalid")
    else:
        issues.append("GROWW_ACCESS_TOKEN not set")

    if not cfg.api_key:
        issues.append("GROWW_API_KEY not set (needed for TOTP / secret fallback)")
    else:
        if cfg.totp_secret and not _looks_like_base32(cfg.totp_secret):
            issues.append(
                "GROWW_TOTP_SECRET is set but is NOT valid base32 — only "
                "uppercase A-Z and digits 2-7 are allowed (no 0, 1, 8, 9, "
                "no spaces, no special chars)"
            )
        elif not cfg.totp_secret:
            issues.append("GROWW_TOTP_SECRET not set")
        if not cfg.api_secret:
            issues.append("GROWW_API_SECRET not set")
    return "; ".join(issues)


def reset_client() -> None:
    """Drop the cached client. Next get_client() call re-authenticates.

    Call this after rotating credentials in .env (or after a known auth
    failure mid-session)."""
    global _cached_client
    _cached_client = None


def get_client() -> GrowwAPI:
    """Returns an authenticated GrowwAPI client.

    Tries each credential path in order, skipping any that fails an auth
    probe. Result is cached for the process lifetime — call reset_client()
    to force a refresh."""
    global _cached_client
    if _cached_client is not None:
        return _cached_client

    for path_fn in (_try_access_token, _try_totp, _try_api_secret):
        client = path_fn()
        if client is not None:
            _cached_client = client
            return client

    raise RuntimeError(
        "Groww authentication failed on all configured paths.\n  "
        + _diagnose_missing()
        + "\nFix: open the dashboard → Settings → Broker · Groww, paste a "
          "fresh access token OR an API key + base32 TOTP secret, save, "
          "then restart."
    )
