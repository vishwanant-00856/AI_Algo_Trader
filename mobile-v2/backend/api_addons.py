"""Mobile-v2 backend addons — opt-in extensions for the existing api.py.

The user explicitly does not want api.py edited. So these three small
endpoints — needed by the mobile app — live here as a standalone
FastAPI APIRouter. The user mounts them with ONE line in api.py
whenever they're ready:

    from mobile_v2.backend.api_addons import router as mobile_router
    app.include_router(mobile_router, prefix="/api")

If they never mount it, the mobile app degrades gracefully:
  - presets/save → mobile shows "feature requires backend addon"
  - notify/test → toast "endpoint not enabled"
  - alerts/recent → empty state "no alerts logged yet"

Endpoints provided:
    POST /presets/save     — persist a preset to disk
    POST /notify/test      — fire notify.notify_test()
    GET  /alerts/recent    — read data_cache/notify_log.json (last N entries)

For /alerts/recent to return real data, the user also needs to apply
notify_log_patch.md (a 3-line change to notify.py:send()) to start
writing the log file. Until they do, the endpoint returns [] and the
mobile UI shows an empty state.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

# Add parent project to sys.path so we can import its modules without
# editing them or making this addon a package member of the parent.
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent      # mobile-v2/backend → mobile-v2 → project
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


router = APIRouter()

# ──────────────────────────────────────────────────────────────────────────────
# Auth helper — same model as api.py (X-API-Token header against
# TERMINAL_API_TOKEN env var). If api.py mounts this router with its own
# dependency chain, that auth applies too — this is belt-and-braces.
# ──────────────────────────────────────────────────────────────────────────────

def _check_auth(x_api_token: Optional[str]) -> None:
    expected = os.getenv("TERMINAL_API_TOKEN", "").strip()
    if expected and (x_api_token or "").strip() != expected:
        raise HTTPException(status_code=401, detail="invalid X-API-Token")


# ──────────────────────────────────────────────────────────────────────────────
# 1. POST /presets/save
# ──────────────────────────────────────────────────────────────────────────────

class PresetSaveRequest(BaseModel):
    label: str
    params: dict[str, Any]
    bt_config: dict[str, Any]


@router.post("/presets/save")
def save_preset(
    req: PresetSaveRequest,
    x_api_token: Optional[str] = Header(default=None, alias="X-API-Token"),
) -> dict[str, Any]:
    _check_auth(x_api_token)
    # The desktop project already has a presets module; we use its
    # persistence helper if available, otherwise fall through to a
    # simple JSON file at data_cache/mobile_presets.json.
    try:
        import presets as _presets        # type: ignore[import]
        if hasattr(_presets, "save"):
            pid = _presets.save(label=req.label, params=req.params, bt_config=req.bt_config)
            return {"id": str(pid), "label": req.label}
    except Exception:
        pass

    # Fallback — write to a JSON file
    store = _PROJECT_ROOT / "data_cache" / "mobile_presets.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    if store.exists():
        try:
            data = json.loads(store.read_text())
        except Exception:
            data = []
    else:
        data = []
    pid = f"p{int(datetime.now().timestamp())}"
    data.append({
        "id": pid,
        "label": req.label,
        "params": req.params,
        "bt_config": req.bt_config,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    })
    store.write_text(json.dumps(data, indent=2))
    return {"id": pid, "label": req.label, "store": str(store)}


# ──────────────────────────────────────────────────────────────────────────────
# 2. POST /notify/test
# ──────────────────────────────────────────────────────────────────────────────

@router.post("/notify/test")
def notify_test(
    x_api_token: Optional[str] = Header(default=None, alias="X-API-Token"),
) -> dict[str, Any]:
    _check_auth(x_api_token)
    try:
        import notify as _notify       # type: ignore[import]
        ok = _notify.notify_test()
        return {"sent": bool(ok), "configured": _notify.is_configured()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"notify import failed: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# 3. GET /alerts/recent
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/alerts/recent")
def alerts_recent(
    limit: int = 50,
    x_api_token: Optional[str] = Header(default=None, alias="X-API-Token"),
) -> dict[str, Any]:
    _check_auth(x_api_token)
    log_path = _PROJECT_ROOT / "data_cache" / "notify_log.json"
    if not log_path.exists():
        # Patch not applied — return empty alerts gracefully.
        return {"alerts": [], "log_path": str(log_path), "patch_applied": False}
    try:
        all_entries = json.loads(log_path.read_text())
        if not isinstance(all_entries, list):
            all_entries = []
    except Exception:
        all_entries = []
    # Newest first, cap to limit
    cap = max(1, min(int(limit), 200))
    return {
        "alerts": list(reversed(all_entries))[:cap],
        "log_path": str(log_path),
        "patch_applied": True,
    }
