"""Indian market event calendar — block fresh entries on high-volatility days.

These are days where the algo SHOULD NOT initiate new positions because
the market is dominated by event-driven moves that systematic strategies
are not built to handle:

  - RBI MPC policy days (rate decisions; happens every ~6 weeks)
  - Indian Union Budget day (Feb 1 most years)
  - Fed FOMC meeting decisions (Indian markets react overnight)
  - Indian general election result days

Existing positions still exit normally — the kill is for FRESH entries only.
This is a static list updated once per year. For most retail algo traders
this is more honest than dynamic event detection, which is hard to get right.

Add new event dates by editing the EVENT_DATES dict below.

Usage:
    from events import is_event_day, get_event_for
    if is_event_day(now):
        info = get_event_for(now)  # returns dict with 'name', 'severity'
        # → block new entries; let existing positions run their exits
"""
from __future__ import annotations
from datetime import date, datetime
from typing import Optional


# --------------------------------------------------------------------------- calendar
# severity: "critical" (always block), "high" (block unless override), "info" (notify only)
# Update this list when new dates are scheduled.
EVENT_DATES: dict[date, dict] = {
    # ===== 2026 RBI MPC dates (provisional — verify against rbi.org.in) =====
    date(2026, 2,  6): {"name": "RBI MPC", "severity": "critical"},
    date(2026, 4,  3): {"name": "RBI MPC", "severity": "critical"},
    date(2026, 6,  5): {"name": "RBI MPC", "severity": "critical"},
    date(2026, 8,  7): {"name": "RBI MPC", "severity": "critical"},
    date(2026, 10, 9): {"name": "RBI MPC", "severity": "critical"},
    date(2026, 12, 4): {"name": "RBI MPC", "severity": "critical"},

    # ===== 2026 Indian Union Budget =====
    date(2026, 2, 1): {"name": "Union Budget", "severity": "critical"},

    # ===== 2026 Fed FOMC dates (US-side; Indian markets react next day) =====
    date(2026, 1, 28): {"name": "Fed FOMC", "severity": "high"},
    date(2026, 3, 18): {"name": "Fed FOMC", "severity": "high"},
    date(2026, 4, 29): {"name": "Fed FOMC", "severity": "high"},
    date(2026, 6, 17): {"name": "Fed FOMC", "severity": "high"},
    date(2026, 7, 29): {"name": "Fed FOMC", "severity": "high"},
    date(2026, 9, 16): {"name": "Fed FOMC", "severity": "high"},
    date(2026, 11, 4): {"name": "Fed FOMC", "severity": "high"},
    date(2026, 12, 9): {"name": "Fed FOMC", "severity": "high"},
}


# --------------------------------------------------------------------------- public API
def is_event_day(when: datetime | date) -> bool:
    """True if the given date has a scheduled critical/high-severity event."""
    d = when.date() if isinstance(when, datetime) else when
    return d in EVENT_DATES


def get_event_for(when: datetime | date) -> Optional[dict]:
    """Return the event dict for the given date, or None."""
    d = when.date() if isinstance(when, datetime) else when
    return EVENT_DATES.get(d)


def upcoming_events(from_date: date | None = None, days: int = 14) -> list[tuple[date, dict]]:
    """List events in the next `days` days. Useful for the Live tab heads-up."""
    if from_date is None:
        from_date = date.today()
    out: list[tuple[date, dict]] = []
    for d, info in EVENT_DATES.items():
        if d >= from_date and (d - from_date).days <= days:
            out.append((d, info))
    out.sort(key=lambda x: x[0])
    return out


def should_block_entry(when: datetime | date, allow_high: bool = False) -> tuple[bool, str]:
    """Should the live runner block a new entry right now?

    Args:
        when : timestamp of the entry attempt
        allow_high : if True, only "critical" events block; "high" allowed.

    Returns: (should_block, reason_string).
    """
    info = get_event_for(when)
    if not info:
        return False, ""
    sev = info.get("severity", "info")
    if sev == "critical":
        return True, f"event day — {info['name']} (critical)"
    if sev == "high" and not allow_high:
        return True, f"event day — {info['name']} (high severity)"
    return False, ""
