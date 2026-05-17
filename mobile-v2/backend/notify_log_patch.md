# `notify.py` opt-in patch — log every sent Telegram message to disk

The mobile app's **Today tab** has a "Recent alerts" feed that mirrors
your Telegram bot messages in-app. For it to actually show data, the
backend needs to log each `notify.send()` call to a JSON file.

This is a **3-line change to `notify.py`**. Apply it only when you want
the alerts feed populated; the mobile app already handles the "log
file doesn't exist" case gracefully.

## The patch

Open `E:\grow algo\notify.py` and find the `send()` function (around
line 42). It currently looks like this:

```python
def send(text: str, *, parse_mode: str = "HTML") -> bool:
    """Send a Telegram message. Returns True on success, False otherwise.

    Never raises. Use this on hot paths (live runner) — it's safe.
    ...
    """
    if not is_configured():
        return False
    try:
        url = f"https://api.telegram.org/bot{_TOKEN}/sendMessage"
        ...
```

Add the following block **immediately after the docstring**, before
the `if not is_configured()` check:

```python
    # Persist for the mobile-v2 /api/alerts/recent endpoint.
    # Cheap append-only JSON; capped to last 200 entries.
    try:
        import json as _json
        from pathlib import Path as _Path
        from datetime import datetime as _dt
        _store = _Path(__file__).parent / "data_cache" / "notify_log.json"
        _store.parent.mkdir(parents=True, exist_ok=True)
        _entries: list = []
        if _store.exists():
            try: _entries = _json.loads(_store.read_text())
            except Exception: _entries = []
        # Classify the alert type from the leading emoji
        _typ = ("entry" if "🟢" in text and "ENTRY" in text
                else "exit" if "EXIT" in text
                else "halt" if "🛑" in text or "HALTED" in text
                else "event" if "📅" in text
                else "test" if "✅" in text
                else "error")
        # Try to extract day P&L from the message tail
        _day_pnl = None
        if "Day P&L:" in text:
            try:
                _frag = text.split("Day P&L:")[1].split()[0]
                _day_pnl = float(_frag.replace("₹","").replace(",","").replace("+",""))
            except Exception: pass
        _entries.append({
            "ts": _dt.now().isoformat(timespec="seconds"),
            "type": _typ,
            "text": text.replace("<b>","").replace("</b>","").replace("<code>","").replace("</code>",""),
            **({"day_pnl": _day_pnl} if _day_pnl is not None else {}),
        })
        _store.write_text(_json.dumps(_entries[-200:], indent=2))
    except Exception:
        pass   # never let logging break notification sends
```

## What this does

- Every call to `send()` (which is what `notify_entry`, `notify_exit`,
  `notify_halt`, `notify_error`, `notify_event_day_skip`, `notify_test`
  all funnel through) gets appended to `data_cache/notify_log.json`.
- The file is capped to the last 200 entries — old alerts roll off.
- Failures are silent — logging never blocks the trading loop.
- The mobile addon endpoint `/api/alerts/recent` reads this file when
  the mobile Today tab polls.

## Reverting

Just delete the block you added. The desktop runner, dashboard, and
Telegram bot keep working — only the mobile alerts feed will go back
to its "no alerts logged yet" empty state.

## Verification

After applying:

```bash
python -c "import notify; notify.notify_test()"
cat data_cache/notify_log.json
```

You should see one entry with `"type": "test"` and the message text.

Then open the mobile app's Today tab → "Recent alerts" → pull to refresh.
