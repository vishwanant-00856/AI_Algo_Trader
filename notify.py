"""Telegram bot notifications — free, simple, instant.

For a retail algo trader, "watch the dashboard" doesn't scale. You need:
  - Phone notification when an entry fires (so you know the bot is alive)
  - Phone notification when an exit fires (and the P&L)
  - URGENT notification on errors / kill-switch / daily-cap-hit

Setup:
  1. Talk to @BotFather on Telegram, create a bot, get a token
  2. Talk to your bot once (any message) so it can DM you
  3. Get your chat_id by visiting:
       https://api.telegram.org/bot<TOKEN>/getUpdates
     Look for "chat":{"id":...}
  4. Add to .env:
       TELEGRAM_BOT_TOKEN=123456:ABC...
       TELEGRAM_CHAT_ID=987654321

That's it. The functions below silently no-op if the config is missing,
so the bot keeps running even if Telegram is down or unset.

Sends are best-effort: errors are logged but never raised. The trading
loop must never crash because a notification failed.
"""
from __future__ import annotations
import logging
import os
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)

# Read at import time; cached for the process. Safe — only checked on send.
_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip()


def is_configured() -> bool:
    """True if both bot token and chat id are set."""
    return bool(_TOKEN and _CHAT)


def send(text: str, *, parse_mode: str = "HTML") -> bool:
    """Send a Telegram message. Returns True on success, False otherwise.

    Never raises. Use this on hot paths (live runner) — it's safe.

    Args:
        text       : message body. HTML escapes recommended.
        parse_mode : "HTML" | "MarkdownV2" | "" for plain text
    """
    if not is_configured():
        return False
    try:
        url = f"https://api.telegram.org/bot{_TOKEN}/sendMessage"
        data = {
            "chat_id": _CHAT,
            "text": text[:4096],          # Telegram cap
        }
        if parse_mode:
            data["parse_mode"] = parse_mode
        body = urllib.parse.urlencode(data).encode()
        req = urllib.request.Request(url, data=body, method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= resp.status < 300
    except Exception as e:
        log.warning("Telegram send failed: %s", e)
        return False


# --------------------------------------------------------------------------- prebuilt notifications
def notify_entry(*, side: str, symbol: str, qty: int, premium: float, strike: float = 0) -> None:
    """Compose + send entry notification."""
    msg = (
        f"🟢 <b>ENTRY</b>\n"
        f"<b>{side}</b> {qty} × <code>{symbol}</code>\n"
        f"Premium: ₹{premium:.2f}"
    )
    if strike:
        msg += f"  Strike: {strike:.0f}"
    send(msg)


def notify_exit(*, symbol: str, qty: int, exit_premium: float,
                 pnl: float, reason: str, day_pnl: float | None = None) -> None:
    """Compose + send exit notification with P&L."""
    arrow = "🟢" if pnl > 0 else "🔴"
    msg = (
        f"{arrow} <b>EXIT</b>  ({reason})\n"
        f"<code>{symbol}</code>  qty {qty}  exit ₹{exit_premium:.2f}\n"
        f"Trade P&L: <b>₹{pnl:+,.0f}</b>"
    )
    if day_pnl is not None:
        msg += f"\nDay P&L: ₹{day_pnl:+,.0f}"
    send(msg)


def notify_halt(*, reason: str, day_pnl: float | None = None) -> None:
    """Critical alert — runner halted (daily cap, streak, kill switch, etc.)."""
    msg = f"🛑 <b>BOT HALTED</b>\n{reason}"
    if day_pnl is not None:
        msg += f"\nDay P&L: ₹{day_pnl:+,.0f}"
    send(msg)


def notify_error(*, where: str, exc: Exception) -> None:
    """Runner-level error notification."""
    msg = f"⚠️ <b>ERROR in {where}</b>\n<code>{type(exc).__name__}: {exc}</code>"
    send(msg)


def notify_event_day_skip(*, event_name: str, severity: str) -> None:
    """Sent once per event day when the runner skips entries."""
    send(f"📅 <b>Event day — entries blocked</b>\n{event_name} ({severity})")


def notify_test() -> bool:
    """Send a connectivity test message. Returns True on success."""
    return send("✅ Terminal bot connected — notifications are working.")
