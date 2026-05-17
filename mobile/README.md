# The Terminal — Mobile (React Native + Expo)

iOS / Android companion app for **The Terminal**.

Talks to the Python backend (`api.py`) — same JSON API works for desktop, web, and mobile clients.

## What's in this round

5 screens:
- **Live** — runner status, position, today's P&L, log tail, kill-switch, start/stop
- **Setup** — full strategy + risk + cost config, run backtests
- **Results** — backtest KPIs (Net P&L, Win Rate, Sharpe, Max DD, etc.)
- **T-Agent** — Claude-powered strategy chat with streaming (SSE)
- **Settings** — API URL/token, account info, theme toggle

## Prerequisites

- Node.js 18+ and npm
- Expo Go app on your phone ([App Store](https://apps.apple.com/app/expo-go/id982107779) / [Play](https://play.google.com/store/apps/details?id=host.exp.exponent))
- Python backend running (`python api.py` from repo root)

## First-time setup

```bash
cd mobile
npm install
```

## Running the backend

From the **repo root** (one terminal):

```bash
# Set a strong API token in .env first:
#   python -c "import secrets; print(secrets.token_urlsafe(32))"
# Then paste it as TERMINAL_API_TOKEN=... in .env

python api.py
# ⇒ http://0.0.0.0:8000  (and http://YOUR_LAN_IP:8000 from phone)
```

API docs live at http://localhost:8000/docs

## Running the mobile app

From `mobile/` (second terminal):

```bash
npm start
```

Scan the QR code with **Expo Go** (Android) or **Camera** (iOS).

### First launch on the device

1. Open the **Settings** tab
2. Set **Base URL** to `http://YOUR_LAN_IP:8000`
   (Find your LAN IP: Windows `ipconfig`, Mac/Linux `ifconfig` — typically 192.168.x.x)
3. Paste the **API Token** from `.env` (`TERMINAL_API_TOKEN`)
4. Tap **Save**
5. Bottom of screen → **API health: ● Online** confirms connection

Now the other tabs work.

## Architecture

```
[ Mobile (Expo)         ]   ←→ HTTPS / WS  →   [ FastAPI (api.py)        ]
[ React Native screens  ]                       [ wraps:                  ]
[ Zustand state         ]                       [   strategy.py           ]
[ Axios + SSE streaming ]                       [   backtest.py           ]
                                                [   executor.py           ]
                                                [   ai_assistant.py       ]
                                                [   data.py / auth.py     ]
                                                [   leaderboard, deploy   ]
                                                [   main.py (live runner) ]
                                                                 ↓
                                                [ Groww · Anthropic · SQLite ]
```

## What's next (round 2)

Screens to build next:
- **Chart** — candlestick + indicators (TradingView Lightweight Charts via `react-native-wagmi-charts` or webview)
- **Trades** — full filterable trade table
- **Compare** — multi-strategy side-by-side
- **Robustness** — param sweep
- **Options Chain** — live chain
- **History** — leaderboard
- **Deploy** — pre-flight gates
- **Builder** — node-flow visual

## Sideloading (no App Store)

For personal use only — keep it sideloaded:

- **Android**: build with `eas build --profile preview --platform android` → install the APK
- **iOS**: build with `eas build --profile preview --platform ios` → distribute via TestFlight (requires Apple Developer account, $99/yr) OR sideload via Sideloadly/AltStore (no developer account needed)

For now Expo Go is enough for testing — the app reloads instantly when you save.

## Known limitations (this round)

- Charts not yet rendered (text-only KPIs in Results)
- AI chat doesn't yet parse plugin/order artifacts (those work via desktop)
- No push notifications yet (next round — for trade open/close/kill events)
- Date inputs are plain text (YYYY-MM-DD) — proper date picker next round
