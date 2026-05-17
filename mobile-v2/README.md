# The Terminal — Mobile (iOS + Android)

Mobile companion app for the desktop algo-trading terminal. Built with
**Expo SDK 51 + React Native + TypeScript**. Fresh scaffold — does not
share code with the older `../mobile/` folder.

## Folder layout

```
mobile-v2/
├── App.tsx                 # 3-tab navigator (Today / Research / More)
├── app.json                # Expo config — bundle IDs, perms, icons
├── eas.json                # EAS Build profiles (dev / preview / prod)
├── package.json            # deps pinned to Expo SDK 51
├── tsconfig.json
├── PRIVACY.md              # source for the store privacy policy page
├── assets/
│   ├── icon.png            # 1024×1024 (TODO — generate from logo)
│   ├── splash.png          # 1284×2778 (TODO)
│   └── adaptive-icon.png   # Android adaptive (TODO)
├── backend/
│   ├── api_addons.py       # Opt-in FastAPI router for 3 mobile endpoints
│   └── notify_log_patch.md # Optional 3-line patch to notify.py
└── src/
    ├── theme/{tokens,useTheme}.ts            # design tokens (matches desktop)
    ├── components/                            # 13 reusable UI primitives
    ├── screens/{Today,Research,More}.tsx     # 3 main screens
    ├── api/client.ts                          # axios + typed wrappers
    ├── store/useAppStore.ts                   # Zustand persistent state
    └── hooks/{useLiveState,useBiometric}.ts
```

## Hard constraint

**Nothing outside `mobile-v2/` gets edited.** The desktop project's
`api.py`, `notify.py`, `terminal.py`, etc. are consumed as a black-box
backend via HTTP. The optional `backend/api_addons.py` ships HERE; the
user mounts it in `api.py` themselves whenever they want extra endpoints.

## What it does (intentionally narrow scope)

1. **Today tab** — live P&L / position / runner status + biometric HALT
   button + Telegram-mirror alerts feed.
2. **Research tab** — quick backtest of a saved preset; KPIs + equity
   chart + last 10 trades.
3. **More tab** — backend connection settings, theme, test Telegram,
   about.

## What it deliberately doesn't do

- No Kronos forecasting (desktop only — model load is too heavy for phone).
- No strategy plugin editor.
- No live order entry (mobile *monitors and halts*; trade execution stays
  in the desktop runner).
- No walk-forward / strategy battle / regime tables (too dense for phone).
- No multi-leg recipe picker (trade detail shows recipe label but doesn't
  expose the choice — set it on desktop).

## Setup

```bash
cd "E:/grow algo/mobile-v2"
npm install            # or `yarn install`
npx expo start --tunnel
```

Open Expo Go on your phone, scan the QR code. The first launch lands on
the More tab — paste your backend's API URL (e.g. `http://192.168.1.42:8000`)
and the `TERMINAL_API_TOKEN` from your `.env`, then tap **Save**.

## Backend prerequisites

The desktop's `api.py` must be running. From the project root:

```bash
python api.py   # serves on http://0.0.0.0:8000
```

Three mobile features need optional addon endpoints. To enable them,
add this **one line** to your `api.py` (anywhere after `app = FastAPI()`):

```python
from mobile_v2.backend.api_addons import router as mobile_router
app.include_router(mobile_router, prefix="/api")
```

Endpoints added:
- `POST /api/presets/save` — save a preset from mobile
- `POST /api/notify/test`  — fire a Telegram test message
- `GET  /api/alerts/recent` — return last 50 alert log entries

For `/api/alerts/recent` to actually return alerts, also apply the
optional 3-line patch documented in `backend/notify_log_patch.md`.

Until you mount the addon, the mobile app degrades gracefully (Today
tab shows "no alerts logged yet", Save Preset button shows an error
toast, etc.).

## Building for stores

```bash
npm i -g eas-cli
eas login
eas build --profile preview --platform ios       # → TestFlight build
eas build --profile preview --platform android   # → signed AAB
```

For App Store / Play Store production submission see the plan file
`C:/Users/user/.claude/plans/unified-questing-crown.md` (Phase F).

## TypeScript

```bash
npm run typecheck
```

## License & disclaimer

This app is for **personal use against your own broker account**. It is
NOT a managed-funds product, NOT financial advice, and is NOT regulated
as an investment-advisor app. The app stores your API token locally on
the device and communicates only with the backend URL you configure —
no telemetry, no analytics, no third-party SDKs.
