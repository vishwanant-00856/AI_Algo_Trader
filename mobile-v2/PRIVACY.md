# Privacy Policy — The Terminal

_Last updated: 2026_

The Terminal is a personal trading-research app that connects to **your own
backend** (the desktop trading terminal you run on your own machine) and to
**your own Groww broker account**. This document describes exactly what data
the mobile app handles and what it does (and does not do) with it.

## Data the app stores on your device

| Data | Where | Purpose |
|---|---|---|
| Backend API URL | Encrypted device keychain via `AsyncStorage` | Lets the app talk to your desktop |
| `TERMINAL_API_TOKEN` | Encrypted device keychain via `AsyncStorage` | Auth header for backend requests |
| Theme preference | Same | UI: dark / light / system |
| Last-selected preset ID | Same | Restore on next launch |

These values **never leave your device** except as outbound HTTP requests to
the backend URL you configure. The app does not have a server of its own.

## Data the app sends to your backend

The app sends standard REST requests to your backend on these endpoints:

- `GET /api/health`, `/api/account`, `/api/live/state`, `/api/live/log`
- `POST /api/backtest/run`
- `POST /api/deploy/killswitch/{arm,disarm}`
- (Optional) `POST /api/presets/save`, `POST /api/notify/test`,
  `GET /api/alerts/recent`

Every request includes the `X-API-Token` header you configured. No data is
sent to any other server.

## Third-party services and SDKs

**None.** The app does not embed any analytics SDK, crash-reporter, ad
network, or telemetry framework. Specifically, no Firebase, no Google
Analytics, no Sentry, no Crashlytics, no Facebook SDK, no AppsFlyer.

## Permissions

| Platform | Permission | Why |
|---|---|---|
| iOS | `NSFaceIDUsageDescription` | Confirm with Face ID before halting the trading bot |
| Android | `USE_BIOMETRIC`, `USE_FINGERPRINT` | Same — biometric confirm on HALT button |
| Both | `INTERNET` | Communicate with your backend |

No microphone, camera, location, contacts, photo library, or push token
access.

## Children

This app is not directed at children. It is a personal trading-research
tool for adults running their own algo trading. Apple rating: 17+.

## Changes

When this policy changes, the updated version is published in the app's
About screen and at the URL declared in the store listings.

## Contact

Email: anant.vishwakarma@metalpower.net
