# Assets

These three PNGs are **placeholder 1×1 dark-blue pixels** to keep the Expo
build from failing on first install. Replace them before submitting to
the App Store / Play Store.

| File | Final size | Purpose |
|---|---|---|
| `icon.png` | 1024 × 1024 | App icon (iOS + Android non-adaptive fallback) |
| `splash.png` | 1284 × 2778 (or any 9:19.5 ratio) | iOS splash + Android splash |
| `adaptive-icon.png` | 1024 × 1024, foreground centered with safe-zone padding | Android adaptive icon foreground (background is set to `#0a0e1a` in app.json) |

## Quick way to generate from the desktop logo

The desktop dashboard uses a `▶` glyph as its logo (see `terminal.py`'s
`.brand-bar` styling). To match:

1. Open Figma / Sketch / any tool
2. Create a 1024 × 1024 canvas, fill `#0a0e1a` (matches `--bg-base` in dark theme)
3. Center a `▶` glyph at ~500pt, fill with the indigo `#6366f1`
4. Export as `icon.png`
5. Repeat at 1284 × 2778 for `splash.png`
6. For `adaptive-icon.png`, render the same glyph but with 30% padding on
   all sides (Android crops adaptive icons into circles/squircles/etc.)

Or use an online "expo icon generator" service like `expo-icon-generator`
or `easyappicon.com`.
