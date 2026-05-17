/**
 * Design tokens — single source of truth for the entire mobile-v2 app.
 *
 * Mirrors the desktop terminal's CSS variables exactly (see `terminal.py`
 * THEME_DARK / THEME_LIGHT) so the two surfaces feel like one product.
 *
 * Hard rule: no screen/component imports raw colors or sizes. Every
 * style value comes from this file, via the `useTheme()` hook.
 */
import type { TextStyle, ViewStyle } from "react-native";

// ──────────────────────────────────────────────────────────────────────────────
// Spacing — 8px-baseline grid. xs=4, sm=8, md=12, lg=16, xl=24, xxl=32.
// ──────────────────────────────────────────────────────────────────────────────
export const spacing = {
  xs: 4,
  sm: 8,
  md: 12,
  lg: 16,
  xl: 24,
  xxl: 32,
  xxxl: 48,
} as const;

// ──────────────────────────────────────────────────────────────────────────────
// Radii
// ──────────────────────────────────────────────────────────────────────────────
export const radius = {
  sm: 6,
  md: 10,
  lg: 14,
  xl: 20,
  pill: 999,
} as const;

// ──────────────────────────────────────────────────────────────────────────────
// Motion
// ──────────────────────────────────────────────────────────────────────────────
export const motion = {
  fast: 120,    // ms
  medium: 200,  // ms
  slow: 320,    // ms
} as const;

// ──────────────────────────────────────────────────────────────────────────────
// Type — semantic roles. Always reference a role, never raw font-size.
// ──────────────────────────────────────────────────────────────────────────────
export const type = {
  display: {
    fontFamily: "System",
    fontSize: 36,
    fontWeight: "700",
    letterSpacing: -0.6,
  } satisfies TextStyle,
  headline: {
    fontFamily: "System",
    fontSize: 22,
    fontWeight: "700",
    letterSpacing: -0.3,
  } satisfies TextStyle,
  title: {
    fontFamily: "System",
    fontSize: 17,
    fontWeight: "600",
  } satisfies TextStyle,
  body: {
    fontFamily: "System",
    fontSize: 15,
    fontWeight: "400",
    lineHeight: 22,
  } satisfies TextStyle,
  bodyMuted: {
    fontFamily: "System",
    fontSize: 15,
    fontWeight: "400",
    lineHeight: 22,
  } satisfies TextStyle,
  caption: {
    fontFamily: "System",
    fontSize: 12,
    fontWeight: "700",
    letterSpacing: 1.2,
    textTransform: "uppercase" as const,
  } satisfies TextStyle,
  mono: {
    // iOS: SF Mono · Android: monospace. RN picks per-platform automatically
    // when font-family is undefined and we use a monospace-implying flag.
    fontFamily: "Courier",
    fontSize: 15,
    fontWeight: "500",
  } satisfies TextStyle,
} as const;

// ──────────────────────────────────────────────────────────────────────────────
// Themes — dark (default) + light. Values pulled from terminal.py THEME_DARK
// and THEME_LIGHT exactly so brand consistency holds across surfaces.
// ──────────────────────────────────────────────────────────────────────────────
export interface ThemeColors {
  bg: string;
  surface: string;
  surfaceAlt: string;
  border: string;
  borderStrong: string;
  text: string;
  textStrong: string;
  textDim: string;
  textMute: string;
  primary: string;
  primarySoft: string;     // rgba indigo low-alpha for tints
  green: string;
  greenSoft: string;
  red: string;
  redSoft: string;
  amber: string;
  amberSoft: string;
  overlay: string;         // sheet/dialog backdrop
}

export const darkColors: ThemeColors = {
  bg:          "#0a0e1a",
  surface:     "#131829",
  surfaceAlt:  "#1a2036",
  border:      "#1e2540",
  borderStrong:"#232a47",
  text:        "#f3f5fc",
  textStrong:  "#ffffff",
  textDim:     "#94a3b8",
  textMute:    "#64748b",
  primary:     "#6366f1",
  primarySoft: "rgba(99,102,241,0.14)",
  green:       "#22c55e",
  greenSoft:   "rgba(34,197,94,0.16)",
  red:         "#ef4444",
  redSoft:     "rgba(239,68,68,0.16)",
  amber:       "#f59e0b",
  amberSoft:   "rgba(245,158,11,0.16)",
  overlay:     "rgba(10,14,26,0.78)",
};

export const lightColors: ThemeColors = {
  bg:          "#f3f5fa",
  surface:     "#ffffff",
  surfaceAlt:  "#e9edf5",
  border:      "#d6dce8",
  borderStrong:"#bcc4d4",
  text:        "#0b1220",
  textStrong:  "#000000",
  textDim:     "#334155",
  textMute:    "#475569",
  primary:     "#4338ca",
  primarySoft: "rgba(67,56,202,0.10)",
  green:       "#15803d",
  greenSoft:   "rgba(21,128,61,0.12)",
  red:         "#b91c1c",
  redSoft:     "rgba(185,28,28,0.12)",
  amber:       "#b45309",
  amberSoft:   "rgba(180,83,9,0.12)",
  overlay:     "rgba(15,23,42,0.55)",
};

// ──────────────────────────────────────────────────────────────────────────────
// Elevation — three semantic levels. RN shadow API differs per platform; this
// returns a single object that works on both (iOS uses shadow*, Android uses
// elevation; we set both).
// ──────────────────────────────────────────────────────────────────────────────
export type Elevation = "flat" | "raised" | "floating";

export function elevation(level: Elevation): ViewStyle {
  if (level === "flat") return {};
  if (level === "raised") {
    return {
      shadowColor: "#000",
      shadowOffset: { width: 0, height: 1 },
      shadowOpacity: 0.06,
      shadowRadius: 4,
      elevation: 1,
    };
  }
  // floating (sheets, FABs)
  return {
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.18,
    shadowRadius: 16,
    elevation: 8,
  };
}

// Public theme bundle
export interface Theme {
  name: "dark" | "light";
  colors: ThemeColors;
  spacing: typeof spacing;
  radius: typeof radius;
  type: typeof type;
  motion: typeof motion;
  elevation: typeof elevation;
}

export const darkTheme: Theme = {
  name: "dark",
  colors: darkColors,
  spacing,
  radius,
  type,
  motion,
  elevation,
};

export const lightTheme: Theme = {
  name: "light",
  colors: lightColors,
  spacing,
  radius,
  type,
  motion,
  elevation,
};
