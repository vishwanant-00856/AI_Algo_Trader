// Color tokens matching the desktop terminal (dark default; light variant included)
export const dark = {
  bgBase: '#0a0e1a',
  bgCard: '#131829',
  bgCard2: '#1a2036',
  border: '#232a47',
  borderSoft: '#1e2540',
  text: '#f3f5fc',
  textStrong: '#ffffff',
  textDim: '#94a3b8',
  textMute: '#64748b',
  primary: '#6366f1',
  primaryAlt: '#8b5cf6',
  green: '#22c55e',
  red: '#ef4444',
  amber: '#f59e0b',
  greenSoft: 'rgba(34,197,94,0.15)',
  redSoft: 'rgba(239,68,68,0.15)',
  amberSoft: 'rgba(245,158,11,0.15)',
  primarySoft: 'rgba(99,102,241,0.15)',
};

export const light = {
  bgBase: '#f7f8fb',
  bgCard: '#ffffff',
  bgCard2: '#f1f3f8',
  border: '#d8dde8',
  borderSoft: '#e7eaf2',
  text: '#0f172a',
  textStrong: '#020617',
  textDim: '#475569',
  textMute: '#94a3b8',
  primary: '#5048e5',
  primaryAlt: '#7c3aed',
  green: '#16a34a',
  red: '#dc2626',
  amber: '#d97706',
  greenSoft: 'rgba(22,163,74,0.10)',
  redSoft: 'rgba(220,38,38,0.10)',
  amberSoft: 'rgba(217,119,6,0.12)',
  primarySoft: 'rgba(80,72,229,0.10)',
};

export type Theme = typeof dark;

export const radius = { sm: 6, md: 10, lg: 14, pill: 999 };
export const space = { xs: 4, sm: 8, md: 12, lg: 16, xl: 24, xxl: 32 };
export const fontSize = { xs: 11, sm: 13, md: 15, lg: 17, xl: 20, xxl: 28 };
export const fontWeight = {
  regular: '400' as const,
  medium: '500' as const,
  semibold: '600' as const,
  bold: '700' as const,
  extrabold: '800' as const,
};
