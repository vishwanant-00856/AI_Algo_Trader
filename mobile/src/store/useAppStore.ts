import AsyncStorage from '@react-native-async-storage/async-storage';
import { create } from 'zustand';
import { persist, createJSONStorage } from 'zustand/middleware';

export type SetupConfig = {
  symbol: string;
  exchange: string;
  asset_class: 'options' | 'equity';
  interval: number;
  start_date: string; // YYYY-MM-DD
  end_date: string;
  strategies: string[];
  capital: number;
  daily_loss_cap: number;
  lot_size: number;
  strike_step: number;
  sl_pct: number;
  risk_per_trade_pct: number;
  max_position_pct: number;
  slippage_pct: number;
  cost_per_lot: number;
  iv: number;
  ema_fast: number;
  ema_slow: number;
  rsi_period: number;
  adx_min: number;
};

const today = new Date();
const sixtyAgo = new Date(Date.now() - 60 * 86400 * 1000);
const fmt = (d: Date) => d.toISOString().slice(0, 10);

const defaultSetup: SetupConfig = {
  symbol: 'NIFTY',
  exchange: 'NSE',
  asset_class: 'options',
  interval: 5,
  start_date: fmt(sixtyAgo),
  end_date: fmt(today),
  strategies: ['ema_cross'],
  capital: 100000,
  daily_loss_cap: 5000,
  lot_size: 75,
  strike_step: 50,
  sl_pct: 30,
  risk_per_trade_pct: 1,
  max_position_pct: 25,
  slippage_pct: 0.5,
  cost_per_lot: 60,
  iv: 0.15,
  ema_fast: 9,
  ema_slow: 21,
  rsi_period: 14,
  adx_min: 0,
};

type AppState = {
  apiBaseUrl: string;
  apiToken: string;
  theme: 'dark' | 'light';
  setup: SetupConfig;
  setApi: (url: string, token: string) => void;
  setTheme: (t: 'dark' | 'light') => void;
  setSetup: (patch: Partial<SetupConfig>) => void;
};

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      apiBaseUrl: 'http://192.168.0.108:8000',
      apiToken: '',
      theme: 'dark',
      setup: defaultSetup,
      setApi: (url, token) => set({ apiBaseUrl: url, apiToken: token }),
      setTheme: (t) => set({ theme: t }),
      setSetup: (patch) => set((s) => ({ setup: { ...s.setup, ...patch } })),
    }),
    { name: 'terminal-app', storage: createJSONStorage(() => AsyncStorage) }
  )
);
