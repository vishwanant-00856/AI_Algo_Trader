import axios, { AxiosInstance } from 'axios';
import { useAppStore } from '@/store/useAppStore';

let client: AxiosInstance | null = null;
let lastBase = '';
let lastToken = '';

export function api(): AxiosInstance {
  const { apiBaseUrl, apiToken } = useAppStore.getState();
  if (!client || apiBaseUrl !== lastBase || apiToken !== lastToken) {
    client = axios.create({
      baseURL: apiBaseUrl,
      timeout: 30000,
      headers: { 'X-API-Token': apiToken },
    });
    lastBase = apiBaseUrl;
    lastToken = apiToken;
  }
  return client;
}

// ----------- typed wrappers -----------

export type Stats = {
  trades: number; wins: number; losses: number;
  win_rate: number; net_pnl: number; sharpe: number; sortino: number;
  profit_factor: number; max_drawdown: number; max_drawdown_pct: number;
  cagr: number; return_on_capital_pct: number; expectancy: number;
  best: number; worst: number; avg_win: number; avg_loss: number;
  avg_hold_min: number; time_in_market_pct: number;
  longest_winning_streak: number; longest_losing_streak: number;
};

export type EquityPoint = { ts: string; equity: number; drawdown: number };

export type LiveState = {
  running: boolean;
  pid?: number | null;
  state: {
    ts: string;
    started_at?: string;
    status: 'running' | 'halted' | 'market_closed' | 'error';
    dry_run: boolean;
    symbol: string;
    exchange: string;
    kind: string;
    interval_min: number;
    spot: number | null;
    signal: number | null;
    bar_ts: string | null;
    today_pnl: number;
    halted: boolean;
    last_error: string | null;
    position: {
      side: string; trading_symbol: string; strike: number; qty: number;
      entry_premium: number; entry_ts: string;
    } | null;
  } | null;
};

export const apiHealth = () => api().get('/api/health').then((r) => r.data);
export const apiAccount = () => api().get('/api/account').then((r) => r.data);
export const apiStrategies = () => api().get('/api/strategies').then((r) => r.data);
export const apiPresets = () => api().get('/api/presets').then((r) => r.data);

export const apiBacktestRun = (cfg: any) =>
  api().post('/api/backtest/run', cfg).then((r) => r.data);
export const apiBacktestRuns = () =>
  api().get('/api/backtest/runs').then((r) => r.data);
export const apiTrades = (strategy: string) =>
  api().get(`/api/backtest/trades/${strategy}`).then((r) => r.data);

export const apiLiveState = (): Promise<LiveState> =>
  api().get('/api/live/state').then((r) => r.data);
export const apiLiveStart = (cfg: any) =>
  api().post('/api/live/start', cfg).then((r) => r.data);
export const apiLiveStop = () => api().post('/api/live/stop').then((r) => r.data);
export const apiLiveLog = (lines = 30) =>
  api().get(`/api/live/log?lines=${lines}`).then((r) => r.data);

export const apiKillswitchArm = () =>
  api().post('/api/deploy/killswitch/arm').then((r) => r.data);
export const apiKillswitchDisarm = () =>
  api().post('/api/deploy/killswitch/disarm').then((r) => r.data);
export const apiKillswitchState = () =>
  api().get('/api/deploy/killswitch/state').then((r) => r.data);

export const apiDeployGates = (symbol: string, strategy: string) =>
  api().get(`/api/deploy/gates?symbol=${symbol}&strategy=${strategy}`)
    .then((r) => r.data);

export const apiHistory = (limit = 100) =>
  api().get(`/api/history?limit=${limit}`).then((r) => r.data);

export const apiOptionsChain = (symbol: string, expiry: string, exchange = 'NSE') =>
  api().get(`/api/options/chain?symbol=${symbol}&expiry=${expiry}&exchange=${exchange}`)
    .then((r) => r.data);
