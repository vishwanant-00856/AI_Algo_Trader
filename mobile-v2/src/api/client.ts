/**
 * Typed axios client for the desktop FastAPI backend (api.py).
 *
 * Reads API URL + token from the Zustand store. Every call returns a
 * typed result; errors propagate via axios's standard rejection.
 *
 * Mirrors api.py's 21 endpoints + 3 optional addon endpoints (presets/save,
 * notify/test, alerts/recent — see mobile-v2/backend/api_addons.py).
 * Addon endpoints fail gracefully — the calling screen catches and shows
 * "feature not enabled" without breaking the rest of the app.
 */
import axios, { AxiosInstance } from "axios";
import { useAppStore } from "../store/useAppStore";

let cached: { client: AxiosInstance; url: string; token: string } | null = null;

function client(): AxiosInstance {
  const { apiUrl, apiToken } = useAppStore.getState();
  if (cached && cached.url === apiUrl && cached.token === apiToken) {
    return cached.client;
  }
  const c = axios.create({
    baseURL: apiUrl,
    timeout: 30000,
    headers: { "X-API-Token": apiToken },
  });
  cached = { client: c, url: apiUrl, token: apiToken };
  return c;
}

// ──────────────────────────────────────────────────────────────────────────────
// Types — match api.py response shapes
// ──────────────────────────────────────────────────────────────────────────────

export interface LiveState {
  ts?: string;
  status: "running" | "halted" | "market_closed" | "error" | "stopped";
  dry_run?: boolean;
  symbol?: string;
  exchange?: string;
  kind?: string;
  spot?: number;
  signal?: number;
  bar_ts?: string;
  today_pnl?: number;
  halted?: boolean;
  halt_reason?: string;
  position?: {
    side: string;
    trading_symbol: string;
    strike: number;
    qty: number;
    entry_premium: number;
    entry_ts: string;
  } | null;
  last_error?: string | null;
  started_at?: string;
  pid?: number;
}

export interface BacktestRunRequest {
  symbol: string;
  exchange: string;
  start_date: string;        // ISO yyyy-mm-dd
  end_date: string;
  interval_min: number;
  asset_class: "options" | "equity";
  strategies: string[];
  capital: number;
  risk_per_trade_pct: number;
  premium_sl_pct: number;
  max_position_pct: number;
  use_real_costs: boolean;
  ema_fast?: number;
  ema_slow?: number;
  rsi_period?: number;
  adx_min?: number;
  option_recipe?: string;
  vrp_filter_enabled?: boolean;
  vrp_threshold_pct?: number;
  sizing_mode?: "fixed_risk" | "vol_target";
  target_vol_pct?: number;
}

export interface BacktestStats {
  trades: number;
  wins: number;
  losses: number;
  win_rate: number;
  net_pnl: number;
  profit_factor: number;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  max_drawdown_pct: number;
  cagr: number;
  return_on_capital_pct: number;
  expectancy: number;
}

export interface BacktestResponse {
  strategy: string;
  stats: BacktestStats;
  equity_curve: { ts: string; equity: number; drawdown: number }[];
  confidence?: { percent: number; gate_open: boolean; verdict: string };
}

export interface TradeRow {
  entry_ts: string;
  exit_ts: string | null;
  side: string;
  strike: number;
  qty: number;
  entry_premium: number;
  exit_premium: number | null;
  pnl: number;
  reason: string;
}

export interface Preset {
  id: string;
  label: string;
  params: any;
  bt_config: any;
}

export interface AlertEntry {
  ts: string;
  type: "entry" | "exit" | "halt" | "error" | "event" | "test";
  text: string;
  day_pnl?: number;
}

export interface KillSwitchState {
  armed: boolean;
  flag_path?: string;
  armed_at?: string;
}

// ──────────────────────────────────────────────────────────────────────────────
// Existing api.py endpoints
// ──────────────────────────────────────────────────────────────────────────────

export async function getHealth() {
  const r = await client().get("/api/health");
  return r.data;
}

export async function getAccount() {
  const r = await client().get("/api/account");
  return r.data;
}

export async function getStrategies(): Promise<{ strategies: string[] }> {
  const r = await client().get("/api/strategies");
  return r.data;
}

export async function getPresets(): Promise<{ presets: Preset[] }> {
  const r = await client().get("/api/presets");
  return r.data;
}

export async function runBacktest(req: BacktestRunRequest): Promise<{ results: BacktestResponse[] }> {
  const r = await client().post("/api/backtest/run", req);
  return r.data;
}

export async function getTrades(strategy: string): Promise<{ trades: TradeRow[] }> {
  const r = await client().get(`/api/backtest/trades/${encodeURIComponent(strategy)}`);
  return r.data;
}

export async function getLiveState(): Promise<LiveState> {
  const r = await client().get("/api/live/state");
  return r.data;
}

export async function startLiveRunner(symbol: string, kind: string) {
  const r = await client().post("/api/live/start", { symbol, kind });
  return r.data;
}

export async function stopLiveRunner() {
  const r = await client().post("/api/live/stop");
  return r.data;
}

export async function getLiveLog(lines = 50): Promise<{ lines: string[] }> {
  const r = await client().get(`/api/live/log?lines=${lines}`);
  return r.data;
}

export async function armKillSwitch() {
  const r = await client().post("/api/deploy/killswitch/arm");
  return r.data;
}

export async function disarmKillSwitch() {
  const r = await client().post("/api/deploy/killswitch/disarm");
  return r.data;
}

export async function getKillSwitchState(): Promise<KillSwitchState> {
  const r = await client().get("/api/deploy/killswitch/state");
  return r.data;
}

// ──────────────────────────────────────────────────────────────────────────────
// Opt-in addon endpoints (see mobile-v2/backend/api_addons.py)
// These may 404 if the user hasn't mounted the addon router — callers should
// catch and degrade gracefully.
// ──────────────────────────────────────────────────────────────────────────────

export async function savePreset(label: string, params: any, bt_config: any): Promise<{ id: string }> {
  const r = await client().post("/api/presets/save", { label, params, bt_config });
  return r.data;
}

export async function testNotify() {
  const r = await client().post("/api/notify/test");
  return r.data;
}

export async function getRecentAlerts(limit = 50): Promise<{ alerts: AlertEntry[] }> {
  const r = await client().get(`/api/alerts/recent?limit=${limit}`);
  return r.data;
}
