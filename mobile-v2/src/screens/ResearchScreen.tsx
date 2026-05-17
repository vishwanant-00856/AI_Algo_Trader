/**
 * ResearchScreen — quick backtest of a saved preset.
 *
 * Layout: preset chips → config summary → Run → KPIs + equity chart + trades.
 * Kept intentionally simple (no plugin builder, no walk-forward).
 */
import React, { useEffect, useState, useCallback } from "react";
import { View, Text, ScrollView, Pressable } from "react-native";
import * as Haptics from "expo-haptics";

import { Screen } from "../components/Screen";
import { Card } from "../components/Card";
import { Stat } from "../components/Stat";
import { Pill } from "../components/Pill";
import { Button } from "../components/Button";
import { Chart } from "../components/Chart";
import { Loading } from "../components/Loading";
import { ErrorBanner } from "../components/ErrorBanner";
import { EmptyState } from "../components/EmptyState";
import { SectionHeader } from "../components/SectionHeader";
import { KeyValue } from "../components/KeyValue";

import { useTheme } from "../theme/useTheme";
import { useAppStore } from "../store/useAppStore";
import {
  getPresets,
  runBacktest,
  getTrades,
  type Preset,
  type BacktestResponse,
  type TradeRow,
} from "../api/client";

function fmtRs(v: number | undefined | null): string {
  if (v === undefined || v === null || isNaN(v)) return "—";
  const sign = v >= 0 ? "+" : "−";
  return `Rs.${sign}${Math.abs(v).toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}

export function ResearchScreen() {
  const theme = useTheme();
  const { currentPresetId, setCurrentPresetId } = useAppStore();

  const [presets, setPresets] = useState<Preset[]>([]);
  const [presetsError, setPresetsError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [result, setResult] = useState<BacktestResponse | null>(null);
  const [trades, setTrades] = useState<TradeRow[]>([]);

  useEffect(() => {
    getPresets()
      .then((r) => {
        setPresets(r.presets || []);
        if (!currentPresetId && r.presets?.length) {
          setCurrentPresetId(r.presets[0].id);
        }
      })
      .catch((e) => setPresetsError(e?.message || "couldn't load presets"));
  }, [currentPresetId, setCurrentPresetId]);

  const activePreset = presets.find((p) => p.id === currentPresetId);

  const handleRun = useCallback(async () => {
    if (!activePreset) return;
    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium);
    setRunning(true);
    setRunError(null);
    try {
      // Build request from preset.bt_config + .params
      const cfg = activePreset.bt_config ?? {};
      const par = activePreset.params ?? {};
      const r = await runBacktest({
        symbol: cfg.symbol ?? "NIFTY",
        exchange: cfg.exchange ?? "NSE",
        start_date: cfg.start_date ?? "2026-02-01",
        end_date: cfg.end_date ?? new Date().toISOString().slice(0, 10),
        interval_min: cfg.interval_min ?? 5,
        asset_class: cfg.asset_class ?? "options",
        strategies: par.strategies ?? ["ema_cross"],
        capital: cfg.capital ?? 100000,
        risk_per_trade_pct: cfg.risk_per_trade_pct ?? 1.0,
        premium_sl_pct: cfg.premium_sl_pct ?? 30.0,
        max_position_pct: cfg.max_position_pct ?? 25.0,
        use_real_costs: cfg.use_real_costs ?? true,
        ema_fast: par.ema_fast ?? 9,
        ema_slow: par.ema_slow ?? 21,
        option_recipe: par.option_recipe ?? "naked_atm",
      });
      const first = r.results?.[0];
      if (first) {
        setResult(first);
        try {
          const t = await getTrades(first.strategy);
          setTrades(t.trades?.slice(0, 50) ?? []);
        } catch {
          setTrades([]);
        }
      }
    } catch (e: any) {
      setRunError(e?.message || "backtest failed");
    } finally {
      setRunning(false);
    }
  }, [activePreset]);

  return (
    <Screen>
      {/* Preset chip strip */}
      <SectionHeader title="Presets" subtitle="tap to load" />
      {presetsError ? (
        <ErrorBanner message={presetsError} onRetry={() => getPresets().then((r) => setPresets(r.presets || []))} />
      ) : presets.length === 0 ? (
        <EmptyState
          icon="◇"
          title="No presets yet"
          subtitle="Create presets on the desktop dashboard. They'll appear here for one-tap backtests."
        />
      ) : (
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={{ gap: theme.spacing.sm, paddingVertical: theme.spacing.xs }}
        >
          {presets.map((p) => {
            const active = p.id === currentPresetId;
            return (
              <Pressable
                key={p.id}
                onPress={() => {
                  Haptics.selectionAsync();
                  setCurrentPresetId(p.id);
                }}
                style={{
                  paddingHorizontal: theme.spacing.md,
                  paddingVertical: 10,
                  borderRadius: theme.radius.pill,
                  backgroundColor: active ? theme.colors.primary : theme.colors.surfaceAlt,
                  borderWidth: 1,
                  borderColor: active ? theme.colors.primary : theme.colors.border,
                }}
              >
                <Text style={{ color: active ? "#fff" : theme.colors.text, fontWeight: "600" }}>
                  {p.label}
                </Text>
              </Pressable>
            );
          })}
        </ScrollView>
      )}

      {/* Config summary */}
      {activePreset && (
        <Card>
          <SectionHeader title="Config" subtitle={activePreset.label} />
          <KeyValue label="Symbol"    value={activePreset.bt_config?.symbol ?? "NIFTY"} />
          <KeyValue label="Interval"  value={`${activePreset.bt_config?.interval_min ?? 5}m`} />
          <KeyValue label="Strategy"  value={activePreset.params?.strategies?.[0] ?? "ema_cross"} />
          <KeyValue label="Capital"   value={fmtRs(activePreset.bt_config?.capital ?? 100000)} mono />
          <KeyValue label="Risk/trade" value={`${activePreset.bt_config?.risk_per_trade_pct ?? 1}%`} />
        </Card>
      )}

      {/* Run button */}
      {activePreset && (
        <Button
          label={running ? "RUNNING…" : "Run backtest"}
          onPress={handleRun}
          loading={running}
          disabled={running}
        />
      )}

      {runError && <ErrorBanner message={runError} onRetry={handleRun} />}

      {/* Results */}
      {result && (
        <>
          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: theme.spacing.md, marginTop: theme.spacing.md }}>
            <View style={{ flexBasis: "47%", flexGrow: 1 }}>
              <Card>
                <Stat
                  label="Net P&L"
                  value={fmtRs(result.stats.net_pnl)}
                  tone={result.stats.net_pnl >= 0 ? "pos" : "neg"}
                  pillLabel={`${result.stats.return_on_capital_pct.toFixed(2)}% return`}
                  pillVariant={result.stats.net_pnl >= 0 ? "pos" : "neg"}
                />
              </Card>
            </View>
            <View style={{ flexBasis: "47%", flexGrow: 1 }}>
              <Card>
                <Stat
                  label="Win rate"
                  value={`${result.stats.win_rate.toFixed(1)}%`}
                  pillLabel={`${result.stats.wins}W / ${result.stats.losses}L`}
                  pillVariant="muted"
                />
              </Card>
            </View>
            <View style={{ flexBasis: "47%", flexGrow: 1 }}>
              <Card>
                <Stat
                  label="Sharpe / Sortino"
                  value={`${result.stats.sharpe.toFixed(2)} / ${result.stats.sortino.toFixed(2)}`}
                  tone={result.stats.sharpe > 0 ? "pos" : "neg"}
                  pillLabel={`PF ${result.stats.profit_factor.toFixed(2)}`}
                  pillVariant="muted"
                />
              </Card>
            </View>
            <View style={{ flexBasis: "47%", flexGrow: 1 }}>
              <Card>
                <Stat
                  label="Max drawdown"
                  value={fmtRs(result.stats.max_drawdown)}
                  tone="neg"
                  pillLabel={`${result.stats.max_drawdown_pct.toFixed(1)}% of capital`}
                  pillVariant="neg"
                />
              </Card>
            </View>
          </View>

          {/* Confidence */}
          {result.confidence && (
            <Card variant="accent" accent={result.confidence.gate_open ? "green" : "amber"}>
              <View style={{ flexDirection: "row", alignItems: "center", gap: theme.spacing.md }}>
                <Stat
                  label="Confidence"
                  value={`${result.confidence.percent.toFixed(0)} / 100`}
                  tone={result.confidence.gate_open ? "pos" : "neutral"}
                  size="headline"
                />
                <View style={{ flex: 1 }}>
                  <Pill
                    label={result.confidence.gate_open ? "GATE OPEN" : "GATE CLOSED"}
                    variant={result.confidence.gate_open ? "pos" : "neg"}
                  />
                  <Text style={[theme.type.body, { color: theme.colors.text, marginTop: theme.spacing.xs }]}>
                    {result.confidence.verdict}
                  </Text>
                </View>
              </View>
            </Card>
          )}

          {/* Equity chart */}
          {result.equity_curve.length > 0 && (
            <Card>
              <SectionHeader title="Equity curve" subtitle={`${result.equity_curve.length} bars`} />
              <Chart
                series={[
                  {
                    data: result.equity_curve.map((p, i) => ({ x: i, y: p.equity })),
                    color: result.stats.net_pnl >= 0 ? theme.colors.green : theme.colors.red,
                    area: true,
                  },
                ]}
                height={240}
                rangePills={["1W", "1M", "All"]}
                defaultRange="All"
              />
            </Card>
          )}

          {/* Trades preview */}
          {trades.length > 0 && (
            <Card>
              <SectionHeader title="Recent trades" subtitle={`showing ${Math.min(10, trades.length)} of ${trades.length}`} />
              {trades.slice(0, 10).map((t, i) => (
                <View
                  key={i}
                  style={{
                    flexDirection: "row",
                    justifyContent: "space-between",
                    paddingVertical: theme.spacing.xs,
                    borderBottomWidth: i < 9 ? 1 : 0,
                    borderBottomColor: theme.colors.border,
                  }}
                >
                  <View style={{ flex: 1 }}>
                    <Text style={[theme.type.body, { color: theme.colors.text }]}>
                      {t.side} · {t.strike.toFixed(0)}
                    </Text>
                    <Text style={[theme.type.body, { color: theme.colors.textDim, fontSize: 12 }]}>
                      {t.entry_ts}
                    </Text>
                  </View>
                  <Text
                    style={[
                      theme.type.mono,
                      {
                        color: t.pnl >= 0 ? theme.colors.green : theme.colors.red,
                        fontWeight: "700",
                      },
                    ]}
                  >
                    {fmtRs(t.pnl)}
                  </Text>
                </View>
              ))}
            </Card>
          )}
        </>
      )}

      {!result && !running && activePreset && (
        <EmptyState
          icon="◐"
          title="Tap Run backtest"
          subtitle="Results appear here. Defaults to the preset's saved date window."
        />
      )}
    </Screen>
  );
}
