/**
 * TodayScreen — the headline screen.
 *
 * Top-to-bottom layout per the plan:
 *   1. Status header (pill + time-to-close + theme toggle)
 *   2. P&L hero card (big number + sparkline)
 *   3. Position card (conditional)
 *   4. Risk gauge card (daily loss budget progress + streak)
 *   5. HALT button (full-width, biometric-protected)
 *   6. Recent alerts feed
 *
 * Polls /api/live/state every 5s while foregrounded.
 */
import React, { useState, useCallback, useMemo, useEffect } from "react";
import { View, Text, RefreshControl, Alert, Pressable } from "react-native";
import * as Haptics from "expo-haptics";

import { Screen } from "../components/Screen";
import { Card } from "../components/Card";
import { Stat } from "../components/Stat";
import { Pill } from "../components/Pill";
import { Button } from "../components/Button";
import { KeyValue } from "../components/KeyValue";
import { SectionHeader } from "../components/SectionHeader";
import { Sparkline } from "../components/Sparkline";
import { Loading } from "../components/Loading";
import { ErrorBanner } from "../components/ErrorBanner";
import { EmptyState } from "../components/EmptyState";

import { useTheme } from "../theme/useTheme";
import { useLiveState } from "../hooks/useLiveState";
import { useBiometric } from "../hooks/useBiometric";
import {
  armKillSwitch,
  disarmKillSwitch,
  getKillSwitchState,
  getRecentAlerts,
  type AlertEntry,
} from "../api/client";
import { useAppStore } from "../store/useAppStore";

// ──────────────────────────────────────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────────────────────────────────────

function fmtRs(v: number | undefined | null): string {
  if (v === undefined || v === null || isNaN(v)) return "Rs. —";
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  const abs = Math.abs(v);
  return `Rs. ${sign}${abs.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}

function timeToClose(now: Date = new Date()): string {
  // NSE closes 15:30 IST. We don't try to handle weekends here — assume the
  // device's local time is IST and just compute hours/minutes to 15:30.
  const close = new Date(now);
  close.setHours(15, 30, 0, 0);
  let diffMs = close.getTime() - now.getTime();
  if (diffMs < 0) return "Closed";
  const h = Math.floor(diffMs / 3.6e6);
  diffMs -= h * 3.6e6;
  const m = Math.floor(diffMs / 60000);
  return `${h}h ${m}m to close`;
}

function statusVariant(status: string | undefined): { label: string; variant: any } {
  switch (status) {
    case "running":       return { label: "RUNNING",       variant: "pos" };
    case "halted":        return { label: "HALTED",        variant: "neg" };
    case "market_closed": return { label: "MARKET CLOSED", variant: "muted" };
    case "error":         return { label: "ERROR",         variant: "warning" };
    case "stopped":       return { label: "STOPPED",       variant: "muted" };
    default:              return { label: "UNKNOWN",       variant: "muted" };
  }
}

// ──────────────────────────────────────────────────────────────────────────────
// Component
// ──────────────────────────────────────────────────────────────────────────────

export function TodayScreen() {
  const theme = useTheme();
  const { themePref, setThemePref } = useAppStore();
  const { state, error, loading, refetch } = useLiveState(5000);
  const { confirm } = useBiometric();

  const [alerts, setAlerts] = useState<AlertEntry[]>([]);
  const [alertsError, setAlertsError] = useState<string | null>(null);
  const [ksArmed, setKsArmed] = useState<boolean>(false);
  const [refreshing, setRefreshing] = useState(false);
  const [haltBusy, setHaltBusy] = useState(false);

  // Time-of-day refresh for the "Xh Ym to close" pill (updates every minute)
  const [now, setNow] = useState(new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 60000);
    return () => clearInterval(t);
  }, []);

  // Pull kill-switch state on mount
  useEffect(() => {
    getKillSwitchState()
      .then((s) => setKsArmed(!!s.armed))
      .catch(() => {});
  }, []);

  // Fetch alerts
  const fetchAlerts = useCallback(async () => {
    try {
      const r = await getRecentAlerts(50);
      setAlerts(r.alerts || []);
      setAlertsError(null);
    } catch (e: any) {
      // 404 = addon not mounted; show "no alerts logged" empty state
      if (e?.response?.status === 404) {
        setAlerts([]);
        setAlertsError(null);
      } else {
        setAlertsError(e?.message || "couldn't load alerts");
      }
    }
  }, []);

  useEffect(() => {
    fetchAlerts();
    const t = setInterval(fetchAlerts, 30000);
    return () => clearInterval(t);
  }, [fetchAlerts]);

  // Pull-to-refresh combines live state + alerts + kill-switch state
  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await Promise.all([
      refetch(),
      fetchAlerts(),
      getKillSwitchState().then((s) => setKsArmed(!!s.armed)).catch(() => {}),
    ]);
    setRefreshing(false);
  }, [refetch, fetchAlerts]);

  // HALT button handler — biometric, confirm, arm switch
  const handleHalt = useCallback(async () => {
    if (haltBusy) return;
    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Heavy);
    if (ksArmed) {
      Alert.alert("Disarm kill switch?", "Bot will resume on next signal.", [
        { text: "Cancel", style: "cancel" },
        {
          text: "Disarm",
          style: "destructive",
          onPress: async () => {
            setHaltBusy(true);
            try {
              await disarmKillSwitch();
              setKsArmed(false);
              Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
            } catch (e: any) {
              Alert.alert("Disarm failed", e?.message || "network error");
              Haptics.notificationAsync(Haptics.NotificationFeedbackType.Error);
            } finally {
              setHaltBusy(false);
            }
          },
        },
      ]);
      return;
    }

    const ok = await confirm("Halt the trading bot");
    if (!ok) return;
    Alert.alert(
      "Confirm HALT",
      "This will arm the kill switch. The desktop runner will close any open position and stop trading.",
      [
        { text: "Cancel", style: "cancel" },
        {
          text: "HALT NOW",
          style: "destructive",
          onPress: async () => {
            setHaltBusy(true);
            try {
              await armKillSwitch();
              setKsArmed(true);
              Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
            } catch (e: any) {
              Alert.alert("Halt failed", e?.message || "network error");
              Haptics.notificationAsync(Haptics.NotificationFeedbackType.Error);
            } finally {
              setHaltBusy(false);
            }
          },
        },
      ]
    );
  }, [confirm, ksArmed, haltBusy]);

  // Theme toggle (cycles system → dark → light → system)
  const cycleTheme = useCallback(() => {
    Haptics.selectionAsync();
    setThemePref(themePref === "system" ? "dark" : themePref === "dark" ? "light" : "system");
  }, [themePref, setThemePref]);

  // P&L sparkline data — derived from alerts (each EXIT event has cumulative day_pnl).
  // Falls back to a flat line at today_pnl if alerts are missing.
  const sparklineData = useMemo(() => {
    const exits = alerts.filter((a) => a.type === "exit" && a.day_pnl !== undefined);
    if (exits.length >= 2) {
      return exits.slice().reverse().map((a) => a.day_pnl ?? 0);
    }
    const v = state?.today_pnl ?? 0;
    return [0, v, v, v];
  }, [alerts, state?.today_pnl]);

  const pnl = state?.today_pnl ?? 0;
  const dailyCap = 5000;  // matches MAX_DAILY_LOSS default — could come from /api/account
  const lossUsed = pnl < 0 ? Math.abs(pnl) : 0;
  const lossPct = Math.min(100, (lossUsed / dailyCap) * 100);
  const lossPctColor =
    lossPct > 80 ? theme.colors.red :
    lossPct > 50 ? theme.colors.amber :
                   theme.colors.green;

  if (loading && !state) {
    return (
      <Screen>
        <Loading label="Connecting to backend…" />
      </Screen>
    );
  }

  const status = statusVariant(state?.status);

  return (
    <Screen
      refreshControl={
        <RefreshControl
          refreshing={refreshing}
          onRefresh={onRefresh}
          tintColor={theme.colors.primary}
          colors={[theme.colors.primary]}
        />
      }
    >
      {/* 1. Status header */}
      <View style={{ flexDirection: "row", alignItems: "center", gap: theme.spacing.md }}>
        <Pill label={status.label} variant={status.variant} />
        <Text style={[theme.type.body, { flex: 1, color: theme.colors.textDim }]}>
          {timeToClose(now)}
        </Text>
        <Pressable onPress={cycleTheme} hitSlop={8}>
          <Text style={{ fontSize: 22, color: theme.colors.textDim }}>
            {theme.name === "dark" ? "☾" : "☀"}
          </Text>
        </Pressable>
      </View>

      {error && <ErrorBanner message={error} onRetry={refetch} />}

      {/* 2. P&L hero card */}
      <Card variant="elevated">
        <Stat
          label="Today's P&L"
          value={fmtRs(pnl)}
          tone={pnl >= 0 ? "pos" : "neg"}
          size="display"
        />
        <Sparkline data={sparklineData} />
        <View style={{ flexDirection: "row", gap: theme.spacing.md, marginTop: theme.spacing.xs }}>
          <Text style={[theme.type.body, { color: theme.colors.textDim }]}>
            Spot: <Text style={{ color: theme.colors.text, fontWeight: "600" }}>{state?.spot?.toFixed(2) ?? "—"}</Text>
          </Text>
          <Text style={[theme.type.body, { color: theme.colors.textDim }]}>·</Text>
          <Text style={[theme.type.body, { color: theme.colors.textDim }]}>
            Signal: <Text style={{ color: theme.colors.text, fontWeight: "600" }}>
              {state?.signal === 1 ? "Long" : state?.signal === -1 ? "Short" : "Flat"}
            </Text>
          </Text>
        </View>
      </Card>

      {/* 3. Position card (conditional) */}
      {state?.position ? (
        <Card>
          <View style={{ flexDirection: "row", alignItems: "center", gap: theme.spacing.sm }}>
            <Pill label={state.position.side.toUpperCase()} variant={state.position.side === "CE" ? "pos" : "neg"} />
            <Text style={[theme.type.title, { color: theme.colors.text, flex: 1 }]}>
              Open position
            </Text>
          </View>
          <KeyValue label="Symbol" value={state.position.trading_symbol} />
          <KeyValue label="Strike" value={state.position.strike.toFixed(0)} />
          <KeyValue label="Qty" value={state.position.qty.toString()} />
          <KeyValue label="Entry premium" value={`Rs. ${state.position.entry_premium.toFixed(2)}`} />
        </Card>
      ) : null}

      {/* 4. Risk gauge */}
      <Card>
        <SectionHeader title="Daily loss budget" subtitle={`${lossPct.toFixed(0)}% used`} />
        <View
          style={{
            height: 8,
            backgroundColor: theme.colors.surfaceAlt,
            borderRadius: theme.radius.pill,
            overflow: "hidden",
          }}
        >
          <View
            style={{
              width: `${lossPct}%`,
              height: "100%",
              backgroundColor: lossPctColor,
            }}
          />
        </View>
        <View style={{ flexDirection: "row", justifyContent: "space-between", marginTop: theme.spacing.sm }}>
          <Text style={[theme.type.body, { color: theme.colors.textDim }]}>
            {fmtRs(-lossUsed)} of {fmtRs(-dailyCap)}
          </Text>
          {state?.halted && state?.halt_reason ? (
            <Pill label={state.halt_reason} variant="warning" size="sm" />
          ) : null}
        </View>
      </Card>

      {/* 5. HALT / DISARM button */}
      <View style={{ marginTop: theme.spacing.sm }}>
        <Button
          label={ksArmed ? "✓ KILL SWITCH ARMED · TAP TO DISARM" : "HALT BOT"}
          variant={ksArmed ? "secondary" : "danger"}
          onPress={handleHalt}
          loading={haltBusy}
        />
      </View>

      {/* 6. Recent alerts feed */}
      <View style={{ marginTop: theme.spacing.lg }}>
        <SectionHeader title="Recent alerts" subtitle="24 h" />
        {alertsError ? (
          <ErrorBanner message={alertsError} onRetry={fetchAlerts} />
        ) : alerts.length === 0 ? (
          <EmptyState
            icon="◌"
            title="No alerts yet"
            subtitle="Alerts appear here as the bot fires entries, exits, halts, and errors. Enable Telegram in Settings for instant push."
          />
        ) : (
          <View style={{ gap: theme.spacing.xs }}>
            {alerts.slice(0, 20).map((a, idx) => (
              <AlertRow key={`${a.ts}-${idx}`} alert={a} />
            ))}
          </View>
        )}
      </View>
    </Screen>
  );
}

function AlertRow({ alert }: { alert: AlertEntry }) {
  const theme = useTheme();
  const icon =
    alert.type === "entry" ? "🟢" :
    alert.type === "exit"  ? "🔴" :
    alert.type === "halt"  ? "🛑" :
    alert.type === "event" ? "📅" :
    alert.type === "test"  ? "✅" : "⚠";

  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        gap: theme.spacing.sm,
        backgroundColor: theme.colors.surface,
        borderColor: theme.colors.border,
        borderWidth: 1,
        borderRadius: theme.radius.md,
        padding: theme.spacing.sm,
      }}
    >
      <Text style={{ fontSize: 18 }}>{icon}</Text>
      <View style={{ flex: 1 }}>
        <Text style={[theme.type.body, { color: theme.colors.text }]} numberOfLines={2}>
          {alert.text}
        </Text>
        <Text style={[theme.type.body, { color: theme.colors.textMute, fontSize: 12 }]}>
          {alert.ts}
        </Text>
      </View>
      {alert.day_pnl !== undefined && (
        <Text
          style={[
            theme.type.mono,
            {
              color: alert.day_pnl >= 0 ? theme.colors.green : theme.colors.red,
              fontWeight: "700",
            },
          ]}
        >
          {fmtRs(alert.day_pnl)}
        </Text>
      )}
    </View>
  );
}
