import React, { useEffect, useState } from 'react';
import { ScrollView, Text, View, RefreshControl, Alert } from 'react-native';
import { useAppStore } from '@/store/useAppStore';
import {
  apiLiveState, apiLiveStart, apiLiveStop, apiLiveLog,
  apiKillswitchArm, apiKillswitchDisarm, apiKillswitchState,
  type LiveState,
} from '@/api/client';
import { Card, Row, useTheme } from '@/components/Card';
import { KPICard } from '@/components/KPICard';
import { Button } from '@/components/Button';
import { space, fontSize, fontWeight } from '@/theme/tokens';

const fmtMoney = (n: number) =>
  (n >= 0 ? '+' : '') + 'Rs.' + Math.round(n).toLocaleString('en-IN');

export function LiveScreen() {
  const c = useTheme();
  const setup = useAppStore((s) => s.setup);
  const [state, setState] = useState<LiveState | null>(null);
  const [logLines, setLogLines] = useState<string[]>([]);
  const [ksArmed, setKsArmed] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      setError(null);
      const [s, log, ks] = await Promise.all([
        apiLiveState(),
        apiLiveLog(30),
        apiKillswitchState(),
      ]);
      setState(s);
      setLogLines(log.lines);
      setKsArmed(ks.armed);
    } catch (e: any) {
      setError(e?.message || String(e));
    }
  };

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
  }, []);

  const onRefresh = async () => {
    setRefreshing(true);
    await refresh();
    setRefreshing(false);
  };

  const onStart = async () => {
    try {
      const r = await apiLiveStart(setup);
      Alert.alert('Started', `Runner PID ${r.pid}`);
      refresh();
    } catch (e: any) {
      Alert.alert('Start failed', e?.response?.data?.detail || String(e));
    }
  };

  const onStop = async () => {
    try {
      await apiLiveStop();
      Alert.alert('Stopped', 'Runner halted');
      refresh();
    } catch (e: any) {
      Alert.alert('Stop failed', e?.response?.data?.detail || String(e));
    }
  };

  const onKillswitch = () => {
    Alert.alert(
      ksArmed ? 'Disarm kill switch?' : 'ARM kill switch?',
      ksArmed
        ? 'Live runner will resume placing orders.'
        : 'Live runner will square off any open position and HALT on next loop.',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: ksArmed ? 'Disarm' : 'ARM',
          style: ksArmed ? 'default' : 'destructive',
          onPress: async () => {
            try {
              if (ksArmed) await apiKillswitchDisarm();
              else await apiKillswitchArm();
              refresh();
            } catch (e: any) {
              Alert.alert('Failed', e?.message || String(e));
            }
          },
        },
      ],
    );
  };

  const isRunning = state?.running ?? false;
  const s = state?.state;
  const todayPnl = s?.today_pnl ?? 0;
  const dailyCapPct = todayPnl < 0 ? Math.min(100, (-todayPnl / setup.daily_loss_cap) * 100) : 0;

  return (
    <ScrollView
      style={{ flex: 1, backgroundColor: c.bgBase }}
      contentContainerStyle={{ padding: space.md }}
      refreshControl={<RefreshControl refreshing={refreshing} onRefresh={onRefresh} tintColor={c.primary} />}
    >
      {error && (
        <Card>
          <Text style={{ color: c.red }}>API error: {error}</Text>
          <Text style={{ color: c.textMute, marginTop: 6, fontSize: fontSize.xs }}>
            Check backend is running and Settings → API URL/Token are correct.
          </Text>
        </Card>
      )}

      {/* Status row */}
      <View style={{ flexDirection: 'row', gap: space.sm, marginBottom: space.md }}>
        <KPICard
          label="Status"
          value={isRunning ? '● RUNNING' : '● STOPPED'}
          tone={isRunning ? 'pos' : 'neg'}
          sub={s?.dry_run ? 'DRY RUN' : 'LIVE'}
        />
        <KPICard
          label="Today P&L"
          value={fmtMoney(todayPnl)}
          tone={todayPnl >= 0 ? 'pos' : 'neg'}
          sub={`cap Rs.${setup.daily_loss_cap.toLocaleString('en-IN')}`}
        />
      </View>

      {/* Daily cap progress */}
      {todayPnl < 0 && (
        <Card>
          <Text style={{ color: c.textMute, fontSize: fontSize.xs, marginBottom: 6 }}>
            DAILY CAP USED · {dailyCapPct.toFixed(0)}%
          </Text>
          <View style={{ height: 6, backgroundColor: c.bgCard2, borderRadius: 3 }}>
            <View
              style={{
                height: '100%', width: `${dailyCapPct}%`,
                backgroundColor: c.red, borderRadius: 3,
              }}
            />
          </View>
        </Card>
      )}

      {/* Runner detail */}
      {isRunning && s && (
        <Card label="Runner detail">
          <Row k="Symbol" v={`${s.symbol} (${s.exchange})`} />
          <Row k="Strategy" v={s.kind} />
          <Row k="Bar" v={s.interval_min ? `${s.interval_min}m` : '—'} />
          <Row k="Spot" v={s.spot ? s.spot.toFixed(2) : '—'} />
          <Row
            k="Signal"
            v={s.signal === 1 ? '▲ LONG' : s.signal === -1 ? '▼ SHORT' : '● FLAT'}
            color={s.signal === 1 ? c.green : s.signal === -1 ? c.red : c.amber}
          />
          <Row k="Status" v={s.status.toUpperCase()} />
          <Row k="PID" v={state.pid ?? '—'} />
          {s.last_error && (
            <Text style={{ color: c.red, marginTop: space.sm, fontSize: fontSize.xs }}>
              ⚠ {s.last_error}
            </Text>
          )}
        </Card>
      )}

      {/* Open position */}
      <Card label="Open position">
        {s?.position ? (
          <>
            <Row
              k="Side"
              v={s.position.side}
              color={s.position.side === 'CE' || s.position.side === 'long' ? c.green : c.red}
            />
            <Row k="Symbol" v={s.position.trading_symbol} />
            <Row k="Strike" v={s.position.strike.toFixed(0)} />
            <Row k="Qty" v={s.position.qty} />
            <Row k="Entry" v={`Rs.${s.position.entry_premium.toFixed(2)}`} />
            <Row k="Entered" v={s.position.entry_ts.slice(11, 19)} />
          </>
        ) : (
          <Text style={{ color: c.textDim }}>No open position.</Text>
        )}
      </Card>

      {/* Controls */}
      <Card label="Controls">
        <View style={{ gap: space.sm }}>
          {isRunning ? (
            <Button onPress={onStop} label="Stop runner" variant="danger" />
          ) : (
            <Button onPress={onStart} label="Start runner" variant="primary" />
          )}
          <Button
            onPress={onKillswitch}
            label={ksArmed ? '◯ DISARM kill switch' : '⚠ ARM kill switch'}
            variant={ksArmed ? 'secondary' : 'danger'}
          />
        </View>
      </Card>

      {/* Log */}
      <Card label="Live log (last 30 lines)">
        <View
          style={{
            backgroundColor: c.bgBase,
            borderColor: c.borderSoft,
            borderWidth: 1,
            borderRadius: 6,
            padding: 10,
            maxHeight: 300,
          }}
        >
          <ScrollView>
            {logLines.length === 0 ? (
              <Text style={{ color: c.textMute }}>(no log yet)</Text>
            ) : (
              logLines.map((line, i) => (
                <Text
                  key={i}
                  style={{
                    color: c.text,
                    fontFamily: 'monospace',
                    fontSize: 10,
                    lineHeight: 14,
                  }}
                >
                  {line}
                </Text>
              ))
            )}
          </ScrollView>
        </View>
      </Card>

      <Text style={{ color: c.textMute, fontSize: 10, textAlign: 'center', marginTop: space.lg }}>
        Auto-refresh every 5s · pull down to refresh now
      </Text>
    </ScrollView>
  );
}
