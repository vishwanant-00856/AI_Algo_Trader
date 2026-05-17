import React, { useEffect, useState } from 'react';
import { ScrollView, Text, View, TextInput, Alert } from 'react-native';
import { useAppStore } from '@/store/useAppStore';
import { apiStrategies, apiBacktestRun } from '@/api/client';
import { Card, useTheme } from '@/components/Card';
import { Button } from '@/components/Button';
import { fontSize, fontWeight, radius, space } from '@/theme/tokens';

function NumberField({ label, value, onChange, step = 1 }: any) {
  const c = useTheme();
  return (
    <View style={{ flex: 1, marginRight: 8 }}>
      <Text style={{ color: c.textDim, fontSize: fontSize.xs, marginBottom: 4 }}>{label}</Text>
      <TextInput
        value={String(value)}
        onChangeText={(t) => onChange(parseFloat(t) || 0)}
        keyboardType="numeric"
        style={{
          backgroundColor: c.bgCard2,
          color: c.text,
          borderColor: c.border,
          borderWidth: 1,
          borderRadius: radius.sm,
          padding: 10,
          fontFamily: 'monospace',
          fontSize: fontSize.sm,
        }}
      />
    </View>
  );
}

function TextField({ label, value, onChange }: any) {
  const c = useTheme();
  return (
    <View style={{ flex: 1, marginRight: 8 }}>
      <Text style={{ color: c.textDim, fontSize: fontSize.xs, marginBottom: 4 }}>{label}</Text>
      <TextInput
        value={value}
        onChangeText={onChange}
        autoCapitalize="characters"
        style={{
          backgroundColor: c.bgCard2,
          color: c.text,
          borderColor: c.border,
          borderWidth: 1,
          borderRadius: radius.sm,
          padding: 10,
          fontFamily: 'monospace',
          fontSize: fontSize.sm,
        }}
      />
    </View>
  );
}

export function SetupScreen() {
  const c = useTheme();
  const setup = useAppStore((s) => s.setup);
  const setSetup = useAppStore((s) => s.setSetup);
  const [strategies, setStrategies] = useState<any[]>([]);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    apiStrategies()
      .then(setStrategies)
      .catch(() => setStrategies([]));
  }, []);

  const onRun = async () => {
    setRunning(true);
    try {
      const res = await apiBacktestRun(setup);
      const summary = res.results
        .map((r: any) => `${r.strategy}: ${r.stats.trades} trades · Net Rs.${r.stats.net_pnl.toLocaleString('en-IN')}`)
        .join('\n');
      Alert.alert(`Done — ${res.bars} bars`, summary);
    } catch (e: any) {
      Alert.alert('Backtest failed', e?.response?.data?.detail || String(e));
    } finally {
      setRunning(false);
    }
  };

  const toggleStrategy = (name: string) => {
    const cur = setup.strategies;
    const next = cur.includes(name) ? cur.filter((s) => s !== name) : [...cur, name];
    setSetup({ strategies: next.length ? next : [name] });
  };

  return (
    <ScrollView
      style={{ flex: 1, backgroundColor: c.bgBase }}
      contentContainerStyle={{ padding: space.md }}
    >
      <Card label="1 · Asset">
        <View style={{ flexDirection: 'row' }}>
          <TextField label="Symbol" value={setup.symbol} onChange={(v: string) => setSetup({ symbol: v })} />
          <TextField label="Exchange" value={setup.exchange} onChange={(v: string) => setSetup({ exchange: v })} />
        </View>
        <View style={{ flexDirection: 'row', marginTop: 10 }}>
          <NumberField
            label="Bar (m)"
            value={setup.interval}
            onChange={(v: number) => setSetup({ interval: v })}
          />
          <TextField label="From" value={setup.start_date} onChange={(v: string) => setSetup({ start_date: v })} />
          <TextField label="To" value={setup.end_date} onChange={(v: string) => setSetup({ end_date: v })} />
        </View>
      </Card>

      <Card label="2 · Strategy">
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 6 }}>
          {strategies.map((s) => {
            const active = setup.strategies.includes(s.name);
            return (
              <View
                key={s.name}
                onTouchEnd={() => toggleStrategy(s.name)}
                style={{
                  paddingHorizontal: 10,
                  paddingVertical: 6,
                  borderRadius: radius.pill,
                  backgroundColor: active ? c.primarySoft : c.bgCard2,
                  borderColor: active ? c.primary : c.border,
                  borderWidth: 1,
                }}
              >
                <Text
                  style={{
                    color: active ? c.primary : c.textDim,
                    fontSize: 12,
                    fontWeight: fontWeight.semibold,
                  }}
                >
                  {s.name}
                </Text>
              </View>
            );
          })}
        </View>
        <View style={{ flexDirection: 'row', marginTop: 14 }}>
          <NumberField
            label="EMA fast"
            value={setup.ema_fast}
            onChange={(v: number) => setSetup({ ema_fast: v })}
          />
          <NumberField
            label="EMA slow"
            value={setup.ema_slow}
            onChange={(v: number) => setSetup({ ema_slow: v })}
          />
          <NumberField
            label="ADX min"
            value={setup.adx_min}
            onChange={(v: number) => setSetup({ adx_min: v })}
          />
        </View>
      </Card>

      <Card label="3 · Risk & Sizing">
        <View style={{ flexDirection: 'row' }}>
          <NumberField
            label="Capital"
            value={setup.capital}
            onChange={(v: number) => setSetup({ capital: v })}
          />
          <NumberField
            label="Daily cap"
            value={setup.daily_loss_cap}
            onChange={(v: number) => setSetup({ daily_loss_cap: v })}
          />
        </View>
        <View style={{ flexDirection: 'row', marginTop: 10 }}>
          <NumberField
            label="Lot"
            value={setup.lot_size}
            onChange={(v: number) => setSetup({ lot_size: v })}
          />
          <NumberField
            label="Strike step"
            value={setup.strike_step}
            onChange={(v: number) => setSetup({ strike_step: v })}
          />
        </View>
        <View style={{ flexDirection: 'row', marginTop: 10 }}>
          <NumberField
            label="SL %"
            value={setup.sl_pct}
            onChange={(v: number) => setSetup({ sl_pct: v })}
          />
          <NumberField
            label="Risk %/trade"
            value={setup.risk_per_trade_pct}
            onChange={(v: number) => setSetup({ risk_per_trade_pct: v })}
          />
          <NumberField
            label="Max pos %"
            value={setup.max_position_pct}
            onChange={(v: number) => setSetup({ max_position_pct: v })}
          />
        </View>
      </Card>

      <Card label="4 · Costs">
        <View style={{ flexDirection: 'row' }}>
          <NumberField
            label="Slippage %"
            value={setup.slippage_pct}
            onChange={(v: number) => setSetup({ slippage_pct: v })}
          />
          <NumberField
            label="Cost / lot"
            value={setup.cost_per_lot}
            onChange={(v: number) => setSetup({ cost_per_lot: v })}
          />
          <NumberField
            label="IV"
            value={setup.iv}
            onChange={(v: number) => setSetup({ iv: v })}
          />
        </View>
      </Card>

      <Button
        onPress={onRun}
        label={running ? 'Running…' : 'Run backtest'}
        disabled={running}
      />
      <View style={{ height: 40 }} />
    </ScrollView>
  );
}
