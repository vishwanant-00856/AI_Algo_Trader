import React, { useEffect, useState } from 'react';
import { ScrollView, Text, View, RefreshControl } from 'react-native';
import { apiBacktestRuns, type Stats } from '@/api/client';
import { Card, Row, useTheme } from '@/components/Card';
import { KPICard } from '@/components/KPICard';
import { space, fontSize } from '@/theme/tokens';

const fmtMoney = (n: number) =>
  (n >= 0 ? '+' : '') + 'Rs.' + Math.round(n).toLocaleString('en-IN');

export function BacktestScreen() {
  const c = useTheme();
  const [runs, setRuns] = useState<{ strategy: string; stats: Stats }[]>([]);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      setError(null);
      const data = await apiBacktestRuns();
      setRuns(data);
    } catch (e: any) {
      setError(e?.message || String(e));
    }
  };

  useEffect(() => { refresh(); }, []);

  return (
    <ScrollView
      style={{ flex: 1, backgroundColor: c.bgBase }}
      contentContainerStyle={{ padding: space.md }}
      refreshControl={
        <RefreshControl
          refreshing={refreshing}
          onRefresh={async () => { setRefreshing(true); await refresh(); setRefreshing(false); }}
          tintColor={c.primary}
        />
      }
    >
      {error && (
        <Card>
          <Text style={{ color: c.red }}>{error}</Text>
        </Card>
      )}

      {runs.length === 0 ? (
        <Card>
          <Text style={{ color: c.textDim, textAlign: 'center', padding: space.lg }}>
            No backtest results yet.{'\n'}Configure in Setup tab and run.
          </Text>
        </Card>
      ) : (
        runs.map(({ strategy, stats: s }) => {
          const pnlTone = s.net_pnl >= 0 ? 'pos' : 'neg';
          const winTone = s.win_rate >= 50 ? 'pos' : 'neg';
          const sharpeTone = s.sharpe > 0 ? 'pos' : 'neg';
          return (
            <View key={strategy} style={{ marginBottom: space.lg }}>
              <Text
                style={{
                  color: c.textStrong,
                  fontSize: fontSize.lg,
                  fontWeight: '700',
                  marginBottom: space.sm,
                }}
              >
                {strategy}
              </Text>
              <View style={{ flexDirection: 'row', gap: space.sm, marginBottom: space.sm }}>
                <KPICard
                  label="Net P&L"
                  value={fmtMoney(s.net_pnl)}
                  tone={pnlTone}
                  sub={`${s.return_on_capital_pct.toFixed(2)}%`}
                />
                <KPICard
                  label="Win Rate"
                  value={`${s.win_rate.toFixed(1)}%`}
                  tone={winTone}
                  sub={`${s.wins}W / ${s.losses}L`}
                />
              </View>
              <View style={{ flexDirection: 'row', gap: space.sm, marginBottom: space.sm }}>
                <KPICard
                  label="Sharpe"
                  value={s.sharpe.toFixed(2)}
                  tone={sharpeTone}
                  sub={`PF ${s.profit_factor.toFixed(2)}`}
                />
                <KPICard
                  label="Max DD"
                  value={fmtMoney(s.max_drawdown)}
                  tone="neg"
                  sub={`${s.max_drawdown_pct.toFixed(1)}%`}
                />
              </View>
              <Card label="Detail">
                <Row k="Trades" v={s.trades} />
                <Row k="Avg win" v={fmtMoney(s.avg_win)} color={c.green} />
                <Row k="Avg loss" v={fmtMoney(s.avg_loss)} color={c.red} />
                <Row k="Best" v={fmtMoney(s.best)} color={c.green} />
                <Row k="Worst" v={fmtMoney(s.worst)} color={c.red} />
                <Row k="Expectancy" v={fmtMoney(s.expectancy) + '/trade'} />
                <Row k="Sortino" v={s.sortino.toFixed(2)} />
                <Row k="Calmar" v={s.calmar.toFixed(2)} />
                <Row k="CAGR" v={`${s.cagr.toFixed(1)}%`} />
                <Row k="Avg hold" v={`${s.avg_hold_min.toFixed(0)} min`} />
                <Row k="Time in market" v={`${s.time_in_market_pct.toFixed(1)}%`} />
              </Card>
            </View>
          );
        })
      )}
    </ScrollView>
  );
}
