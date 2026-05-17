import React, { useEffect, useState } from 'react';
import { ScrollView, Text, View, TextInput, Alert } from 'react-native';
import { useAppStore } from '@/store/useAppStore';
import { apiAccount, apiHealth } from '@/api/client';
import { Card, Row, useTheme } from '@/components/Card';
import { Button } from '@/components/Button';
import { fontSize, radius, space } from '@/theme/tokens';

export function SettingsScreen() {
  const c = useTheme();
  const { apiBaseUrl, apiToken, theme, setApi, setTheme } = useAppStore();
  const [url, setUrl] = useState(apiBaseUrl);
  const [token, setToken] = useState(apiToken);
  const [account, setAccount] = useState<any>(null);
  const [health, setHealth] = useState<{ ok: boolean; ts?: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      setError(null);
      const [h, a] = await Promise.all([apiHealth(), apiAccount()]);
      setHealth(h);
      setAccount(a);
    } catch (e: any) {
      setError(e?.message || String(e));
      setHealth(null);
      setAccount(null);
    }
  };

  useEffect(() => { refresh(); }, [apiBaseUrl, apiToken]);

  const onSave = () => {
    setApi(url.trim(), token.trim());
    Alert.alert('Saved', 'API endpoint updated');
  };

  return (
    <ScrollView
      style={{ flex: 1, backgroundColor: c.bgBase }}
      contentContainerStyle={{ padding: space.md }}
    >
      <Card label="API endpoint">
        <Text style={{ color: c.textDim, fontSize: fontSize.xs, marginBottom: 4 }}>Base URL</Text>
        <TextInput
          value={url}
          onChangeText={setUrl}
          autoCapitalize="none"
          style={{
            backgroundColor: c.bgCard2, color: c.text,
            borderColor: c.border, borderWidth: 1, borderRadius: radius.sm,
            padding: 10, marginBottom: 12, fontFamily: 'monospace', fontSize: fontSize.sm,
          }}
        />
        <Text style={{ color: c.textDim, fontSize: fontSize.xs, marginBottom: 4 }}>API Token</Text>
        <TextInput
          value={token}
          onChangeText={setToken}
          autoCapitalize="none"
          secureTextEntry
          style={{
            backgroundColor: c.bgCard2, color: c.text,
            borderColor: c.border, borderWidth: 1, borderRadius: radius.sm,
            padding: 10, marginBottom: 12, fontFamily: 'monospace', fontSize: fontSize.sm,
          }}
        />
        <Button onPress={onSave} label="Save" />
      </Card>

      <Card label="Connection">
        {error && <Text style={{ color: c.red }}>{error}</Text>}
        {health && (
          <Row k="API health" v={health.ok ? '● Online' : '● Offline'}
                color={health.ok ? c.green : c.red} />
        )}
      </Card>

      {account && (
        <Card label="Account">
          <Row k="Mode" v={account.mode}
                color={account.mode === 'LIVE' ? c.green : c.amber} />
          <Row k="Capital" v={`Rs.${account.capital.toLocaleString('en-IN')}`} />
          <Row k="Daily loss cap" v={`-Rs.${account.daily_loss_cap.toLocaleString('en-IN')}`}
                color={c.red} />
          <Row k="Max positions" v={account.max_concurrent_positions} />
        </Card>
      )}

      {account && (
        <Card label="Broker">
          <Row k="Provider" v={account.broker} />
          <Row k="Auth method" v={account.auth_method} />
          <Row k="Status" v={account.auth_status}
                color={account.auth_status === 'Ready' ? c.green : c.amber} />
          <Row k="Exchange" v={account.exchange} />
          <Row k="Timeframe" v={`${account.timeframe_min}m`} />
        </Card>
      )}

      <Card label="Theme">
        <View style={{ flexDirection: 'row', gap: 8 }}>
          <Button
            onPress={() => setTheme('dark')}
            label={`Dark${theme === 'dark' ? ' ●' : ''}`}
            variant={theme === 'dark' ? 'primary' : 'secondary'}
            style={{ flex: 1 }}
          />
          <Button
            onPress={() => setTheme('light')}
            label={`Light${theme === 'light' ? ' ●' : ''}`}
            variant={theme === 'light' ? 'primary' : 'secondary'}
            style={{ flex: 1 }}
          />
        </View>
      </Card>
    </ScrollView>
  );
}
