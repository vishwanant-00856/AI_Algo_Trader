/**
 * MoreScreen — settings, AI chat link, about. Stacked-list pattern.
 *
 * Inline settings form (no nested screens for v1): API URL + token + theme
 * + test Telegram + version. AI Chat is a coming-soon row for now —
 * desktop's AI Co-Pilot is feature-rich enough that mobile gets a deferred
 * version in Phase G.
 */
import React, { useState, useCallback, useEffect } from "react";
import { View, Text, TextInput, Alert, Pressable } from "react-native";
import * as Haptics from "expo-haptics";

import { Screen } from "../components/Screen";
import { Card } from "../components/Card";
import { Button } from "../components/Button";
import { Pill } from "../components/Pill";
import { Loading } from "../components/Loading";
import { ErrorBanner } from "../components/ErrorBanner";
import { SectionHeader } from "../components/SectionHeader";
import { KeyValue } from "../components/KeyValue";
import { useTheme } from "../theme/useTheme";
import { useAppStore, type ThemePref } from "../store/useAppStore";
import { getHealth, getAccount, testNotify } from "../api/client";

export function MoreScreen() {
  const theme = useTheme();
  const { apiUrl, apiToken, themePref, setApiUrl, setApiToken, setThemePref } = useAppStore();

  const [draftUrl, setDraftUrl] = useState(apiUrl);
  const [draftToken, setDraftToken] = useState(apiToken);
  const [health, setHealth] = useState<any>(null);
  const [account, setAccount] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const probe = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const h = await getHealth();
      setHealth(h);
      try {
        const a = await getAccount();
        setAccount(a);
      } catch {
        setAccount(null);
      }
    } catch (e: any) {
      setError(e?.message || "couldn't reach backend");
      setHealth(null);
      setAccount(null);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    probe();
  }, [probe, apiUrl, apiToken]);

  const saveApi = useCallback(() => {
    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    setApiUrl(draftUrl);
    setApiToken(draftToken);
  }, [draftUrl, draftToken, setApiUrl, setApiToken]);

  const cycleTheme = useCallback(() => {
    Haptics.selectionAsync();
    const next: ThemePref =
      themePref === "system" ? "dark" : themePref === "dark" ? "light" : "system";
    setThemePref(next);
  }, [themePref, setThemePref]);

  const sendTelegramTest = useCallback(async () => {
    try {
      Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
      await testNotify();
      Alert.alert("Test sent", "If Telegram is configured on the backend, you should see a message.");
    } catch (e: any) {
      if (e?.response?.status === 404) {
        Alert.alert(
          "Endpoint not enabled",
          "Mount the addons router in api.py to use this. See mobile-v2/backend/api_addons.py."
        );
      } else {
        Alert.alert("Send failed", e?.message || "network error");
      }
    }
  }, []);

  return (
    <Screen>
      {/* Backend connection */}
      <Card>
        <SectionHeader
          title="Backend"
          right={
            health ? <Pill label="ONLINE" variant="pos" size="sm" /> : <Pill label="OFFLINE" variant="neg" size="sm" />
          }
        />
        <Text style={[theme.type.body, { color: theme.colors.textDim }]}>API URL</Text>
        <TextInput
          value={draftUrl}
          onChangeText={setDraftUrl}
          autoCapitalize="none"
          autoCorrect={false}
          placeholder="http://192.168.0.108:8000"
          placeholderTextColor={theme.colors.textMute}
          style={[
            theme.type.mono,
            {
              color: theme.colors.text,
              backgroundColor: theme.colors.surfaceAlt,
              borderRadius: theme.radius.md,
              paddingHorizontal: theme.spacing.md,
              paddingVertical: theme.spacing.sm,
              borderWidth: 1,
              borderColor: theme.colors.border,
            },
          ]}
        />
        <Text style={[theme.type.body, { color: theme.colors.textDim, marginTop: theme.spacing.sm }]}>
          API Token (X-API-Token)
        </Text>
        <TextInput
          value={draftToken}
          onChangeText={setDraftToken}
          autoCapitalize="none"
          autoCorrect={false}
          secureTextEntry
          placeholder="paste TERMINAL_API_TOKEN here"
          placeholderTextColor={theme.colors.textMute}
          style={[
            theme.type.mono,
            {
              color: theme.colors.text,
              backgroundColor: theme.colors.surfaceAlt,
              borderRadius: theme.radius.md,
              paddingHorizontal: theme.spacing.md,
              paddingVertical: theme.spacing.sm,
              borderWidth: 1,
              borderColor: theme.colors.border,
            },
          ]}
        />
        <View style={{ flexDirection: "row", gap: theme.spacing.sm, marginTop: theme.spacing.sm }}>
          <View style={{ flex: 1 }}>
            <Button label="Save" onPress={saveApi} variant="primary" />
          </View>
          <View style={{ flex: 1 }}>
            <Button label="Test" onPress={probe} variant="secondary" loading={busy} />
          </View>
        </View>
        {error && <ErrorBanner message={error} onRetry={probe} />}
      </Card>

      {/* Account */}
      {account && (
        <Card>
          <SectionHeader title="Account" subtitle="Groww" />
          {account.user_name && <KeyValue label="Name" value={account.user_name} />}
          {account.user_short_name && <KeyValue label="ID" value={account.user_short_name} />}
          {account.broker && <KeyValue label="Broker" value={account.broker} />}
          {account.dry_run !== undefined && (
            <KeyValue label="Mode" value={account.dry_run ? "DRY RUN" : "LIVE"} valueTone={account.dry_run ? "muted" : "neg"} />
          )}
        </Card>
      )}

      {/* Appearance */}
      <Card>
        <SectionHeader title="Appearance" />
        <Pressable
          onPress={cycleTheme}
          style={{
            flexDirection: "row",
            alignItems: "center",
            justifyContent: "space-between",
            paddingVertical: theme.spacing.sm,
          }}
        >
          <Text style={[theme.type.body, { color: theme.colors.text }]}>Theme</Text>
          <Pill
            label={themePref === "system" ? "AUTO" : themePref === "dark" ? "DARK" : "LIGHT"}
            variant="muted"
          />
        </Pressable>
      </Card>

      {/* Notifications */}
      <Card>
        <SectionHeader title="Notifications" />
        <Text style={[theme.type.body, { color: theme.colors.textDim }]}>
          Telegram bot alerts are mirrored in the Today tab's feed. Configure
          TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID in the backend's .env to
          enable.
        </Text>
        <View style={{ marginTop: theme.spacing.sm }}>
          <Button label="Send test alert" onPress={sendTelegramTest} variant="secondary" />
        </View>
      </Card>

      {/* About */}
      <Card>
        <SectionHeader title="About" />
        <KeyValue label="App" value="The Terminal" />
        <KeyValue label="Version" value="1.0.0" />
        <KeyValue label="Platform" value="Expo SDK 51" />
        <Text style={[theme.type.body, { color: theme.colors.textMute, marginTop: theme.spacing.sm }]}>
          Personal algo-trading research tool. Connects to your own Groww
          account via the desktop API. No advice, no managed funds.
        </Text>
      </Card>
    </Screen>
  );
}
