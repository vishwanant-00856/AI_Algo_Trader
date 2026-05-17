import React, { useRef, useState } from 'react';
import {
  View, Text, ScrollView, TextInput, KeyboardAvoidingView, Platform, Pressable,
} from 'react-native';
import { useAppStore } from '@/store/useAppStore';
import { Card, useTheme } from '@/components/Card';
import { fontSize, fontWeight, radius, space } from '@/theme/tokens';

type Msg = { role: 'user' | 'assistant'; content: string };

const QUICK_PROMPTS = [
  ['Analyze backtest', 'Analyze the latest backtest results. What is working, what is not, and what would you change?'],
  ['Suggest strategy', 'Suggest a new strategy plugin. Justify the edge briefly, then output a complete plugin file.'],
  ['Read market', 'Read the current market state from the recent bars. Trend? Vol regime? What kind of strategy fits right now?'],
];

export function AIChatScreen() {
  const c = useTheme();
  const { apiBaseUrl, apiToken, setup } = useAppStore();
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const scrollRef = useRef<ScrollView | null>(null);

  const send = async (text?: string) => {
    const msg = (text ?? input).trim();
    if (!msg || busy) return;

    setInput('');
    const history = [...messages];
    setMessages([...history, { role: 'user', content: msg }, { role: 'assistant', content: '' }]);
    setBusy(true);

    try {
      // Use fetch with manual SSE parsing (react-native-event-source has issues on iOS)
      const res = await fetch(`${apiBaseUrl}/api/ai/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-API-Token': apiToken,
        },
        body: JSON.stringify({
          message: msg,
          history,
          context: {
            symbol: setup.symbol, exchange: setup.exchange,
            asset_class: setup.asset_class, interval: setup.interval,
            date_window: `${setup.start_date} to ${setup.end_date}`,
            capital: setup.capital, daily_loss_cap: setup.daily_loss_cap,
            risk_per_trade: setup.risk_per_trade_pct,
            max_position: setup.max_position_pct,
            strategies: setup.strategies,
          },
        }),
      });

      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      const reader = (res.body as any).getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let assistantText = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data || data === '{}') continue;
          try {
            const obj = JSON.parse(data);
            if (obj.text) {
              assistantText += obj.text;
              setMessages((m) => {
                const next = [...m];
                next[next.length - 1] = { role: 'assistant', content: assistantText };
                return next;
              });
              scrollRef.current?.scrollToEnd({ animated: false });
            }
          } catch {/* ignore */}
        }
      }
    } catch (e: any) {
      setMessages((m) => {
        const next = [...m];
        next[next.length - 1] = { role: 'assistant', content: `**Error**: ${e?.message || e}` };
        return next;
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <KeyboardAvoidingView
      style={{ flex: 1, backgroundColor: c.bgBase }}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      keyboardVerticalOffset={80}
    >
      <ScrollView
        ref={scrollRef}
        style={{ flex: 1 }}
        contentContainerStyle={{ padding: space.md, paddingBottom: 80 }}
        onContentSizeChange={() => scrollRef.current?.scrollToEnd({ animated: false })}
      >
        {messages.length === 0 && (
          <Card>
            <Text style={{ color: c.textStrong, fontWeight: '700', fontSize: fontSize.md, marginBottom: space.sm }}>
              T-Agent · Trading Agent
            </Text>
            <Text style={{ color: c.textDim, fontSize: fontSize.sm, marginBottom: space.lg }}>
              Ask anything about your strategies, market, or trades.
            </Text>
            <View style={{ gap: 8 }}>
              {QUICK_PROMPTS.map(([label, prompt]) => (
                <Pressable
                  key={label}
                  onPress={() => send(prompt)}
                  style={({ pressed }) => ({
                    backgroundColor: pressed ? c.primarySoft : c.bgCard2,
                    borderColor: c.border,
                    borderWidth: 1,
                    borderRadius: radius.md,
                    padding: space.md,
                  })}
                >
                  <Text style={{ color: c.text, fontWeight: fontWeight.semibold, fontSize: fontSize.sm }}>
                    {label}
                  </Text>
                  <Text style={{ color: c.textMute, fontSize: 11, marginTop: 2 }} numberOfLines={1}>
                    {prompt}
                  </Text>
                </Pressable>
              ))}
            </View>
          </Card>
        )}

        {messages.map((m, i) => (
          <View
            key={i}
            style={{
              backgroundColor: m.role === 'user' ? c.primarySoft : c.bgCard,
              borderColor: m.role === 'user' ? c.primary : c.borderSoft,
              borderWidth: 1,
              borderRadius: radius.md,
              padding: space.md,
              marginBottom: space.sm,
            }}
          >
            <Text style={{
              color: c.textMute, fontSize: 10, fontWeight: '700',
              letterSpacing: 1, marginBottom: 4, textTransform: 'uppercase',
            }}>
              {m.role}
            </Text>
            <Text style={{ color: c.text, fontSize: fontSize.sm, lineHeight: 20 }}>
              {m.content || (busy && i === messages.length - 1 ? '…' : '')}
            </Text>
          </View>
        ))}
      </ScrollView>

      {/* Composer */}
      <View
        style={{
          padding: space.sm,
          backgroundColor: c.bgCard,
          borderTopColor: c.borderSoft,
          borderTopWidth: 1,
        }}
      >
        <View style={{ flexDirection: 'row', alignItems: 'flex-end', gap: 8 }}>
          <TextInput
            value={input}
            onChangeText={setInput}
            placeholder="Describe what you want to build…"
            placeholderTextColor={c.textMute}
            multiline
            style={{
              flex: 1,
              backgroundColor: c.bgCard2,
              color: c.text,
              borderColor: c.border,
              borderWidth: 1,
              borderRadius: radius.md,
              padding: 10,
              maxHeight: 100,
              fontSize: fontSize.sm,
            }}
            onSubmitEditing={() => send()}
          />
          <Pressable
            onPress={() => send()}
            disabled={!input.trim() || busy}
            style={({ pressed }) => ({
              width: 44, height: 44,
              borderRadius: 22,
              backgroundColor: input.trim() && !busy ? c.primary : c.bgCard2,
              alignItems: 'center', justifyContent: 'center',
              opacity: pressed ? 0.85 : 1,
            })}
          >
            <Text style={{ color: '#fff', fontSize: 18, fontWeight: '700' }}>↑</Text>
          </Pressable>
        </View>
      </View>
    </KeyboardAvoidingView>
  );
}
