import React from 'react';
import { View, Text, StyleSheet, ViewStyle } from 'react-native';
import { useAppStore } from '@/store/useAppStore';
import { dark, light, radius, space, fontSize, fontWeight } from '@/theme/tokens';

export function useTheme() {
  const t = useAppStore((s) => s.theme);
  return t === 'light' ? light : dark;
}

export function Card({
  children, label, style,
}: { children: React.ReactNode; label?: string; style?: ViewStyle }) {
  const c = useTheme();
  return (
    <View
      style={[
        {
          backgroundColor: c.bgCard,
          borderColor: c.borderSoft,
          borderWidth: 1,
          borderRadius: radius.md,
          padding: space.lg,
          marginBottom: space.md,
        },
        style,
      ]}
    >
      {label && (
        <Text
          style={{
            color: c.textMute,
            fontSize: fontSize.xs,
            fontWeight: fontWeight.bold,
            letterSpacing: 1.2,
            marginBottom: space.sm,
            textTransform: 'uppercase',
          }}
        >
          {label}
        </Text>
      )}
      {children}
    </View>
  );
}

export function Row({
  k, v, color,
}: { k: string; v: string | number; color?: string }) {
  const c = useTheme();
  return (
    <View
      style={{
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        paddingVertical: 4,
        borderBottomWidth: StyleSheet.hairlineWidth,
        borderBottomColor: c.borderSoft,
      }}
    >
      <Text style={{ color: c.textMute, fontSize: fontSize.sm }}>{k}</Text>
      <Text
        style={{
          color: color ?? c.textStrong,
          fontSize: fontSize.sm,
          fontWeight: fontWeight.semibold,
          fontFamily: 'monospace',
        }}
      >
        {v}
      </Text>
    </View>
  );
}
