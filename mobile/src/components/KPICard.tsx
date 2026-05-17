import React from 'react';
import { View, Text } from 'react-native';
import { useTheme } from './Card';
import { radius, space, fontSize, fontWeight } from '@/theme/tokens';

export function KPICard({
  label, value, sub, tone,
}: { label: string; value: string; sub?: string; tone?: 'pos' | 'neg' | 'neu' }) {
  const c = useTheme();
  const valueColor = tone === 'pos' ? c.green : tone === 'neg' ? c.red : c.textStrong;
  const pillBg = tone === 'pos' ? c.greenSoft : tone === 'neg' ? c.redSoft : c.primarySoft;
  const pillFg = tone === 'pos' ? c.green : tone === 'neg' ? c.red : c.primary;

  return (
    <View
      style={{
        flex: 1,
        backgroundColor: c.bgCard,
        borderColor: c.borderSoft,
        borderWidth: 1,
        borderRadius: radius.md,
        padding: space.md,
        minWidth: 0,
      }}
    >
      <Text
        style={{
          color: c.textDim,
          fontSize: fontSize.xs,
          fontWeight: fontWeight.semibold,
          letterSpacing: 1,
          textTransform: 'uppercase',
          marginBottom: 4,
        }}
      >
        {label}
      </Text>
      <Text
        style={{
          color: valueColor,
          fontSize: fontSize.xl,
          fontWeight: fontWeight.bold,
          letterSpacing: -0.4,
        }}
        numberOfLines={1}
      >
        {value}
      </Text>
      {sub && (
        <View
          style={{
            backgroundColor: pillBg,
            alignSelf: 'flex-start',
            paddingHorizontal: 8,
            paddingVertical: 2,
            borderRadius: radius.pill,
            marginTop: 6,
          }}
        >
          <Text
            style={{
              color: pillFg,
              fontSize: 11,
              fontWeight: fontWeight.semibold,
            }}
          >
            {sub}
          </Text>
        </View>
      )}
    </View>
  );
}
