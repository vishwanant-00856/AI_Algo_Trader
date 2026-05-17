import React from 'react';
import { Pressable, Text, ViewStyle } from 'react-native';
import { useTheme } from './Card';
import { radius, fontSize, fontWeight } from '@/theme/tokens';

type Props = {
  onPress: () => void;
  label: string;
  variant?: 'primary' | 'secondary' | 'danger';
  disabled?: boolean;
  style?: ViewStyle;
};

export function Button({ onPress, label, variant = 'primary', disabled, style }: Props) {
  const c = useTheme();
  const bg =
    variant === 'primary' ? c.primary :
    variant === 'danger' ? c.red :
    c.bgCard2;
  const fg = variant === 'secondary' ? c.text : '#fff';
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [
        {
          backgroundColor: bg,
          opacity: disabled ? 0.5 : pressed ? 0.85 : 1,
          paddingVertical: 12,
          paddingHorizontal: 16,
          borderRadius: radius.md,
          alignItems: 'center',
          borderWidth: variant === 'secondary' ? 1 : 0,
          borderColor: c.border,
        },
        style,
      ]}
    >
      <Text style={{ color: fg, fontSize: fontSize.md, fontWeight: fontWeight.semibold }}>
        {label}
      </Text>
    </Pressable>
  );
}
