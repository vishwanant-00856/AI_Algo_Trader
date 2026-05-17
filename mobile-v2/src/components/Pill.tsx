/**
 * Pill — compact status badge.
 *
 * Variants: pos (green), neg (red), neutral (indigo), warning (amber).
 * Used for runner status, P&L direction, trade-side indicators.
 */
import React from "react";
import { View, Text } from "react-native";
import { useTheme } from "../theme/useTheme";

export type PillVariant = "pos" | "neg" | "neutral" | "warning" | "muted";

interface PillProps {
  label: string;
  variant?: PillVariant;
  size?: "sm" | "md";
}

export function Pill({ label, variant = "neutral", size = "md" }: PillProps) {
  const theme = useTheme();

  const bg =
    variant === "pos"     ? theme.colors.greenSoft   :
    variant === "neg"     ? theme.colors.redSoft     :
    variant === "warning" ? theme.colors.amberSoft   :
    variant === "muted"   ? theme.colors.surfaceAlt  :
                            theme.colors.primarySoft;

  const fg =
    variant === "pos"     ? theme.colors.green       :
    variant === "neg"     ? theme.colors.red         :
    variant === "warning" ? theme.colors.amber       :
    variant === "muted"   ? theme.colors.textDim     :
                            theme.colors.primary;

  const verticalPad = size === "sm" ? 2 : 4;
  const horizontalPad = size === "sm" ? theme.spacing.sm : theme.spacing.md;
  const fontSize = size === "sm" ? 10 : 12;

  return (
    <View
      style={{
        backgroundColor: bg,
        paddingVertical: verticalPad,
        paddingHorizontal: horizontalPad,
        borderRadius: theme.radius.pill,
        alignSelf: "flex-start",
      }}
    >
      <Text
        style={{
          color: fg,
          fontSize,
          fontWeight: "700",
          letterSpacing: 0.6,
        }}
      >
        {label}
      </Text>
    </View>
  );
}
