/**
 * Card — themed surface with consistent border/radius/padding.
 *
 * Variants:
 *   default  — standard surface
 *   elevated — adds a subtle shadow (raised elevation)
 *   accent   — colored left border (4px, primary by default), for highlighting
 */
import React from "react";
import { View, ViewStyle, StyleProp } from "react-native";
import { useTheme } from "../theme/useTheme";

export type CardVariant = "default" | "elevated" | "accent";
export type CardAccent = "primary" | "green" | "red" | "amber";

interface CardProps {
  children: React.ReactNode;
  variant?: CardVariant;
  accent?: CardAccent;
  style?: StyleProp<ViewStyle>;
}

export function Card({ children, variant = "default", accent = "primary", style }: CardProps) {
  const theme = useTheme();
  const accentColor =
    accent === "green" ? theme.colors.green :
    accent === "red"   ? theme.colors.red   :
    accent === "amber" ? theme.colors.amber :
                         theme.colors.primary;

  return (
    <View
      style={[
        {
          backgroundColor: theme.colors.surface,
          borderWidth: 1,
          borderColor: theme.colors.border,
          borderRadius: theme.radius.lg,
          padding: theme.spacing.lg,
          gap: theme.spacing.sm,
        },
        variant === "elevated" && theme.elevation("raised"),
        variant === "accent" && {
          borderLeftWidth: 4,
          borderLeftColor: accentColor,
        },
        style,
      ]}
    >
      {children}
    </View>
  );
}
