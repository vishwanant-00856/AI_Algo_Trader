/**
 * Button — three variants, mobile-tap-sized.
 *
 *   primary   — filled indigo, white text. Main CTAs (Run, Confirm).
 *   secondary — outline + tinted bg. Less-emphatic actions.
 *   danger    — filled red. Halt, destructive.
 *
 * 48px min height (Apple HIG + Material Design recommended tap target).
 * Full-width by default; pass `fullWidth={false}` for inline use.
 */
import React from "react";
import { Pressable, Text, View, ActivityIndicator, ViewStyle, StyleProp } from "react-native";
import { useTheme } from "../theme/useTheme";

export type ButtonVariant = "primary" | "secondary" | "danger";

interface ButtonProps {
  label: string;
  onPress: () => void;
  variant?: ButtonVariant;
  fullWidth?: boolean;
  loading?: boolean;
  disabled?: boolean;
  icon?: React.ReactNode;
  style?: StyleProp<ViewStyle>;
}

export function Button({
  label,
  onPress,
  variant = "primary",
  fullWidth = true,
  loading = false,
  disabled = false,
  icon,
  style,
}: ButtonProps) {
  const theme = useTheme();

  const colors = {
    primary: {
      bg: theme.colors.primary,
      bgPressed: "#4f52d6",   // darker indigo
      fg: "#ffffff",
      border: "transparent",
    },
    secondary: {
      bg: theme.colors.primarySoft,
      bgPressed: theme.colors.primarySoft,
      fg: theme.colors.primary,
      border: theme.colors.primary,
    },
    danger: {
      bg: theme.colors.red,
      bgPressed: "#c12c2c",
      fg: "#ffffff",
      border: "transparent",
    },
  }[variant];

  return (
    <Pressable
      onPress={onPress}
      disabled={disabled || loading}
      style={({ pressed }) => [
        {
          height: 48,
          paddingHorizontal: theme.spacing.lg,
          borderRadius: theme.radius.md,
          borderWidth: variant === "secondary" ? 1 : 0,
          borderColor: colors.border,
          backgroundColor: pressed ? colors.bgPressed : colors.bg,
          opacity: disabled ? 0.45 : 1,
          flexDirection: "row",
          alignItems: "center",
          justifyContent: "center",
          gap: theme.spacing.sm,
          width: fullWidth ? "100%" : undefined,
        },
        style,
      ]}
    >
      {loading ? (
        <ActivityIndicator color={colors.fg} />
      ) : (
        <>
          {icon ? <View>{icon}</View> : null}
          <Text style={{ color: colors.fg, fontSize: 16, fontWeight: "600", letterSpacing: 0.2 }}>
            {label}
          </Text>
        </>
      )}
    </Pressable>
  );
}
