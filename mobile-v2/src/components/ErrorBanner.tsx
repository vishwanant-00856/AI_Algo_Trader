/**
 * ErrorBanner — inline retry-able error chip.
 * Use after every network call that can fail.
 */
import React from "react";
import { View, Text, Pressable } from "react-native";
import { useTheme } from "../theme/useTheme";

interface ErrorBannerProps {
  message: string;
  onRetry?: () => void;
}

export function ErrorBanner({ message, onRetry }: ErrorBannerProps) {
  const theme = useTheme();
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        gap: theme.spacing.sm,
        backgroundColor: theme.colors.redSoft,
        borderLeftWidth: 3,
        borderLeftColor: theme.colors.red,
        borderRadius: theme.radius.md,
        padding: theme.spacing.md,
      }}
    >
      <Text style={{ fontSize: 18, color: theme.colors.red }}>!</Text>
      <Text style={[theme.type.body, { flex: 1, color: theme.colors.text }]}>{message}</Text>
      {onRetry && (
        <Pressable onPress={onRetry} hitSlop={8}>
          <Text style={{ color: theme.colors.primary, fontWeight: "700" }}>RETRY</Text>
        </Pressable>
      )}
    </View>
  );
}
