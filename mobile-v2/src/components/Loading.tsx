/**
 * Loading — themed activity indicator with an optional label.
 * Replaces every ad-hoc <ActivityIndicator /> in screens.
 */
import React from "react";
import { View, Text, ActivityIndicator } from "react-native";
import { useTheme } from "../theme/useTheme";

interface LoadingProps {
  label?: string;
  inline?: boolean;
}

export function Loading({ label, inline = false }: LoadingProps) {
  const theme = useTheme();
  return (
    <View
      style={{
        flexDirection: inline ? "row" : "column",
        alignItems: "center",
        justifyContent: "center",
        gap: theme.spacing.sm,
        padding: inline ? 0 : theme.spacing.xl,
      }}
    >
      <ActivityIndicator size={inline ? "small" : "large"} color={theme.colors.primary} />
      {label && (
        <Text style={[theme.type.body, { color: theme.colors.textDim }]}>{label}</Text>
      )}
    </View>
  );
}
