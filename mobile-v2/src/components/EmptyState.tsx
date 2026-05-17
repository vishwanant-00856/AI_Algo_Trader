/**
 * EmptyState — centered illustration + label + optional CTA.
 * Used when a screen has no data (e.g. no presets, no alerts, market closed).
 */
import React from "react";
import { View, Text } from "react-native";
import { useTheme } from "../theme/useTheme";
import { Button } from "./Button";

interface EmptyStateProps {
  icon?: string;          // emoji or single glyph
  title: string;
  subtitle?: string;
  ctaLabel?: string;
  onCta?: () => void;
}

export function EmptyState({ icon = "◌", title, subtitle, ctaLabel, onCta }: EmptyStateProps) {
  const theme = useTheme();
  return (
    <View
      style={{
        alignItems: "center",
        justifyContent: "center",
        padding: theme.spacing.xxl,
        gap: theme.spacing.md,
      }}
    >
      <Text style={{ fontSize: 48, color: theme.colors.textMute }}>{icon}</Text>
      <Text style={[theme.type.title, { color: theme.colors.text, textAlign: "center" }]}>
        {title}
      </Text>
      {subtitle && (
        <Text
          style={[
            theme.type.body,
            { color: theme.colors.textDim, textAlign: "center", maxWidth: 280 },
          ]}
        >
          {subtitle}
        </Text>
      )}
      {ctaLabel && onCta && (
        <View style={{ marginTop: theme.spacing.md, alignSelf: "stretch" }}>
          <Button label={ctaLabel} onPress={onCta} variant="secondary" />
        </View>
      )}
    </View>
  );
}
