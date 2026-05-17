/**
 * Stat — the "big number" tile.
 *
 * Used everywhere KPIs need to render: today's P&L, win rate, Sharpe, etc.
 * Caption (uppercase, dim) above; big number below (display or headline size);
 * optional pill underneath for sub-context.
 *
 * Tone: pos / neg / neutral — colors the big number only. Layout-stable
 * regardless of tone.
 */
import React from "react";
import { View, Text, StyleProp, ViewStyle } from "react-native";
import { useTheme } from "../theme/useTheme";
import { Pill, type PillVariant } from "./Pill";

export type StatTone = "pos" | "neg" | "neutral";
export type StatSize = "display" | "headline" | "title";

interface StatProps {
  label: string;
  value: string;
  tone?: StatTone;
  size?: StatSize;
  pillLabel?: string;
  pillVariant?: PillVariant;
  align?: "left" | "center";
  style?: StyleProp<ViewStyle>;
}

export function Stat({
  label,
  value,
  tone = "neutral",
  size = "headline",
  pillLabel,
  pillVariant,
  align = "left",
  style,
}: StatProps) {
  const theme = useTheme();

  const valueStyle =
    size === "display"  ? theme.type.display  :
    size === "title"    ? theme.type.title    :
                          theme.type.headline;

  const color =
    tone === "pos" ? theme.colors.green :
    tone === "neg" ? theme.colors.red   :
                     theme.colors.textStrong;

  return (
    <View style={[{ gap: theme.spacing.xs, alignItems: align === "center" ? "center" : "flex-start" }, style]}>
      <Text style={[theme.type.caption, { color: theme.colors.textDim }]}>{label}</Text>
      <Text style={[valueStyle, { color }]}>{value}</Text>
      {pillLabel && (
        <View style={{ marginTop: theme.spacing.xs }}>
          <Pill label={pillLabel} variant={pillVariant ?? "neutral"} size="sm" />
        </View>
      )}
    </View>
  );
}
