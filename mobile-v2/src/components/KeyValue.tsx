/**
 * KeyValue — one-line label-value row.
 *
 * Used in detail panels (position card, trade detail, settings). Label
 * left-aligned dim; value right-aligned, mono by default for numbers.
 */
import React from "react";
import { View, Text } from "react-native";
import { useTheme } from "../theme/useTheme";

interface KeyValueProps {
  label: string;
  value: string;
  valueTone?: "default" | "pos" | "neg" | "muted";
  mono?: boolean;
}

export function KeyValue({ label, value, valueTone = "default", mono = true }: KeyValueProps) {
  const theme = useTheme();
  const valueColor =
    valueTone === "pos"   ? theme.colors.green :
    valueTone === "neg"   ? theme.colors.red   :
    valueTone === "muted" ? theme.colors.textDim :
                            theme.colors.text;

  return (
    <View
      style={{
        flexDirection: "row",
        justifyContent: "space-between",
        alignItems: "center",
        paddingVertical: theme.spacing.xs,
      }}
    >
      <Text style={[theme.type.body, { color: theme.colors.textDim }]}>{label}</Text>
      <Text
        style={[
          mono ? theme.type.mono : theme.type.body,
          { color: valueColor, fontWeight: "600" },
        ]}
      >
        {value}
      </Text>
    </View>
  );
}
