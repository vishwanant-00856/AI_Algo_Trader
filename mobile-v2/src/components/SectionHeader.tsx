/**
 * SectionHeader — uppercase caption + optional secondary text, mirrors the
 * desktop's "▸ COST REALITY CHECK · WHAT THE BROKER TOOK" style.
 *
 * Pattern: caption font, text-dim color, dot separator between primary and
 * secondary text. The dot is rendered as a typographic mid-dot ( · ).
 */
import React from "react";
import { View, Text } from "react-native";
import { useTheme } from "../theme/useTheme";

interface SectionHeaderProps {
  title: string;
  subtitle?: string;
  right?: React.ReactNode;
}

export function SectionHeader({ title, subtitle, right }: SectionHeaderProps) {
  const theme = useTheme();
  return (
    <View
      style={{
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        marginBottom: theme.spacing.sm,
      }}
    >
      <View style={{ flexDirection: "row", alignItems: "center", flex: 1, flexWrap: "wrap" }}>
        <Text style={[theme.type.caption, { color: theme.colors.textDim }]}>{title}</Text>
        {subtitle && (
          <>
            <Text style={[theme.type.caption, { color: theme.colors.textMute, marginHorizontal: 6 }]}>·</Text>
            <Text style={[theme.type.caption, { color: theme.colors.textMute }]}>{subtitle}</Text>
          </>
        )}
      </View>
      {right ? <View>{right}</View> : null}
    </View>
  );
}
