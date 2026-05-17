/**
 * IconButton — square icon-only button (header actions, floating actions).
 * Caller passes any React node as icon (emoji, vector icon, custom SVG).
 */
import React from "react";
import { Pressable, View, ViewStyle, StyleProp } from "react-native";
import { useTheme } from "../theme/useTheme";

interface IconButtonProps {
  icon: React.ReactNode;
  onPress: () => void;
  size?: number;
  tinted?: boolean;
  style?: StyleProp<ViewStyle>;
}

export function IconButton({ icon, onPress, size = 40, tinted = false, style }: IconButtonProps) {
  const theme = useTheme();
  return (
    <Pressable
      onPress={onPress}
      style={({ pressed }) => [
        {
          width: size,
          height: size,
          borderRadius: theme.radius.md,
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: tinted ? theme.colors.surfaceAlt : "transparent",
          opacity: pressed ? 0.6 : 1,
        },
        style,
      ]}
    >
      <View>{icon}</View>
    </Pressable>
  );
}
