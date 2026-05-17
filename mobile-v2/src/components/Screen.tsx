/**
 * Screen — top-level page wrapper.
 *
 * Handles: SafeArea (notch / dynamic island), theme bg, vertical scroll,
 * consistent edge padding. Every screen mounts directly inside one of these.
 */
import React from "react";
import { ScrollView, StatusBar, View, ViewStyle, StyleProp, RefreshControlProps } from "react-native";
import { SafeAreaView } from "react-native-safe-area-context";
import { useTheme } from "../theme/useTheme";

interface ScreenProps {
  children: React.ReactNode;
  scroll?: boolean;
  padded?: boolean;
  contentStyle?: StyleProp<ViewStyle>;
  refreshControl?: React.ReactElement<RefreshControlProps>;
}

export function Screen({
  children,
  scroll = true,
  padded = true,
  contentStyle,
  refreshControl,
}: ScreenProps) {
  const theme = useTheme();

  const paddingHorizontal = padded ? theme.spacing.lg : 0;
  const paddingVertical = padded ? theme.spacing.md : 0;

  const Body = (
    <View
      style={[
        { flex: 1, paddingHorizontal, paddingVertical, gap: theme.spacing.md },
        contentStyle,
      ]}
    >
      {children}
    </View>
  );

  return (
    <SafeAreaView
      style={{ flex: 1, backgroundColor: theme.colors.bg }}
      edges={["top", "left", "right"]}
    >
      <StatusBar
        barStyle={theme.name === "dark" ? "light-content" : "dark-content"}
        backgroundColor={theme.colors.bg}
      />
      {scroll ? (
        <ScrollView
          style={{ flex: 1 }}
          contentContainerStyle={{ flexGrow: 1 }}
          refreshControl={refreshControl}
          showsVerticalScrollIndicator={false}
        >
          {Body}
        </ScrollView>
      ) : (
        Body
      )}
    </SafeAreaView>
  );
}
