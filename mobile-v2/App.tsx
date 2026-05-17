/**
 * The Terminal · mobile-v2 entry point.
 *
 * Three-tab bottom-navigator: Today / Research / More. Detail flows
 * (halt confirm, trade detail, all-trades, preset editor) live in
 * bottom sheets opened from inside screens — they don't take new
 * routes. This keeps the navigation surface flat and one-handed.
 */
import "react-native-gesture-handler";
import React from "react";
import { NavigationContainer, DefaultTheme, DarkTheme } from "@react-navigation/native";
import { createBottomTabNavigator } from "@react-navigation/bottom-tabs";
import { GestureHandlerRootView } from "react-native-gesture-handler";
import { SafeAreaProvider } from "react-native-safe-area-context";
import { Text, View } from "react-native";

import { useTheme } from "./src/theme/useTheme";
import { TodayScreen } from "./src/screens/TodayScreen";
import { ResearchScreen } from "./src/screens/ResearchScreen";
import { MoreScreen } from "./src/screens/MoreScreen";

const Tab = createBottomTabNavigator();

function TabIcon({ glyph, color }: { glyph: string; color: string }) {
  return (
    <Text style={{ fontSize: 22, color, fontWeight: "600" }}>{glyph}</Text>
  );
}

function Tabs() {
  const theme = useTheme();
  return (
    <Tab.Navigator
      screenOptions={{
        headerShown: false,
        tabBarActiveTintColor: theme.colors.primary,
        tabBarInactiveTintColor: theme.colors.textMute,
        tabBarStyle: {
          backgroundColor: theme.colors.surface,
          borderTopColor: theme.colors.border,
          height: 64,
          paddingTop: 6,
          paddingBottom: 8,
        },
        tabBarLabelStyle: {
          fontSize: 11,
          fontWeight: "600",
          letterSpacing: 0.4,
        },
      }}
    >
      <Tab.Screen
        name="Today"
        component={TodayScreen}
        options={{
          tabBarLabel: "Today",
          tabBarIcon: ({ color }) => <TabIcon glyph="◐" color={color} />,
        }}
      />
      <Tab.Screen
        name="Research"
        component={ResearchScreen}
        options={{
          tabBarLabel: "Research",
          tabBarIcon: ({ color }) => <TabIcon glyph="◇" color={color} />,
        }}
      />
      <Tab.Screen
        name="More"
        component={MoreScreen}
        options={{
          tabBarLabel: "More",
          tabBarIcon: ({ color }) => <TabIcon glyph="≡" color={color} />,
        }}
      />
    </Tab.Navigator>
  );
}

export default function App() {
  const theme = useTheme();
  const navTheme = theme.name === "dark" ? DarkTheme : DefaultTheme;
  return (
    <GestureHandlerRootView style={{ flex: 1, backgroundColor: theme.colors.bg }}>
      <SafeAreaProvider>
        <NavigationContainer
          theme={{
            ...navTheme,
            colors: {
              ...navTheme.colors,
              background: theme.colors.bg,
              card: theme.colors.surface,
              text: theme.colors.text,
              border: theme.colors.border,
              primary: theme.colors.primary,
            },
          }}
        >
          <Tabs />
        </NavigationContainer>
      </SafeAreaProvider>
    </GestureHandlerRootView>
  );
}
