import 'react-native-gesture-handler';
import React from 'react';
import { StatusBar } from 'expo-status-bar';
import { NavigationContainer, DefaultTheme, DarkTheme } from '@react-navigation/native';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { Text } from 'react-native';
import { useAppStore } from '@/store/useAppStore';
import { dark, light } from '@/theme/tokens';

import { LiveScreen } from '@/screens/LiveScreen';
import { SetupScreen } from '@/screens/SetupScreen';
import { BacktestScreen } from '@/screens/BacktestScreen';
import { AIChatScreen } from '@/screens/AIChatScreen';
import { SettingsScreen } from '@/screens/SettingsScreen';

const Tab = createBottomTabNavigator();

const TabIcon = (label: string) => ({ color }: { color: string }) =>
  <Text style={{ color, fontSize: 11, fontWeight: '700' }}>{label}</Text>;

export default function App() {
  const themeName = useAppStore((s) => s.theme);
  const c = themeName === 'light' ? light : dark;

  const navTheme = themeName === 'light'
    ? {
        ...DefaultTheme,
        colors: { ...DefaultTheme.colors, background: c.bgBase, card: c.bgCard,
                   text: c.text, primary: c.primary, border: c.borderSoft },
      }
    : {
        ...DarkTheme,
        colors: { ...DarkTheme.colors, background: c.bgBase, card: c.bgCard,
                   text: c.text, primary: c.primary, border: c.borderSoft },
      };

  return (
    <NavigationContainer theme={navTheme}>
      <StatusBar style={themeName === 'light' ? 'dark' : 'light'} />
      <Tab.Navigator
        screenOptions={{
          headerStyle: { backgroundColor: c.bgCard },
          headerTitleStyle: { color: c.text, fontWeight: '700' },
          tabBarStyle: { backgroundColor: c.bgCard, borderTopColor: c.borderSoft },
          tabBarActiveTintColor: c.primary,
          tabBarInactiveTintColor: c.textMute,
          tabBarLabelStyle: { fontSize: 10, fontWeight: '700' },
        }}
      >
        <Tab.Screen name="Live"     component={LiveScreen}     options={{ tabBarIcon: TabIcon('●')   }} />
        <Tab.Screen name="Setup"    component={SetupScreen}    options={{ tabBarIcon: TabIcon('⚙')  }} />
        <Tab.Screen name="Results"  component={BacktestScreen} options={{ tabBarIcon: TabIcon('▤')   }} />
        <Tab.Screen name="T-Agent"  component={AIChatScreen}   options={{ tabBarIcon: TabIcon('AI') }} />
        <Tab.Screen name="Settings" component={SettingsScreen} options={{ tabBarIcon: TabIcon('⚒')  }} />
      </Tab.Navigator>
    </NavigationContainer>
  );
}
