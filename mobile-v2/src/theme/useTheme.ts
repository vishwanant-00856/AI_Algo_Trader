/**
 * useTheme — hook that returns the active theme bundle.
 *
 * Reads the user's preference from the Zustand app store; falls back to the
 * OS-level appearance. Single source of truth for theming across every
 * screen + component.
 */
import { useColorScheme } from "react-native";
import { useAppStore } from "../store/useAppStore";
import { darkTheme, lightTheme, type Theme } from "./tokens";

export function useTheme(): Theme {
  const systemScheme = useColorScheme();           // 'light' | 'dark' | null
  const userPref = useAppStore((s) => s.themePref); // 'system' | 'dark' | 'light'

  const resolved =
    userPref === "system"
      ? (systemScheme === "light" ? "light" : "dark")
      : userPref;

  return resolved === "light" ? lightTheme : darkTheme;
}
