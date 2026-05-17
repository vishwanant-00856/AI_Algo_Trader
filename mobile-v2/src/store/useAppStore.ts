/**
 * App-wide Zustand store. Persisted to AsyncStorage.
 *
 * Holds:
 *   - API URL + auth token (user configures in Settings)
 *   - Theme preference (system / dark / light)
 *   - Current preset selection for the Research tab
 */
import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";
import AsyncStorage from "@react-native-async-storage/async-storage";

export type ThemePref = "system" | "dark" | "light";

export interface AppState {
  apiUrl: string;
  apiToken: string;
  themePref: ThemePref;
  currentPresetId: string | null;

  setApiUrl: (url: string) => void;
  setApiToken: (token: string) => void;
  setThemePref: (p: ThemePref) => void;
  setCurrentPresetId: (id: string | null) => void;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      apiUrl: "http://192.168.0.108:8000",  // override in Settings
      apiToken: "",
      themePref: "system",
      currentPresetId: null,

      setApiUrl: (url) => set({ apiUrl: url.replace(/\/$/, "") }),
      setApiToken: (token) => set({ apiToken: token.trim() }),
      setThemePref: (p) => set({ themePref: p }),
      setCurrentPresetId: (id) => set({ currentPresetId: id }),
    }),
    {
      name: "the-terminal-app",
      storage: createJSONStorage(() => AsyncStorage),
      // Don't rehydrate apiToken via persist? Keep it persisted so user
      // doesn't re-paste every launch — they can clear via Settings.
    }
  )
);
