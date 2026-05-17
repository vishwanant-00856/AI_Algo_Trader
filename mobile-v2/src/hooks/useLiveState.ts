/**
 * useLiveState — polls /api/live/state at the given interval while the
 * screen is foregrounded. Returns the latest state + loading + error.
 *
 * Backgrounding the app or unmounting the screen stops polling — saves
 * battery and Groww API quota.
 */
import { useEffect, useRef, useState, useCallback } from "react";
import { AppState as RNAppState } from "react-native";
import { getLiveState, type LiveState } from "../api/client";

export function useLiveState(intervalMs = 5000) {
  const [state, setState] = useState<LiveState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const mountedRef = useRef(true);

  const fetch = useCallback(async () => {
    try {
      const s = await getLiveState();
      if (!mountedRef.current) return;
      setState(s);
      setError(null);
    } catch (e: any) {
      if (!mountedRef.current) return;
      setError(e?.message ?? "network error");
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  const start = useCallback(() => {
    if (timerRef.current) return;
    fetch();
    timerRef.current = setInterval(fetch, intervalMs);
  }, [fetch, intervalMs]);

  const stop = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    start();
    const sub = RNAppState.addEventListener("change", (next) => {
      if (next === "active") start();
      else stop();
    });
    return () => {
      mountedRef.current = false;
      stop();
      sub.remove();
    };
  }, [start, stop]);

  return { state, error, loading, refetch: fetch };
}
