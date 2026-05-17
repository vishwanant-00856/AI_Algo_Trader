/**
 * useBiometric — wraps expo-local-authentication into a single
 * "confirm with Face ID / fingerprint" call.
 *
 * Returns a function that resolves to true on successful auth, false
 * otherwise. Used to gate the HALT button.
 */
import { useCallback } from "react";
import * as LocalAuth from "expo-local-authentication";

export function useBiometric() {
  const confirm = useCallback(
    async (promptMessage = "Confirm halt") => {
      try {
        const hasHardware = await LocalAuth.hasHardwareAsync();
        const enrolled = await LocalAuth.isEnrolledAsync();
        if (!hasHardware || !enrolled) {
          // No biometric available — fail-open with a JS confirm
          return true;
        }
        const result = await LocalAuth.authenticateAsync({
          promptMessage,
          cancelLabel: "Cancel",
          disableDeviceFallback: false,
        });
        return result.success;
      } catch {
        return false;
      }
    },
    []
  );

  return { confirm };
}
