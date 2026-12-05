export const ANALYTICS_CONSENT_KEY = "confluence.analytics-consent.v1";
export const ANALYTICS_CONSENT_EVENT = "confluence:analytics-consent-change";

export function readAnalyticsConsent(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(ANALYTICS_CONSENT_KEY) === "granted";
  } catch {
    return false;
  }
}

export function writeAnalyticsConsent(granted: boolean): boolean {
  if (typeof window === "undefined") return false;
  try {
    window.localStorage.setItem(ANALYTICS_CONSENT_KEY, granted ? "granted" : "denied");
    window.dispatchEvent(new Event(ANALYTICS_CONSENT_EVENT));
    return true;
  } catch {
    return false;
  }
}
