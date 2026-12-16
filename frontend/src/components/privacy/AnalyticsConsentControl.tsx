"use client";

import { useEffect, useState } from "react";
import { ANALYTICS_CONSENT_EVENT, readAnalyticsConsent, writeAnalyticsConsent } from "@confluence/privacy-core/analytics-consent";

export function AnalyticsConsentControl() {
  const [granted, setGranted] = useState<boolean | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const refresh = () => setGranted(readAnalyticsConsent());
    refresh();
    window.addEventListener(ANALYTICS_CONSENT_EVENT, refresh);
    window.addEventListener("storage", refresh);
    return () => {
      window.removeEventListener(ANALYTICS_CONSENT_EVENT, refresh);
      window.removeEventListener("storage", refresh);
    };
  }, []);

  const update = (next: boolean) => {
    const saved = writeAnalyticsConsent(next);
    if (!saved) {
      setError("The browser could not save this preference. Analytics stays off.");
      return;
    }
    setError("");
    setGranted(next);
  };

  return <section aria-label="Optional analytics preference" className="mt-5 max-w-xl rounded border border-border p-3">
    <h3 className="text-xs font-semibold text-foreground">Optional page-view analytics</h3>
    <p className="mt-1 text-[11px] leading-5 text-muted-foreground">Off by default. If enabled, this app sends coarse route-only page views; query strings, prompts, files, experiment settings and run results are excluded. Google signals and ad personalization are disabled. Google may process standard request metadata. You can change this preference here at any time.</p>
    <button type="button" disabled={granted === null} aria-pressed={granted === true} onClick={() => update(granted !== true)} className="mt-2 min-h-9 rounded border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-accent disabled:opacity-50">
      {granted === null ? "Loading analytics preference…" : granted ? "Turn off page-view analytics" : "Enable optional page-view analytics"}
    </button>
    {error && <p role="alert" className="mt-2 text-[11px] text-destructive">{error}</p>}
  </section>;
}
