"use client";

import Script from "next/script";
import { useEffect, useState } from "react";
import { usePathname } from "next/navigation";
import { ANALYTICS_CONSENT_EVENT, readAnalyticsConsent } from "@confluence/privacy-core/analytics-consent";

type AnalyticsWindow = Window & {
  dataLayer?: IArguments[];
  gtag?: (...args: unknown[]) => void;
};

function analyticsRoute(pathname: string): string {
  if (pathname === "/") return "/";
  if (pathname.startsWith("/app")) return "/app";
  if (pathname.startsWith("/labs/")) return "/labs/*";
  if (pathname.startsWith("/datasets")) return "/datasets";
  if (pathname.startsWith("/learn")) return "/learn";
  if (pathname.startsWith("/paper-trail")) return "/paper-trail";
  if (pathname.startsWith("/algorithms")) return "/algorithms";
  return "/other";
}

export function GoogleAnalytics() {
  const measurementId = process.env.NEXT_PUBLIC_GA_MEASUREMENT_ID;
  const pathname = usePathname();
  const [consented, setConsented] = useState(false);
  const [scriptReady, setScriptReady] = useState(false);

  useEffect(() => {
    const refresh = () => setConsented(readAnalyticsConsent());
    refresh();
    window.addEventListener(ANALYTICS_CONSENT_EVENT, refresh);
    window.addEventListener("storage", refresh);
    return () => {
      window.removeEventListener(ANALYTICS_CONSENT_EVENT, refresh);
      window.removeEventListener("storage", refresh);
    };
  }, []);

  useEffect(() => {
    if (!consented || !scriptReady || !measurementId) return;
    const analyticsWindow = window as AnalyticsWindow;
    analyticsWindow.gtag?.("event", "page_view", {
      page_path: analyticsRoute(pathname),
      page_location: `${window.location.origin}${analyticsRoute(pathname)}`,
    });
  }, [consented, measurementId, pathname, scriptReady]);

  useEffect(() => {
    if (consented || !measurementId) return;
    const analyticsWindow = window as AnalyticsWindow;
    analyticsWindow.gtag?.("consent", "update", { analytics_storage: "denied" });
  }, [consented, measurementId]);

  if (!measurementId || process.env.NODE_ENV !== "production") {
    return null;
  }

  if (!consented) return null;

  return <>
    <Script id="confluence-ga-init" strategy="afterInteractive" dangerouslySetInnerHTML={{ __html: `window.dataLayer=window.dataLayer||[];window.gtag=function(){window.dataLayer.push(arguments)};window.gtag('consent','default',{analytics_storage:'granted'});window.gtag('js',new Date());window.gtag('config',${JSON.stringify(measurementId)},{send_page_view:false,ignore_referrer:true,allow_google_signals:false,allow_ad_personalization_signals:false});` }} />
    <Script id="confluence-ga-loader" src={`https://www.googletagmanager.com/gtag/js?id=${encodeURIComponent(measurementId)}`} strategy="afterInteractive" referrerPolicy="no-referrer" onLoad={() => setScriptReady(true)} />
  </>;
}
