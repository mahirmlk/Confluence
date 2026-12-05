const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const read = (file) => fs.readFileSync(path.join(__dirname, file), "utf8");
const analytics = read("../src/components/GoogleAnalytics.tsx");
const consent = read("../src/lib/privacy/analytics-consent.ts");
const control = read("../src/components/privacy/AnalyticsConsentControl.tsx");
const footer = read("../src/components/layout/Footer.tsx");
const help = read("../src/components/controls/HelpPanel.tsx");

test("Google Analytics stays off until an explicit persisted browser opt-in", () => {
  assert.match(consent, /confluence\.analytics-consent\.v1/);
  assert.match(consent, /getItem\(ANALYTICS_CONSENT_KEY\) === "granted"/);
  assert.match(analytics, /useState\(false\)/);
  assert.match(analytics, /if \(!consented\) return null/);
  assert.match(control, /writeAnalyticsConsent\(next\)/);
  assert.match(control, /Enable optional page-view analytics/);
  assert.match(control, /Turn off page-view analytics/);
});

test("analytics page views use coarse paths and exclude query strings and automatic page views", () => {
  assert.match(analytics, /send_page_view:false/);
  assert.match(analytics, /ignore_referrer:true/);
  assert.match(analytics, /allow_google_signals:false/);
  assert.match(analytics, /allow_ad_personalization_signals:false/);
  assert.match(analytics, /page_path: analyticsRoute\(pathname\)/);
  assert.doesNotMatch(analytics, /location\.search|location\.href/);
  assert.match(analytics, /pathname\.startsWith\("\/labs\/"\)\) return "\/labs\/\*"/);
  assert.match(analytics, /referrerPolicy="no-referrer"/);
});

test("analytics controls are available on public pages and the main app help panel", () => {
  assert.match(footer, /<AnalyticsConsentControl \/>/);
  assert.match(help, /<AnalyticsConsentControl \/>/);
});
