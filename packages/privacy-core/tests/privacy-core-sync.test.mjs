import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["analytics-consent.ts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/privacy", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/privacy-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./analytics-consent"], "./src/analytics-consent.ts");
  assert.match(pkg.scripts.sync, /sync-privacy-core/u);
});

test("package sources run standalone (fail-closed consent semantics)", async () => {
  const consent = await import("../src/analytics-consent.ts");
  assert.equal(consent.ANALYTICS_CONSENT_KEY, "confluence.analytics-consent.v1");

  // No window (Node/SSR): fail closed, never throw.
  assert.equal(typeof globalThis.window, "undefined");
  assert.equal(consent.readAnalyticsConsent(), false);
  assert.equal(consent.writeAnalyticsConsent(true), false);

  // Fake window: granted/denied round-trip with change events.
  const store = new Map();
  const events = [];
  globalThis.window = {
    localStorage: {
      getItem(key) { return store.has(key) ? store.get(key) : null; },
      setItem(key, value) { store.set(key, String(value)); },
    },
    dispatchEvent(event) { events.push(event.type); return true; },
  };
  try {
    assert.equal(consent.readAnalyticsConsent(), false, "missing key reads as not granted");
    assert.equal(consent.writeAnalyticsConsent(true), true);
    assert.equal(store.get(consent.ANALYTICS_CONSENT_KEY), "granted");
    assert.deepEqual(events, [consent.ANALYTICS_CONSENT_EVENT]);
    assert.equal(consent.readAnalyticsConsent(), true);

    assert.equal(consent.writeAnalyticsConsent(false), true);
    assert.equal(store.get(consent.ANALYTICS_CONSENT_KEY), "denied");
    assert.equal(consent.readAnalyticsConsent(), false);

    // Any other stored value also fails closed.
    store.set(consent.ANALYTICS_CONSENT_KEY, "maybe");
    assert.equal(consent.readAnalyticsConsent(), false);
  } finally {
    delete globalThis.window;
  }

  // Throwing storage: fail closed without throwing.
  globalThis.window = {
    localStorage: {
      getItem() { throw new Error("denied"); },
      setItem() { throw new Error("denied"); },
    },
    dispatchEvent() { return true; },
  };
  try {
    assert.equal(consent.readAnalyticsConsent(), false);
    assert.equal(consent.writeAnalyticsConsent(true), false);
  } finally {
    delete globalThis.window;
  }
});
