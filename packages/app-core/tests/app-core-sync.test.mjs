import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["audience-mode.mjs", "audience-mode.d.mts", "config.ts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/app-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./audience-mode"], "./src/audience-mode.mjs");
  assert.equal(pkg.exports["./config"], "./src/config.ts");
  assert.match(pkg.scripts.sync, /sync-app-core/u);
});

test("package sources run standalone (audience modes + URL derivation)", async () => {
  const audience = await import("../src/audience-mode.mjs");
  assert.equal(audience.DEFAULT_AUDIENCE_MODE, "explore");
  assert.equal(audience.parseAudienceMode("learn"), "learn");
  assert.equal(audience.parseAudienceMode("research"), "research");
  assert.equal(audience.parseAudienceMode("expert"), null);
  assert.equal(audience.parseAudienceMode(null), null);
  assert.equal(audience.parseAudienceMode(42), null);

  const store = new Map();
  const storage = {
    getItem(key) { return store.has(key) ? store.get(key) : null; },
    setItem(key, value) { store.set(key, String(value)); },
  };
  assert.equal(audience.loadAudienceMode(storage), "explore", "empty storage loads the default");
  assert.equal(audience.saveAudienceMode(storage, "learn"), true);
  assert.equal(store.get(audience.AUDIENCE_MODE_STORAGE_KEY), "learn");
  assert.equal(audience.loadAudienceMode(storage), "learn");
  assert.equal(audience.saveAudienceMode(storage, "bogus"), false);
  assert.equal(store.get(audience.AUDIENCE_MODE_STORAGE_KEY), "learn", "invalid saves do not overwrite");
  const hostile = { getItem() { throw new Error("denied"); }, setItem() { throw new Error("denied"); } };
  assert.equal(audience.loadAudienceMode(hostile), "explore");
  assert.equal(audience.saveAudienceMode(hostile, "learn"), false);

  const config = await import("../src/config.ts");
  assert.equal(config.API_URL, process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000");
  assert.equal(config.WS_URL, config.API_URL.replace(/^http/u, "ws"));
  assert.ok(config.WS_URL.startsWith("ws"), "websocket URL derives from the API scheme");
});
