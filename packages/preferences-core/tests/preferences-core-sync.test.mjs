import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["theme-preference.mjs", "theme-preference.d.mts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

function memoryStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    map,
    getItem(key) { return map.has(key) ? map.get(key) : null; },
    setItem(key, value) { map.set(key, String(value)); },
    removeItem(key) { map.delete(key); },
  };
}

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/preferences", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/preferences-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./theme-preference"], "./src/theme-preference.mjs");
  assert.match(pkg.scripts.sync, /sync-preferences-core/u);
});

test("package sources run standalone (round-trip, migration, failure tolerance)", async () => {
  const theme = await import("../src/theme-preference.mjs");
  assert.equal(theme.THEME_PREFERENCE_SCHEMA_VERSION, 1);

  // Round-trip writes both keys; versioned record is the schema-1 JSON.
  const storage = memoryStorage();
  assert.equal(theme.writeThemePreference(storage, "dark"), true);
  assert.deepEqual(JSON.parse(storage.map.get(theme.THEME_PREFERENCE_KEY)), { schema_version: 1, theme: "dark" });
  assert.equal(storage.map.get(theme.LEGACY_THEME_PREFERENCE_KEY), "dark");
  assert.equal(theme.readThemePreference(storage), "dark");

  // Legacy-only storage migrates forward without deleting the legacy value.
  const legacy = memoryStorage({ [theme.LEGACY_THEME_PREFERENCE_KEY]: "light" });
  assert.equal(theme.readThemePreference(legacy), "light");
  assert.deepEqual(JSON.parse(legacy.map.get(theme.THEME_PREFERENCE_KEY)), { schema_version: 1, theme: "light" });
  assert.equal(legacy.map.get(theme.LEGACY_THEME_PREFERENCE_KEY), "light");

  // Malformed/foreign records are ignored, not guessed at.
  const corrupted = memoryStorage({
    [theme.THEME_PREFERENCE_KEY]: JSON.stringify({ schema_version: 99, theme: "dark" }),
  });
  assert.equal(theme.readThemePreference(corrupted), null);
  assert.equal(theme.readThemePreference(memoryStorage()), null);
  assert.equal(theme.readThemePreference(null), null);

  // Throwing storage degrades to "no preference", never an exception.
  const hostile = {
    getItem() { throw new Error("denied"); },
    setItem() { throw new Error("denied"); },
    removeItem() { throw new Error("denied"); },
  };
  assert.equal(theme.readThemePreference(hostile), null);
  assert.equal(theme.writeThemePreference(hostile, "dark"), false);

  // Invalid themes are not persisted.
  assert.equal(theme.writeThemePreference(memoryStorage(), "sepia"), false);

  // Browser wrappers are safe outside a browser (Node test runtime).
  assert.equal(theme.readBrowserThemePreference(), null);
  assert.equal(theme.writeBrowserThemePreference("dark"), false);
});
