import assert from "node:assert/strict";
import test from "node:test";
import {
  LEGACY_THEME_PREFERENCE_KEY,
  THEME_PREFERENCE_KEY,
  readBrowserThemePreference,
  readThemePreference,
  writeBrowserThemePreference,
  writeThemePreference,
} from "@confluence/preferences-core/theme-preference";

function memoryStorage(initial = {}) {
  const values = new Map(Object.entries(initial));
  return {
    values,
    getItem(key) { return values.has(key) ? values.get(key) : null; },
    setItem(key, value) { values.set(key, String(value)); },
    removeItem(key) { values.delete(key); },
  };
}

test("legacy dark/light values migrate into the versioned schema without deleting the original", () => {
  for (const theme of ["dark", "light"]) {
    const storage = memoryStorage({ [LEGACY_THEME_PREFERENCE_KEY]: theme });
    assert.equal(readThemePreference(storage), theme);
    assert.deepEqual(JSON.parse(storage.values.get(THEME_PREFERENCE_KEY)), { schema_version: 1, theme });
    assert.equal(storage.values.get(LEGACY_THEME_PREFERENCE_KEY), theme);
  }
});

test("a valid versioned preference takes precedence and invalid records fall back to legacy", () => {
  const current = memoryStorage({
    [THEME_PREFERENCE_KEY]: JSON.stringify({ schema_version: 1, theme: "light" }),
    [LEGACY_THEME_PREFERENCE_KEY]: "dark",
  });
  assert.equal(readThemePreference(current), "light");

  const recoverable = memoryStorage({
    [THEME_PREFERENCE_KEY]: JSON.stringify({ schema_version: 2, theme: "dark" }),
    [LEGACY_THEME_PREFERENCE_KEY]: "light",
  });
  assert.equal(readThemePreference(recoverable), "light");
  assert.deepEqual(JSON.parse(recoverable.values.get(THEME_PREFERENCE_KEY)), { schema_version: 1, theme: "light" });
});

test("storage errors do not throw and a successful write keeps both keys synchronized", () => {
  const throwingStorage = {
    getItem() { throw new Error("storage blocked"); },
    setItem() { throw new Error("storage blocked"); },
  };
  assert.equal(readThemePreference(throwingStorage), null);
  assert.equal(writeThemePreference(throwingStorage, "dark"), false);

  const storage = memoryStorage();
  assert.equal(writeThemePreference(storage, "dark"), true);
  assert.deepEqual(JSON.parse(storage.values.get(THEME_PREFERENCE_KEY)), { schema_version: 1, theme: "dark" });
  assert.equal(storage.values.get(LEGACY_THEME_PREFERENCE_KEY), "dark");
});

test("legacy fallback invalidates a stale versioned theme before reporting persistence", () => {
  const values = new Map([
    [THEME_PREFERENCE_KEY, JSON.stringify({ schema_version: 1, theme: "light" })],
  ]);
  const storage = {
    values,
    getItem(key) { return values.has(key) ? values.get(key) : null; },
    setItem(key, value) {
      if (key === THEME_PREFERENCE_KEY) throw new Error("versioned write failed");
      values.set(key, String(value));
    },
    removeItem(key) { values.delete(key); },
  };

  assert.equal(writeThemePreference(storage, "dark"), true);
  assert.equal(values.has(THEME_PREFERENCE_KEY), false);
  assert.equal(readThemePreference(storage), "dark");
});

test("browser wrappers are safe when window is unavailable", () => {
  assert.equal(readBrowserThemePreference(), null);
  assert.equal(writeBrowserThemePreference("dark"), false);
});
