export const THEME_PREFERENCE_KEY = "confluence-theme.v1";
export const LEGACY_THEME_PREFERENCE_KEY = "confluence-theme";
export const THEME_PREFERENCE_SCHEMA_VERSION = 1;

const isTheme = (value) => value === "dark" || value === "light";

function parseVersionedTheme(value) {
  if (typeof value !== "string") return null;
  try {
    const parsed = JSON.parse(value);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const keys = Object.keys(parsed).sort();
    if (keys.length !== 2 || keys[0] !== "schema_version" || keys[1] !== "theme"
      || parsed.schema_version !== THEME_PREFERENCE_SCHEMA_VERSION || !isTheme(parsed.theme)) return null;
    return parsed.theme;
  } catch {
    return null;
  }
}

function versionedRecord(theme) {
  return JSON.stringify({ schema_version: THEME_PREFERENCE_SCHEMA_VERSION, theme });
}

/** Read and, when needed, copy the old raw theme value into the versioned record. */
export function readThemePreference(storage) {
  if (!storage || typeof storage.getItem !== "function") return null;

  let versionedValue;
  try { versionedValue = storage.getItem(THEME_PREFERENCE_KEY); } catch { versionedValue = null; }
  const versionedTheme = parseVersionedTheme(versionedValue);
  if (versionedTheme) return versionedTheme;

  let legacyValue;
  try { legacyValue = storage.getItem(LEGACY_THEME_PREFERENCE_KEY); } catch { legacyValue = null; }
  if (!isTheme(legacyValue)) return null;

  // Copy without deleting the source so a failed/partial upgrade cannot lose a choice.
  try { storage.setItem(THEME_PREFERENCE_KEY, versionedRecord(legacyValue)); } catch { /* Keep using the legacy value in memory. */ }
  return legacyValue;
}

/** Persist the versioned preference and keep the legacy key in sync for migration safety. */
export function writeThemePreference(storage, theme) {
  if (!storage || typeof storage.setItem !== "function" || !isTheme(theme)) return false;
  let versionedWritten = false;
  let staleVersionedRemoved = false;
  try {
    storage.setItem(THEME_PREFERENCE_KEY, versionedRecord(theme));
    versionedWritten = true;
  } catch {
    // If the new write failed but legacy storage still works, remove any older
    // valid record so it cannot override this choice after the next reload.
    try {
      if (typeof storage.removeItem === "function") {
        storage.removeItem(THEME_PREFERENCE_KEY);
        staleVersionedRemoved = true;
      }
    } catch { /* Report persistence only if the selected value is still recoverable. */ }
  }
  let legacyWritten = false;
  try {
    storage.setItem(LEGACY_THEME_PREFERENCE_KEY, theme);
    legacyWritten = true;
  } catch { /* The in-memory theme still applies for this page session. */ }
  return versionedWritten || (staleVersionedRemoved && legacyWritten);
}

export function readBrowserThemePreference() {
  if (typeof window === "undefined") return null;
  try { return readThemePreference(window.localStorage); } catch { return null; }
}

export function writeBrowserThemePreference(theme) {
  if (typeof window === "undefined") return false;
  try { return writeThemePreference(window.localStorage, theme); } catch { return false; }
}
