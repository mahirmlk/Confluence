export type ThemePreference = "dark" | "light";

export const THEME_PREFERENCE_KEY: "confluence-theme.v1";
export const LEGACY_THEME_PREFERENCE_KEY: "confluence-theme";
export const THEME_PREFERENCE_SCHEMA_VERSION: 1;

export function readThemePreference(storage: Pick<Storage, "getItem" | "setItem"> | null | undefined): ThemePreference | null;
export function writeThemePreference(storage: Pick<Storage, "setItem" | "removeItem"> | null | undefined, theme: ThemePreference): boolean;
export function readBrowserThemePreference(): ThemePreference | null;
export function writeBrowserThemePreference(theme: ThemePreference): boolean;
