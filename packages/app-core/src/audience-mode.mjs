export const AUDIENCE_MODE_STORAGE_KEY = "confluence-audience-mode";
export const DEFAULT_AUDIENCE_MODE = "explore";

const audienceModes = new Set(["learn", "explore", "research"]);

export function parseAudienceMode(value) {
  return typeof value === "string" && audienceModes.has(value) ? value : null;
}

export function loadAudienceMode(storage) {
  try {
    return parseAudienceMode(storage.getItem(AUDIENCE_MODE_STORAGE_KEY)) ?? DEFAULT_AUDIENCE_MODE;
  } catch {
    return DEFAULT_AUDIENCE_MODE;
  }
}

export function saveAudienceMode(storage, mode) {
  if (!parseAudienceMode(mode)) return false;
  try {
    storage.setItem(AUDIENCE_MODE_STORAGE_KEY, mode);
    return true;
  } catch {
    return false;
  }
}
