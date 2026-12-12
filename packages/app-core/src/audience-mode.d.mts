export type AudienceMode = "learn" | "explore" | "research";

export const AUDIENCE_MODE_STORAGE_KEY: string;
export const DEFAULT_AUDIENCE_MODE: AudienceMode;
export function parseAudienceMode(value: unknown): AudienceMode | null;
export function loadAudienceMode(storage: Pick<Storage, "getItem">): AudienceMode;
export function saveAudienceMode(storage: Pick<Storage, "setItem">, mode: AudienceMode): boolean;
