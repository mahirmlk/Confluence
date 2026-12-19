export interface PalettePage {
  label: string;
  href: string;
  hint: string;
  aliases?: readonly string[];
}

export const MAX_RESULTS: number;
export const PALETTE_PAGES: readonly PalettePage[];
export function filterPaletteItems<T>(
  items: readonly T[],
  query: string,
  limit?: number,
): T[];
