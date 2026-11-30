export const COLLAPSED_SIDEBAR_WIDTH: number;
export const DEFAULT_SIDEBAR_WIDTH: number;
export const MAX_SIDEBAR_WIDTH: number;
export const MIN_SIDEBAR_WIDTH: number;
export const SIDEBAR_RESIZER_WIDTH: number;
export function clampSidebarWidth(value: number): number;
export function chooseCanvasDimension(measured: number, fallback: number, minimum?: number): number;
export function readSidebarWidth(value: string | null | undefined): number;
export function resizeSidebarWidth(currentWidth: number, key: string): number | null;
