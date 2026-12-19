import { labRegressionRgb } from "./lab-theme.ts";

export const CLASS_COLOR_HEX = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#06b6d4", "#8c564b", "#6b7280", "#78780e"] as const;

export const CLASS_COLORS: [number, number, number][] = CLASS_COLOR_HEX.map((color) => [
  Number.parseInt(color.slice(1, 3), 16),
  Number.parseInt(color.slice(3, 5), 16),
  Number.parseInt(color.slice(5, 7), 16),
]);

/** Exported SVG files have no page stylesheet, so resolve theme variables to the computed colors at export time. */
export function resolveCssVarsInSvg(text: string): string {
  const styles = getComputedStyle(document.documentElement);
  return text.replace(/var\(--[\w-]+\)/g, (match) => styles.getPropertyValue(match.slice(4, -1)).trim() || match);
}

export { getLabTheme, isDarkMode, labClassField, labClassInk, labClassRgb, labFieldRgb, labProbabilityRgb, labRegressionRgb, labShapeForClass, traceLabMarker, type LabTheme } from "./lab-theme.ts";

/** Sequential ramp (low→high) shared with the ML lab theme so regression
 * surfaces, legends and exports agree. Dark values brighten for dark plots;
 * callers that know the theme should prefer `labRegressionRgb(value, dark)`. */
export const regressionColormap = (value: number): [number, number, number] => labRegressionRgb(value, false);
