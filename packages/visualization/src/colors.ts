export const CLASS_COLOR_HEX = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#06b6d4", "#8c564b", "#6b7280", "#78780e"] as const;

export const CLASS_COLORS: [number, number, number][] = CLASS_COLOR_HEX.map((color) => [
  Number.parseInt(color.slice(1, 3), 16),
  Number.parseInt(color.slice(3, 5), 16),
  Number.parseInt(color.slice(5, 7), 16),
]);

export const regressionColormap = (value: number): [number, number, number] => {
  const clamped = Math.max(0, Math.min(1, value));
  const r = Math.round(68 + 187 * clamped);
  const g = Math.round(1 + 207 * (clamped < 0.5 ? clamped * 2 : 1));
  const b = Math.round(84 + 161 * (clamped < 0.5 ? 1 : (1 - clamped) * 2));
  return [r, g, b];
};
