// Pure plotting-model helpers shared by the local canvas renderers.
// Every helper tolerates the shapes real runs produce: empty grids,
// single points, constant features, NaN coordinates, missing bounds.
// Keeping this logic pure makes "does it plot?" testable without a DOM.

export type PlotBounds = {
  x_min: number;
  x_max: number;
  y_min: number;
  y_max: number;
};

const finite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);

/**
 * Coerce an unknown value into a rectangular numeric matrix, or null when
 * there is nothing drawable. Ragged rows are truncated to the first row's
 * length; non-finite cells become 0 so one bad cell cannot blank the plot.
 */
export function sanitizeGrid(grid: unknown): number[][] | null {
  if (!Array.isArray(grid) || grid.length === 0) return null;
  const rows = grid.filter((r) => Array.isArray(r));
  if (rows.length === 0) return null;
  const cols = (rows[0] as unknown[]).length;
  if (cols === 0) return null;
  const out = rows.map((r) =>
    (r as unknown[]).slice(0, cols).map((v) => (finite(v) ? v : 0)),
  );
  // Rows shorter than cols are padded with their last value (or 0).
  for (const row of out) {
    const fill = row.length > 0 ? row[row.length - 1] : 0;
    while (row.length < cols) row.push(fill);
  }
  return out.length > 0 && cols > 0 ? out : null;
}

/** Bounds covering all finite 2D points; degenerate spans are expanded. */
export function boundsFromPoints(
  points: readonly (readonly number[])[] | null | undefined,
): PlotBounds | null {
  if (!points || points.length === 0) return null;
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  let seen = false;
  for (const p of points) {
    if (!p || !finite(p[0]) || !finite(p[1])) continue;
    seen = true;
    if (p[0] < xMin) xMin = p[0];
    if (p[0] > xMax) xMax = p[0];
    if (p[1] < yMin) yMin = p[1];
    if (p[1] > yMax) yMax = p[1];
  }
  if (!seen) return null;
  return expandDegenerateBounds({ x_min: xMin, x_max: xMax, y_min: yMin, y_max: yMax });
}

/**
 * Expand zero-width axes so projection never divides by zero: a constant
 * feature (or a single point) gets a symmetric window instead of NaN pixels.
 */
export function expandDegenerateBounds(b: PlotBounds): PlotBounds {
  let { x_min, x_max, y_min, y_max } = b;
  if (!finite(x_min) || !finite(x_max) || !finite(y_min) || !finite(y_max)) {
    return { x_min: -1, x_max: 1, y_min: -1, y_max: 1 };
  }
  if (x_max < x_min) [x_min, x_max] = [x_max, x_min];
  if (y_max < y_min) [y_min, y_max] = [y_max, y_min];
  const xSpan = x_max - x_min;
  const ySpan = y_max - y_min;
  if (xSpan === 0 && ySpan === 0) {
    return { x_min: x_min - 0.5, x_max: x_max + 0.5, y_min: y_min - 0.5, y_max: y_max + 0.5 };
  }
  if (xSpan === 0) {
    const pad = ySpan * 0.05 || 0.5;
    x_min -= pad;
    x_max += pad;
  }
  if (ySpan === 0) {
    const pad = xSpan * 0.05 || 0.5;
    y_min -= pad;
    y_max += pad;
  }
  return { x_min, x_max, y_min, y_max };
}

/**
 * Prefer valid grid bounds; fall back to point bounds when grid bounds are
 * missing or non-finite. Grid bounds are degenerate-expanded so points on a
 * constant-feature dataset still land on screen.
 */
export function resolvePlotBounds(
  gridBounds: PlotBounds | null | undefined,
  points: readonly (readonly number[])[] | null | undefined,
): PlotBounds | null {
  if (
    gridBounds &&
    finite(gridBounds.x_min) &&
    finite(gridBounds.x_max) &&
    finite(gridBounds.y_min) &&
    finite(gridBounds.y_max)
  ) {
    return expandDegenerateBounds(gridBounds);
  }
  return boundsFromPoints(points);
}

/** Finite [x, y] coordinates with their original row indices preserved. */
export function finitePoints(
  points: readonly (readonly number[])[] | null | undefined,
): { x: number; y: number; index: number }[] {
  if (!points) return [];
  const out: { x: number; y: number; index: number }[] = [];
  points.forEach((p, index) => {
    if (p && finite(p[0]) && finite(p[1])) out.push({ x: p[0], y: p[1], index });
  });
  return out;
}

/** True when there is at least one drawable surface cell. */
export function hasDrawableGrid(grid: number[][] | null): boolean {
  return !!grid && grid.length > 0 && grid[0].length > 0;
}
