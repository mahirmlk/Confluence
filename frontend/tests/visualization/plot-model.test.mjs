import test from "node:test";
import assert from "node:assert/strict";
import {
  sanitizeGrid,
  boundsFromPoints,
  expandDegenerateBounds,
  resolvePlotBounds,
  finitePoints,
  hasDrawableGrid,
} from "../../src/components/canvas/plot-model.ts";

// Seeded pseudo-random generator (LCG) so "random data" cases are reproducible.
function randomPoints(n, seed = 42) {
  let s = seed;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) % 4294967296;
    return s / 4294967296;
  };
  return Array.from({ length: n }, () => [rnd() * 200 - 100, rnd() * 0.01]);
}

test("sanitizeGrid: empty and degenerate inputs are null, not throws", () => {
  assert.equal(sanitizeGrid(null), null);
  assert.equal(sanitizeGrid(undefined), null);
  assert.equal(sanitizeGrid([]), null);
  assert.equal(sanitizeGrid([[]]), null);
  assert.equal(sanitizeGrid("nope"), null);
  assert.equal(hasDrawableGrid(sanitizeGrid([[]])), false);
});

test("sanitizeGrid: ragged rows repaired, NaN cells zeroed", () => {
  const g = sanitizeGrid([[1, 2, 3], [4], [NaN, Infinity, 6]]);
  assert.deepEqual(g, [[1, 2, 3], [4, 4, 4], [0, 0, 6]]);
  assert.equal(hasDrawableGrid(g), true);
});

test("boundsFromPoints: random data with extreme aspect still resolved", () => {
  const pts = randomPoints(50);
  const b = boundsFromPoints(pts);
  assert.ok(b.x_max > b.x_min);
  assert.ok(b.y_max > b.y_min);
  // every point projects inside [0,1] on both axes
  for (const [x, y] of pts) {
    const fx = (x - b.x_min) / (b.x_max - b.x_min);
    const fy = (y - b.y_min) / (b.y_max - b.y_min);
    assert.ok(fx >= 0 && fx <= 1 && fy >= 0 && fy <= 1);
  }
});

test("boundsFromPoints: single point and constant feature expand", () => {
  const single = boundsFromPoints([[3, 4]]);
  assert.deepEqual(single, { x_min: 2.5, x_max: 3.5, y_min: 3.5, y_max: 4.5 });
  const constantX = boundsFromPoints([[5, 0], [5, 10], [5, 5]]);
  assert.ok(constantX.x_max > constantX.x_min, "constant x gets a window");
  assert.equal((5 - constantX.x_min) / (constantX.x_max - constantX.x_min), 0.5);
});

test("boundsFromPoints: all-NaN input is null", () => {
  assert.equal(boundsFromPoints([[NaN, 1], [1, Infinity]]), null);
  assert.equal(boundsFromPoints([]), null);
  assert.equal(boundsFromPoints(null), null);
});

test("expandDegenerateBounds: inverted and non-finite bounds repaired", () => {
  const inv = expandDegenerateBounds({ x_min: 10, x_max: 0, y_min: 5, y_max: 5 });
  assert.ok(inv.x_min < inv.x_max && inv.y_min < inv.y_max);
  assert.deepEqual(expandDegenerateBounds({ x_min: NaN, x_max: 1, y_min: 0, y_max: 1 }), {
    x_min: -1, x_max: 1, y_min: -1, y_max: 1,
  });
});

test("resolvePlotBounds: missing grid bounds fall back to points", () => {
  const pts = [[0, 0], [2, 4]];
  assert.deepEqual(resolvePlotBounds(null, pts), { x_min: 0, x_max: 2, y_min: 0, y_max: 4 });
  assert.deepEqual(resolvePlotBounds({ x_min: NaN, x_max: 1, y_min: 0, y_max: 1 }, pts), {
    x_min: 0, x_max: 2, y_min: 0, y_max: 4,
  });
  const degenerate = resolvePlotBounds({ x_min: 5, x_max: 5, y_min: 0, y_max: 10 }, pts);
  assert.ok(degenerate.x_max > degenerate.x_min);
  assert.equal(resolvePlotBounds(null, null), null);
});

test("finitePoints: keeps indices, drops non-finite rows", () => {
  const got = finitePoints([[1, 2], [NaN, 3], [4, 5], [6]]);
  assert.deepEqual(got, [
    { x: 1, y: 2, index: 0 },
    { x: 4, y: 5, index: 2 },
  ]);
  assert.deepEqual(finitePoints(null), []);
});
