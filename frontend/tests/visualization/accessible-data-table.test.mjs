import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";

const table = readFileSync(new URL("../../src/components/visualization/AccessibleDataTable.tsx", import.meta.url), "utf8");
const learningCurve = readFileSync(new URL("../../src/components/metrics/LearningCurvePlot.tsx", import.meta.url), "utf8");

test("shared data-table primitive exposes caption, scoped headers, units, and measured row values", () => {
  assert.match(table, /<caption className="sr-only">\{caption\}<\/caption>/u);
  assert.match(table, /role="region" aria-label=\{caption\} tabIndex=\{0\}/u);
  assert.match(table, /scope="col"/u);
  assert.match(table, /scope="row"/u);
  assert.match(table, /\{column\.label\}.*\{column\.unit/u);
  assert.match(table, /row\.cells\.length !== columns\.length/u);
  assert.match(learningCurve, /AccessibleDataTable/u);
  assert.match(learningCurve, /caption="Exact measured training and validation scores/u);
  assert.match(learningCurve, /cells: \[series\.label, String\(point\.x\), String\(point\.y\)\]/u);
});
