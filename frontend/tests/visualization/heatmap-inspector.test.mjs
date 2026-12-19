import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const [source, appSource, logisticSource] = await Promise.all([
  readFile(new URL("../../src/components/canvas/HeatmapCanvas.tsx", import.meta.url), "utf8"),
  ((async () => { const parts = await Promise.all([readFile(new URL("../../src/components/lab/ExperimentView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/LabShell.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/CompareView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/NotebookView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/SetupFolder.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/LabSession.tsx", import.meta.url), "utf8")]); return parts.join(""); })()),
  readFile(new URL("../../src/app/labs/ml/logistic-regression/LogisticRegressionLesson.tsx", import.meta.url), "utf8"),
]);

test("heatmap inspector maps scaled pointer coordinates to exact source grid cells", () => {
  assert.match(source, /getBoundingClientRect\(\)/u);
  assert.match(source, /canvas\.width \/ canvas\.clientWidth/u);
  assert.match(source, /canvas\.height \/ canvas\.clientHeight/u);
  assert.match(source, /canvas\.clientLeft/u, "border pixels are excluded from the plot mapping");
  assert.match(source, /gridRows - 1 - displayedRow/u, "the inspector reverses the canvas image's vertical row flip");
  assert.match(source, /grid\[bounded\.row\]\?\.\[bounded\.column\]/u);
  // With pan/zoom the inspected centre is computed in the effective view
  // window (effBounds), which equals gridBounds at full domain.
  assert.match(source, /effBounds\.x_min \+ \(\(bounded\.column \+ 0\.5\) \/ gridColumns\)/u,
    "axis coordinates identify the selected cell center");
  assert.match(source, /onPointerMove=\{inspectable \? handlePointerMove : undefined\}/u);
  assert.match(source, /onPointerLeave=\{inspectable \? handlePointerLeave : undefined\}/u);
  // Clicks also select plotted points when the host wires onPointSelect
  // (ML lab point inspector); cell inspection still applies elsewhere.
  assert.match(source, /onClick=\{inspectable \|\| onPointSelect \? handlePointerClick : undefined\}/u);
  assert.match(source, /current\?\.row === next\?\.row && current\?\.column === next\?\.column \? current : next/u,
    "pointer motion within a cell does not rerender the inspector");
  assert.match(source, /plotted value \$\{String\(value\)\}/u, "values retain their exact JavaScript numeric representation");
});

test("heatmap grid selection is keyboard-accessible without rendering a full data table", () => {
  assert.match(source, /inspectable\?: boolean/u);
  assert.match(source, /inspectable = false/u, "compact thumbnails remain non-inspectable unless opted in");
  assert.match(source, /inspectable && gridRows > 0 && gridColumns > 0/u);
  assert.match(source, /type="range" min=\{1\} max=\{gridRows\}/u);
  assert.match(source, /type="range" min=\{1\} max=\{gridColumns\}/u);
  assert.match(source, /aria-label=\{`Grid row/u);
  assert.match(source, /aria-label=\{`Grid column/u);
  assert.match(source, /setHoveredCell\(null\);[\s\S]*?setAnnouncedDescription\(getCellDescription\(next\)\)/u,
    "keyboard selection clears pointer hover so the displayed value matches the selected cell");
  assert.match(source, /role="group" aria-label="Numeric heatmap inspector"/u);
  assert.match(source, /const selectedCellDescriptionId = `\$\{inspectorId\}-selected-cell-description`/u);
  assert.match(source, /aria-describedby=\{selectedCellDescriptionId\}/u);
  assert.match(source, /id=\{selectedCellDescriptionId\} className="sr-only">Selected cell:/u);
  assert.match(source, /aria-live="polite" aria-atomic="true"/u);
  assert.match(source, /const \[announcedDescription, setAnnouncedDescription\] = React\.useState\(""\)/u,
    "the live region starts empty and does not announce on mount or pointer hover");
  assert.match(source, /role="img"[\s\S]*?aria-label=\{ariaLabel/u, "the existing canvas summary remains available");
  assert.doesNotMatch(source, /grid\.map\([\s\S]{0,300}grid\[0\]\.map/u, "inspection stays bounded instead of rendering every cell");
  const appHeatmaps = [...appSource.matchAll(/<HeatmapCanvas\b[\s\S]*?\/>/gu)].map(([markup]) => markup);
  assert.equal(appHeatmaps.length, 3);
  assert.ok(appHeatmaps.every((markup) => /\binspectable\b/u.test(markup)), "all three primary workbench surfaces enable inspection");
  assert.match(logisticSource, /<HeatmapCanvas key=\{current\.sequence\} inspectable/u);
});

test("reduced-motion preference skips and can stop an active heatmap crossfade", () => {
  assert.match(source, /matchMedia\("\(prefers-reduced-motion: reduce\)"\)/u);
  assert.match(source, /if \(!motionQuery\?\.matches && prevGrid/u, "reduced motion bypasses the transition");
  assert.match(source, /motionQuery\?\.addEventListener\("change", handleMotionPreferenceChange\)/u);
  assert.match(source, /if \(event\.matches\) drawCurrentGrid\(\)/u, "enabling reduced motion repaints immediately");
  assert.match(source, /motionQuery\?\.removeEventListener\("change", handleMotionPreferenceChange\)/u);
});
