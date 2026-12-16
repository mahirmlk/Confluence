const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("graph builder subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/agents/GraphBuilderSection.tsx");

  // §4.1.5 math rendered with KaTeX (dynamic budget inequality from GRAPH_LIMITS)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString/u);
  assert.match(component, /GRAPH_LIMITS\.maxExecutions/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /mathrm\{executions\}/u);

  // §4.1.3 outcome prediction graded vs validation state + measured result
  assert.match(component, /Predict before you run/u);
  assert.match(component, /Graph outcome prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualOutcome/u);
  assert.match(component, /APPROVAL_REQUIRED/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[spec, query, approved\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Pick a template/u);
  assert.match(component, /Edit and validate live/u);
  assert.match(component, /Run and trace/u);

  // §4.1.5 expandable derivation (validation invariant + halting budgets)
  assert.match(component, /Derivation \(expandable\): why validation \+ budgets together guarantee halting/u);
  assert.match(component, /onExhausted exit/u);

  // §4.1.5 node-type highlighting chips with dimming
  assert.match(component, /aria-pressed=\{activeType === type\}/u);
  assert.match(component, /activeType !== node\.type \? \{ opacity: 0\.35 \}/u);

  // §4.1.8/9 exports + version; honest simulation framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /graph-builder-recompute\.py/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /local simulation over curated records/u);
  assert.doesNotMatch(component, /fetch\(/u, "graph builder stays local without network calls");
});
