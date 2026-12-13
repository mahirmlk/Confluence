const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("flow matching subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/generative/FlowMatchingSection.tsx");

  // §4.1.5 math rendered with KaTeX (interpolant, average velocity, posterior)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(INTERP_TEX/u);
  assert.match(component, /katex\.renderToString\(VEL_TEX/u);
  assert.match(component, /katex\.renderToString\(POST_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 spread-error-band prediction graded vs measured stdError
  assert.match(component, /Predict before you integrate/u);
  assert.match(component, /Spread error prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualStdBand/u);
  assert.match(component, /stdError <= 0\.12 \? "tight"/u);
  assert.match(component, /setPredictionChecked\(false\)/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Draw the bridge/u);
  assert.match(component, /Integrate the field/u);
  assert.match(component, /Compare summaries/u);

  // §4.1.5 expandable derivation (Gaussian conditioning + integrator orders)
  assert.match(component, /Derivation \(expandable\): exact velocity by Gaussian conditioning/u);
  assert.match(component, /global O\(h²\)/u);

  // §4.1.5 plot group highlighting chips with dimming
  assert.match(component, /aria-pressed=\{activeGroup === "particles"\}/u);
  assert.match(component, /activeGroup === "trajectories" \? 0\.45 : 0\.08/u);
  assert.match(component, /activeGroup === "targets" \? 1 : 0\.12/u);

  // §4.1.8/9 exports + version bump + retained challenge (no fetch)
  assert.match(component, /Export Python/u);
  assert.match(component, /flow-matching-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /flow-matching-plot\.svg/u);
  assert.match(component, /Download JSON evidence/u);
  assert.match(component, /Same accuracy with far fewer steps\?/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "flow section stays worker-local without network calls");
});
