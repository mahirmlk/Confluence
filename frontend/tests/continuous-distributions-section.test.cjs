const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("continuous distributions section meets VIS-01 items and stays worker-local", () => {
  const component = read("src/components/math/ContinuousDistributionsSection.tsx");
  const page = read("src/app/labs/foundations/sampling-statistics/page.tsx");

  assert.match(component, /from "katex"/u);
  assert.match(component, /NORMAL_PDF_TEX/u);
  assert.match(component, /EXP_CDF_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /probabilityBetween/u);
  assert.match(component, /Capture at least 80% of the probability/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Live local computation/u);
  assert.match(component, /Derivation \(expandable\): why area is probability/u);
  assert.doesNotMatch(component, /fetch\(/u, "section stays worker-local without network calls");
  assert.match(page, /ContinuousDistributionsSection/u);
});
