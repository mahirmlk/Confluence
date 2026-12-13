const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("svd lesson meets VIS-01 items: KaTeX math, energy prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/SvdLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(SVD_TEX/u);
  assert.match(component, /ATA_TEX/u);
  assert.match(component, /ENERGY_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the computed energy share
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualEnergyBand/u);
  assert.match(component, /energyShare/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the matrix/u);
  assert.match(component, /Read the ellipse/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (Rayleigh quotient / Eckart-Young argument)
  assert.match(component, /Derivation \(expandable\): why the ellipse semi-axes are/u);
  assert.match(component, /Rayleigh quotient/u);
  assert.match(component, /Eckart.Young guarantees/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeElement === "ellipse"\}/u);
  assert.match(component, /opacityFor\("rank1"\)/u);

  // §4.1.8/9 challenge + exports + next concept + version/review date
  assert.match(component, /Make the matrix almost rank-1/u);
  assert.match(component, /Export figure \(SVG\)/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: PCA inside the classical ML lab/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
