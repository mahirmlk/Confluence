const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision ViT subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/VitSection.tsx");

  // §4.1.5 math rendered with KaTeX (patch embedding, scaled dot-product attention)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(PATCH_TEX/u);
  assert.match(component, /katex\.renderToString\(ATTN_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 homogenization prediction graded vs measured mean cosines
  assert.match(component, /Predict before you attend/u);
  assert.match(component, /Token cosine prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualDirection/u);
  assert.match(component, /meanTokenCosineAfter > pass\.meanTokenCosineBefore/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[shapeClass, patchSize, dModel, useCls\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Cut patches/u);
  assert.match(component, /Embed tokens/u);
  assert.match(component, /Attend bidirectionally/u);

  // §4.1.5 expandable derivation (convex combinations -> homogenization)
  assert.match(component, /Derivation \(expandable\): why untrained attention homogenizes/u);
  assert.match(component, /convex combination/u);

  // §4.1.5 panel highlighting chips with dimming
  assert.match(component, /aria-pressed=\{activePanel === panel\}/u);
  assert.match(component, /activePanel !== "attention" \? \{ opacity: 0\.15 \}/u);

  // §4.1.8/9 exports + next + version; honest untrained framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /vit-attention-recompute\.py/u);
  assert.match(component, /#trained-vit-title/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /seeded random initializations, not trained weights/u);
  assert.doesNotMatch(component, /fetch\(/u, "ViT section stays local without network calls");
});
