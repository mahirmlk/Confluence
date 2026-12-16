const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision trained ViT subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/TrainedVitSection.tsx");

  // §4.1.5 math rendered with KaTeX (patch embedding, scaled dot-product attention, CLS readout)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(PATCH_EMBED_TEX/u);
  assert.match(component, /katex\.renderToString\(ATTN_TEX/u);
  assert.match(component, /katex\.renderToString\(CLS_READOUT_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 validation accuracy band prediction graded vs measured held-out accuracy
  assert.match(component, /Predict before you train/u);
  assert.match(component, /Validation accuracy will be/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualBand/u);
  assert.match(component, /prediction === actualBand/u);
  assert.match(component, /setPredictionChecked\(false\);\s*\}, \[epochs, learningRate\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Patchify and embed/u);
  assert.match(component, /Attend with CLS/u);
  assert.match(component, /Read CLS logits/u);

  // §4.1.5 expandable derivation (CLS aggregation + attention-not-explanation caveat)
  assert.match(component, /Derivation \(expandable\): how the CLS token learns to aggregate patches/u);
  assert.match(component, /convex\s+combination/u);
  assert.match(component, /not a causal explanation/u);

  // §4.1.5 legend-chip panel highlighting with dimming
  assert.match(component, /aria-pressed=\{activePanel === panel\}/u);
  assert.match(component, /activePanel !== null && activePanel !== "attention" \? \{ opacity: 0\.15 \}/u);
  assert.match(component, /activePanel !== null && activePanel !== "input" \? \{ opacity: 0\.15 \}/u);
  assert.match(component, /activePanel !== null && activePanel !== "readout" \? \{ opacity: 0\.15 \}/u);

  // §4.1.8/9 SVG + Python exports, next link, version, honest trained-from-scratch framing
  assert.match(component, /Export attention SVG/u);
  assert.match(component, /trained-vit-attention\.svg/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /trained-vit-recompute\.py/u);
  assert.match(component, /#multimodal-title/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /trained end-to-end from scratch/u);
  assert.match(component, /No pretrained weights, no photos/u);
  assert.match(component, /no face recognition or sensitive-attribute inference/u);
  assert.doesNotMatch(component, /fetch\(/u, "trained ViT section stays worker-local without network calls");
});

test("trained ViT worker + engine contract: explicit transformer variables, real backprop, attention matrices, cancel", () => {
  const engine = read("frontend/src/app/labs/vision/vit-engine.cjs");
  assert.match(engine, /optimizer\.minimize/u);
  assert.match(engine, /tf\.variable\(/u);
  assert.match(engine, /layerNorm/u);
  assert.match(engine, /tf\.softmax/u);
  assert.match(engine, /head_averaged/u);
  assert.match(engine, /BatchMatMul gradients mishandle/u);
  assert.match(engine, /wrapVariable/u);

  const worker = read("frontend/src/app/labs/vision/vit.worker.ts");
  assert.match(worker, /type: "train"/u);
  assert.match(worker, /CONFIG_KEYS/u);
  assert.match(worker, /emit\(\{ type: "result", result \}\)/u);
  assert.match(worker, /type: "cancel"/u);

  // Cross-link: the untrained ViT subsection now points forward to the trained subsection.
  const untrained = read("frontend/src/app/labs/vision/VitSection.tsx");
  assert.match(untrained, /#trained-vit-title/u);
  const lab = read("frontend/src/app/labs/vision/VisionLab.tsx");
  assert.match(lab, /trained-ViT section trains a small transformer from scratch/u);
});
