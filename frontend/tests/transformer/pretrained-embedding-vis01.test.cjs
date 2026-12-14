const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("pretrained embedding subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const section = read("frontend/src/app/labs/transformer/PretrainedEmbeddingSection.tsx");

  // §4.1.5 math rendered with KaTeX (cosine + unit-norm identity)
  assert.match(section, /from "katex"/u);
  assert.match(section, /katex\.renderToString\(COS_TEX/u);
  assert.match(section, /katex\.renderToString\(UNIT_NORM_TEX/u);
  assert.match(section, /role="math"/u);

  // §4.1.3 closest-candidate prediction graded vs measured nearest (resets on text edits)
  assert.match(section, /Predict before you embed/u);
  assert.match(section, /Closest candidate will be/u);
  assert.match(section, /Check prediction/u);
  assert.match(section, /actualNearestLabel/u);
  assert.match(section, /prediction === actualNearestLabel/u);
  assert.match(section, /\}, \[query, candidateA, candidateB\]/u);

  // §4.1.4 step-by-step strip
  assert.match(section, /Load the pinned model/u);
  assert.match(section, /Embed query \+ candidates/u);
  assert.match(section, /Compare exact cosines/u);

  // §4.1.5 expandable derivation (pooling/normalization + quantization caveat)
  assert.match(section, /Derivation \(expandable\): mean pooling, normalization, and what quantization changes/u);
  assert.match(section, /unit vectors the cosine denominator is 1/u);

  // §4.1.5 candidate chip highlighting with dimming
  assert.match(section, /aria-pressed=\{activeCandidate === 0\}/u);
  assert.match(section, /activeCandidate === null \|\| activeCandidate === index \? 1 : 0\.15/u);

  // §4.1.8/9 exports + next + version; pinned model card + honest network/engine framing
  assert.match(section, /Export Python/u);
  assert.match(section, /pretrained-embedding-recompute\.py/u);
  assert.match(section, /Export figure SVG/u);
  assert.match(section, /pretrained-embedding-cosines\.svg/u);
  assert.match(section, /#sft-dpo-title/u);
  assert.match(section, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(section, /751bff37182d3f1213fa05d7196b954e230abad9|revision\.slice\(0, 12\)/u);
  assert.match(section, /PRETRAINED_EMBEDDING_MODEL\.license/u);
  assert.match(section, /WebGPU when available, CPU\/WASM otherwise/u);
  assert.match(section, /rather than showing fabricated similarities/u);
  assert.doesNotMatch(section, /fetch\(/u, "section never fetches directly; the worker owns model download + inference");
});

test("pretrained worker contract: lazy dynamic import, pinned revision, progress + structured errors, no fabricated results", () => {
  const worker = read("frontend/src/app/labs/transformer/pretrained.worker.ts");

  assert.match(worker, /await import\("@huggingface\/transformers"\)/u);
  assert.doesNotMatch(worker, /^import[^;]*from "@huggingface\/transformers"/mu, "transformers must load lazily inside the worker, never in the home bundle");
  assert.match(worker, /revision: PRETRAINED_EMBEDDING_MODEL\.revision/u);
  assert.match(worker, /dtype: PRETRAINED_EMBEDDING_MODEL\.dtype/u);
  assert.match(worker, /allowLocalModels = false/u);
  assert.match(worker, /progress_callback/u);
  assert.match(worker, /type: "progress"/u);
  assert.match(worker, /type: "error"/u);
  assert.match(worker, /type: "result"/u);
  assert.match(worker, /createEmbeddingSessionWithFallback/u);
  assert.match(worker, /"webgpu"/u);
  assert.match(worker, /"cpu"/u);

  // worker CSP must admit the two Hugging Face Hub hosts (scoped, no wildcard)
  const config = read("frontend/next.config.ts");
  assert.match(config, /connect-src 'self' https:\/\/cdn\.jsdelivr\.net https:\/\/huggingface\.co https:\/\/cdn-lfs\.huggingface\.co;/u);
});
