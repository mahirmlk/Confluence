const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("pretrained replay subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const section = read("frontend/src/app/labs/generative/PretrainedReplaySection.tsx");

  // §4.1.5 math rendered with KaTeX (epsilon prediction + x0 identity)
  assert.match(section, /from "katex"/u);
  assert.match(section, /katex\.renderToString\(EPS_TEX/u);
  assert.match(section, /katex\.renderToString\(X0_TEX/u);
  assert.match(section, /role="math"/u);
  assert.match(section, /\\\\epsilon_\\\\theta/u);

  // §4.1.3 orientation prediction graded vs measured (resets on seed change)
  assert.match(section, /Predict before you sample/u);
  assert.match(section, /Final image will be/u);
  assert.match(section, /Check prediction/u);
  assert.match(section, /actualOrientation/u);
  assert.match(section, /prediction === actualOrientation/u);
  assert.match(section, /\}, \[seed\]/u);
  assert.match(section, /function measureOrientation/u);

  // §4.1.4 step-by-step strip
  assert.match(section, /Start from pure noise/u);
  assert.match(section, /Denoise 100 steps/u);
  assert.match(section, /Read the final frame/u);

  // §4.1.5 expandable derivation (training objective + posterior-vs-learned honesty)
  assert.match(section, /Derivation \(expandable\): what was pretrained, and what replay does and does not prove/u);
  assert.match(section, /amortizes denoising into its weights/u);
  assert.match(section, /same artifact \+ same seed reproduces this exact trajectory/u);

  // §4.1.5 frame highlighting with dimming
  assert.match(section, /aria-pressed=\{activeFrame === index\}/u);
  assert.match(section, /activeFrame === null \|\| activeFrame === index \? 1 : 0\.45/u);

  // §4.1.8/9 exports + next + version; provenance/honest-scope framing retained
  assert.match(section, /Export final frame SVG/u);
  assert.match(section, /pretrained-diffusion-final\.svg/u);
  assert.match(section, /Export Python/u);
  assert.match(section, /pretrained-diffusion-recompute\.py/u);
  assert.match(section, /#diffusion-mode-context-title/u);
  assert.match(section, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(section, /sha256/u);
  assert.match(section, /not a foundation image model/u);
  assert.match(section, /denoiser evaluations/u);
});

test("pretrained replay worker + core contract: pinned artifact, seeded DDPM, honest provenance", () => {
  const core = read("packages/generative-core/src/pretrained-diffusion.ts");
  assert.match(core, /PRETRAINED_DENOISER_SHA256 = "[0-9a-f]{64}"/u);
  assert.match(core, /confluence-pretrained-denoiser-v3/u);
  assert.match(core, /train-pretrained-denoiser\.cjs/u);
  assert.match(core, /NOT a\s*\n?\s*\*? foundation image model|not a foundation image model/u);
  assert.match(core, /samplePretrainedDiffusion/u);
  assert.match(core, /denoiseEpsilon/u);
  assert.match(core, /denoiserNoisyBatchLoss/u);

  const worker = read("frontend/src/app/labs/generative/pretrained-diffusion.worker.ts");
  assert.match(worker, /pretrained-denoiser-weights/u);
  assert.match(worker, /loadPretrainedDenoiser/u);
  assert.match(worker, /samplePretrainedDiffusion/u);

  const pkg = JSON.parse(read("packages/generative-core/package.json"));
  assert.equal(pkg.exports["./pretrained-denoiser-weights"], "./assets/pretrained-denoiser.json");
  assert.equal(pkg.exports["./pretrained-diffusion"], "./src/pretrained-diffusion.ts");

  // Mounted in the generative lab after the exact-posterior image section.
  const lab = read("frontend/src/app/labs/generative/GenerativeDiffusionLab.tsx");
  assert.match(lab, /<PretrainedReplaySection \/>/u);
  assert.ok(lab.indexOf("<PretrainedReplaySection />") > lab.indexOf("<ImageDiffusionSection />"), "mounts after ImageDiffusionSection");

  // The reproducible training script is committed with the artifact it produced.
  const script = read("packages/generative-core/scripts/train-pretrained-denoiser.cjs");
  assert.match(script, /TRAIN_SEED = 20261213/u);
  assert.match(script, /pretrained-denoiser\.json/u);
  assert.match(script, /sha256/u);
});
