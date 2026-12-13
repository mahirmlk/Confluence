const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("VAE+GAN subsections meet VIS-01 items: KaTeX math, predictions, steps, derivations, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/generative/VaeGanSections.tsx");
  const vae = component.slice(component.indexOf("export function VaeSection"), component.indexOf("function GanLossChart"));
  const gan = component.slice(component.indexOf("export function GanSection"));

  // §4.1.5 math rendered with KaTeX (ELBO, KL, reparameterization, minimax)
  assert.match(component, /katex\.renderToString\(ELBO_TEX/u);
  assert.match(component, /katex\.renderToString\(KL_TEX/u);
  assert.match(component, /katex\.renderToString\(REPARAM_TEX/u);
  assert.match(component, /katex\.renderToString\(MINMAX_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 VAE KL-band prediction graded vs measured kl (resets on sliders)
  assert.match(vae, /Predict before you move/u);
  assert.match(vae, /KL band prediction/u);
  assert.match(vae, /actualKlBand/u);
  assert.match(vae, /kl < 0\.5 \? "low"/u);
  assert.match(vae, /setKlPredictionChecked\(false\); \}, \[x, mu, logvar, decoderSigma\]/u);

  // §4.1.3 GAN coverage-band prediction graded vs measured final.coverage
  assert.match(gan, /Predict before you train/u);
  assert.match(gan, /Mode coverage prediction/u);
  assert.match(gan, /actualCoverageBand/u);
  assert.match(gan, /final\.coverage >= 0\.75/u);
  assert.match(gan, /setPredictionChecked\(false\); \}, \[steps, learningRate\]/u);

  // §4.1.4 step strips (both subsections)
  assert.match(vae, /Set the posterior/u);
  assert.match(vae, /Optimize the posterior/u);
  assert.match(gan, /Alternate updates/u);
  assert.match(gan, /Measure both modes/u);

  // §4.1.5 expandable derivations (Jensen ELBO/shrinkage; minimax/non-saturating)
  assert.match(vae, /Derivation \(expandable\): from log p\(x\) to the ELBO/u);
  assert.match(gan, /Derivation \(expandable\): the minimax game/u);
  assert.match(gan, /non-saturating/u);

  // §4.1.5 highlighting: VAE latent groups + GAN loss lines
  assert.match(vae, /aria-pressed=\{activeGroup === group\}/u);
  assert.match(vae, /activeGroup === "mean" \? 1 : 0\.15/u);
  assert.match(component, /aria-pressed=\{activeLine === "discriminator"\}/u);
  assert.match(component, /activeLine === "generator" \? 1 : 0\.15/u);

  // §4.1.8/9 exports + version; honest fixture framings retained
  assert.match(component, /Export Python/u);
  assert.match(component, /vae-elbo-recompute\.py/u);
  assert.match(component, /gan-coverage-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /vae-latent-line\.svg/u);
  assert.match(component, /gan-loss-chart\.svg/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(vae, /not a trained VAE network/u);
  assert.match(gan, /no detector network runs here|mode collapse is the lesson/u);
  assert.doesNotMatch(component, /fetch\(/u, "VAE/GAN sections stay local without network calls");
});
