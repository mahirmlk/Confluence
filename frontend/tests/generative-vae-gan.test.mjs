import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  klToStandardNormal,
  optimizePosterior,
  reparameterize,
  variationalElbo,
} from "@confluence/generative-core/vae-core";
import {
  modeCoverage,
  trainTinyGan,
} from "@confluence/generative-core/gan-core";

test("VAE KL and reparameterization match closed-form values", () => {
  assert.ok(Math.abs(klToStandardNormal(0, 0)) < 1e-12);
  assert.ok(Math.abs(klToStandardNormal(1, -1) - 0.5 * (1 + Math.exp(-1) - 1 + 1)) < 1e-12);
  assert.ok(Math.abs(reparameterize(1, Math.log(4), 0.5) - 2) < 1e-12);
  assert.ok(Math.abs(reparameterize(2, -2, 0) - 2) < 1e-12);
  assert.throws(() => klToStandardNormal(0, 99), /logvar/);
  assert.throws(() => variationalElbo(0, 0, 0, 0), /Decoder sigma/);
});

test("VAE ELBO optimum shrinks mu from x toward the prior and beats the prior point", () => {
  const optimum = optimizePosterior(2, 0.5);
  assert.ok(optimum.mu > 0 && optimum.mu < 2, `mu ${optimum.mu} should shrink between prior 0 and x=2`);
  const atPrior = variationalElbo(2, 0, 0, 0.5);
  assert.ok(optimum.elbo > atPrior.elbo + 1, `${optimum.elbo} vs ${atPrior.elbo}`);
  assert.ok(Math.abs(optimum.elbo - (optimum.expectedLogLikelihood - optimum.kl)) < 1e-9);
  // Closed-form expectation is exact by construction:
  const { expectedLogLikelihood } = variationalElbo(1, 0.5, Math.log(0.25), 0.5);
  const manual = -0.5 * Math.log(2 * Math.PI * 0.25) - ((1 - 0.5) ** 2 + 0.25) / (2 * 0.25);
  assert.ok(Math.abs(expectedLogLikelihood - manual) < 1e-12);
});

test("GAN alternating training stretches the generator toward both modes at the default lr", () => {
  const result = trainTinyGan({ steps: 200, learningRate: 0.3, seed: 42 });
  const first = result.history[0];
  const last = result.history.at(-1);
  assert.equal(first.coverage, 0);
  assert.ok(result.generator.a > 2, `generator scale should grow, got ${result.generator.a}`);
  assert.ok(last.coverage > 0.25, `coverage ${last.coverage} should become substantial`);
  assert.ok(last.leftShare > 0.05 && last.rightShare > 0.05, "both modes receive some mass");
  assert.equal(result.history.length, 201);
  assert.equal(result.finalSamples.length, 64);
  assert.ok(result.finalSamples.every(Number.isFinite));
});

test("GAN is deterministic per seed and high lr visibly diverges", () => {
  const a = trainTinyGan({ steps: 40, learningRate: 0.3, seed: 7 });
  const b = trainTinyGan({ steps: 40, learningRate: 0.3, seed: 7 });
  assert.deepEqual(a.history, b.history);
  const blown = trainTinyGan({ steps: 200, learningRate: 2, seed: 42 });
  const lastBlown = blown.history.at(-1);
  assert.ok(
    lastBlown.discriminatorLoss > 2 || lastBlown.coverage === 0,
    `divergence should be visible: dLoss ${lastBlown.discriminatorLoss}, coverage ${lastBlown.coverage}`,
  );
});

test("mode coverage counts both modes and the empty middle honestly", () => {
  const coverage = modeCoverage([-2.1, 1.9, 0, 0.1, -1.9]);
  assert.ok(Math.abs(coverage.coverage - 0.6) < 1e-12);
  assert.ok(Math.abs(coverage.leftShare - 0.4) < 1e-12);
  assert.throws(() => modeCoverage([]), /non-empty/);
  assert.throws(() => trainTinyGan({ steps: 0 }), /Steps/);
  assert.throws(() => trainTinyGan({ learningRate: 0 }), /Learning rate/);
});

test("generative lab mounts VAE and GAN sections with honest scope copy", () => {
  const lab = fs.readFileSync(new URL("../src/app/labs/generative/GenerativeDiffusionLab.tsx", import.meta.url), "utf8");
  const sections = fs.readFileSync(new URL("../src/app/labs/generative/VaeGanSections.tsx", import.meta.url), "utf8");
  assert.match(lab, /<VaeSection \/>/u);
  assert.match(lab, /<GanSection \/>/u);
  assert.match(sections, /not a trained VAE network/iu);
  assert.match(sections, /mode collapse/iu);
  assert.doesNotMatch(sections, /fetch\(/u);
});
