import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  ddimSubsequence,
  posteriorX0Mean,
  runSamplerComparison,
  wassersteinToTarget,
} from "../src/app/labs/generative/sampler-core.mjs";
import { buildSchedule, sampleInitial, createRandom } from "../src/app/labs/generative/diffusion-core.mjs";

test("DDIM quality improves with NFE on the analytic mixture (oracle ε̂)", () => {
  const low = runSamplerComparison({ sampler: "ddim-eta0", nfe: 2, samples: 300, seed: 1000 });
  const mid = runSamplerComparison({ sampler: "ddim-eta0", nfe: 16, samples: 300, seed: 1000 });
  const high = runSamplerComparison({ sampler: "ddim-eta0", nfe: 64, samples: 300, seed: 1000 });
  assert.ok(low.wasserstein > mid.wasserstein, `NFE2 ${low.wasserstein} should exceed NFE16 ${mid.wasserstein}`);
  assert.ok(mid.wasserstein < 0.35, `NFE16 W1 ${mid.wasserstein}`);
  assert.ok(high.wasserstein < 0.35, `NFE64 W1 ${high.wasserstein}`);
  assert.ok(Math.abs(high.sd - high.targetSd) < 0.25, `sd ${high.sd} vs target ${high.targetSd}`);
  assert.ok(Math.abs(high.mean - high.targetMean) < 0.2);
});

test("ancestral subsequence sampling is distributionally exact at any NFE (oracle)", () => {
  const low = runSamplerComparison({ sampler: "ancestral", nfe: 4, samples: 300, seed: 1000 });
  const high = runSamplerComparison({ sampler: "ancestral", nfe: 64, samples: 300, seed: 1000 });
  assert.ok(low.wasserstein < 0.35, `ancestral NFE4 W1 ${low.wasserstein} (Monte Carlo only)`);
  assert.ok(high.wasserstein < 0.35);
  assert.ok(low.modeMassError < 0.12);
});

test("stochastic DDIM (eta=1) also converges with NFE; eta plumbing is monotone-ish", () => {
  const low = runSamplerComparison({ sampler: "ddim-eta1", nfe: 4, samples: 300, seed: 1000 });
  const high = runSamplerComparison({ sampler: "ddim-eta1", nfe: 64, samples: 300, seed: 1000 });
  assert.ok(high.wasserstein < low.wasserstein + 0.1);
  assert.ok(high.wasserstein < 0.4);
});

test("posterior x0 mean shrinks toward component means correctly at extremes", () => {
  const schedule = buildSchedule(64);
  // At large t (alphaBar ~ 0) posterior mean -> prior mixture mean weighted to near 0.
  const late = posteriorX0Mean(0.3, 64, schedule);
  assert.ok(Math.abs(late) < 1.0, `late posterior mean ${late}`);
  // A strongly positive x_t at moderate t pulls x0 positive.
  const positive = posteriorX0Mean(5, 16, schedule);
  assert.ok(positive > 1, `positive pull ${positive}`);
  assert.throws(() => posteriorX0Mean(0, 0, schedule), /1\.\.T/);
});

test("Wasserstein is zero against itself and positive against shifted samples; subsequences descend", () => {
  const rng = createRandom(5);
  const samples = Array.from({ length: 200 }, () => sampleInitial(undefined, rng).value);
  assert.ok(wassersteinToTarget(samples) < 0.45, "true-mixture samples should be close to target CDF (Monte Carlo noise at n=200)");
  const shifted = samples.map((v) => v + 1);
  assert.ok(wassersteinToTarget(shifted) > wassersteinToTarget(samples) + 0.3);
  assert.deepEqual(ddimSubsequence(4, 64), [48, 32, 16, 0]);
  assert.deepEqual(ddimSubsequence(1, 64), [0]);
  assert.equal(ddimSubsequence(64, 64).length, 64);
  assert.throws(() => ddimSubsequence(0), /NFE/);
  assert.throws(() => runSamplerComparison({ sampler: "euler", nfe: 8 }), /Unknown sampler/);
});

test("generative lab mounts the sampler comparison with oracle framing", () => {
  const lab = fs.readFileSync(new URL("../src/app/labs/generative/GenerativeDiffusionLab.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/labs/generative/SamplerSection.tsx", import.meta.url), "utf8");
  assert.match(lab, /<SamplerSection \/>/u);
  assert.match(section, /runSamplerComparison/u);
  assert.match(section, /oracle/iu);
  assert.match(section, /Wasserstein/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
