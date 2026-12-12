import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  attentionMacs,
  hbmAccessModel,
  materializedBytes,
  mergeSoftmaxBlocks,
  tileWorkingBytes,
} from "../../src/lib/research/flash-attention-math.ts";
import {
  alphaBarAt,
  forwardSample,
  linearBetaSchedule,
  posteriorMean,
  signalToNoise,
} from "../../src/lib/research/ddpm-math.ts";
import {
  dpoLoss,
  implicitReward,
  sigmoid,
  winProbability,
} from "../../src/lib/research/dpo-math.ts";
import {
  expertCapacity,
  loadBalancingLoss,
  softmax,
  top1Routing,
} from "../../src/lib/research/moe-math.ts";
import {
  conditionalPath,
  conditionalVelocity,
  integrateMidpoint,
  makeParticlePairs,
} from "../../src/lib/research/flow-matching-math.ts";

const read = (relative) => fs.readFileSync(new URL(relative, import.meta.url), "utf8");

test("flash-attention accounting: quadratic materialization, tile model, online merge", () => {
  assert.equal(materializedBytes(2048, 2), 2 * 2048 * 2048 * 2);
  assert.equal(attentionMacs(128, 64), 2 * 128 * 128 * 64);
  const model = hbmAccessModel(2048, 64, 65536);
  assert.ok(Math.abs(model.ratio - 1024) < 1e-9, `ratio ${model.ratio} should be M/d`);
  const tile = tileWorkingBytes(64, 64, 64, 2);
  assert.ok(tile < materializedBytes(2048, 2) / 100, "one tile is far below the full matrices");
  const merged = mergeSoftmaxBlocks(-1, 2.5, 1.5, 8);
  assert.equal(merged.max, 1.5);
  assert.ok(Math.abs(merged.sum - (2.5 * Math.exp(-2.5) + 8)) < 1e-12);
  assert.throws(() => materializedBytes(0), /Sequence length/);
  assert.throws(() => mergeSoftmaxBlocks(0, -1, 0, 1), /non-negative/);
});

test("ddpm forward process: alpha-bar decays, posterior at t=1 is x0, SNR falls monotonically", () => {
  const betas = linearBetaSchedule();
  assert.equal(betas.length, 1000);
  assert.ok(Math.abs(betas[0] - 1e-4) < 1e-12 && Math.abs(betas.at(-1) - 0.02) < 1e-12);
  const a100 = alphaBarAt(100, betas);
  const a500 = alphaBarAt(500, betas);
  const a1000 = alphaBarAt(1000, betas);
  assert.ok(a100 > a500 && a500 > a1000 && a1000 < 1e-3, `${a100} ${a500} ${a1000}`);
  assert.ok(signalToNoise(a100) > signalToNoise(a500));
  assert.equal(signalToNoise(1), Infinity);
  const xt = forwardSample(2, 0.5, alphaBarAt(250, betas));
  assert.ok(Math.abs(posteriorMean(xt, 2, 1, betas) - 2) < 1e-9, "t=1 posterior mean is x0");
  assert.equal(forwardSample(3, 7, 1), 3, "alpha-bar 1 keeps only signal");
  assert.throws(() => alphaBarAt(1001, betas), /Timestep/);
  assert.throws(() => posteriorMean(0, 0, 0, betas), /Timestep/);
});

test("dpo arithmetic: equal advantages give ln2 loss and 0.5 win prob; margin monotonic in beta", () => {
  const loss = dpoLoss(-2, -3, -2, -3, 0.5);
  assert.ok(Math.abs(loss - Math.LN2) < 1e-12, `loss ${loss}`);
  assert.equal(winProbability(-2, -3, -2, -3, 0.5), 0.5);
  assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-15);
  assert.ok(implicitReward(-1, -3, 0.5) > implicitReward(-4, -3, 0.5));
  const strongWin = winProbability(-1, -3, -5, -3, 1);
  assert.ok(strongWin > 0.98 && strongWin < 1, `win prob ${strongWin} should be σ(4)≈0.982`);
  assert.ok(dpoLoss(-1, -3, -5, -3, 1) < dpoLoss(-1, -3, -5, -3, 0.05), "larger beta lowers loss at fixed margin direction");
  assert.throws(() => dpoLoss(1, -3, -4, -3, 0.1), /log-probability/);
  assert.throws(() => dpoLoss(-1, -3, -4, -3, 0), /β/);
});

test("moe routing: softmax normalizes, top-1 picks argmax, balance loss is 1 at perfect balance", () => {
  const probs = softmax([2, 0.5, -0.5, 0]);
  assert.ok(Math.abs(probs.reduce((s, p) => s + p, 0) - 1) < 1e-12);
  assert.equal(top1Routing([2, 0.5, -0.5, 0]).expert, 0);
  const balancedBatch = [[3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 3, 0], [0, 0, 0, 3]];
  const balanced = loadBalancingLoss(balancedBatch);
  // f_i = 1/4 each; P_i slightly above 1/4 for the hot expert per row -> loss near 1.
  assert.ok(balanced > 1 && balanced < 1.2, `balanced loss ${balanced}`);
  const collapsed = loadBalancingLoss(Array.from({ length: 4 }, () => [3, 0, 0, 0]));
  assert.ok(collapsed > balanced + 0.5, `collapsed ${collapsed} should exceed balanced ${balanced}`);
  assert.equal(expertCapacity(1024, 4, 1.25), 320);
  assert.throws(() => softmax([1]), /logits/);
  assert.throws(() => loadBalancingLoss([[1, 2], [1]]), /same number/);
});

test("flow matching conditional OT: constant velocity, midpoint integration exact at any step count", () => {
  const pairs = makeParticlePairs(14, 42);
  assert.deepEqual(pairs, makeParticlePairs(14, 42), "seeded pairs are deterministic");
  for (const { x0, x1 } of pairs.slice(0, 4)) {
    const velocity = conditionalVelocity(x0, x1);
    for (const t of [0, 0.37, 1]) {
      assert.deepEqual(conditionalPath(x0, x1, t), [(1 - t) * x0[0] + t * x1[0], (1 - t) * x0[1] + t * x1[1]]);
    }
    for (const steps of [1, 4, 64]) {
      const end = integrateMidpoint(x0, () => velocity, steps);
      assert.ok(Math.hypot(end[0] - x1[0], end[1] - x1[1]) < 1e-12, `steps ${steps}`);
    }
  }
  assert.throws(() => conditionalPath([0, 0], [1, 1], 1.5), /between 0 and 1/);
  assert.throws(() => makeParticlePairs(0, 42), /Particle count/);
});

test("all five paper pages wire their math, cite primary sources, and state limits", () => {
  const cases = [
    ["../../src/app/research/flash-attention/FlashAttentionPaper.tsx", "../../src/app/research/flash-attention/page.tsx", "FlashAttentionPaper", /2205\.14135/, /hbmAccessModel/, /never|not replicated|not timings/i],
    ["../../src/app/research/ddpm/DDPMPaper.tsx", "../../src/app/research/ddpm/page.tsx", "DDPMPaper", /2005\.11401/, /alphaBarAt/, /No denoising network|cannot|not computed/i],
    ["../../src/app/research/dpo/DPOPaper.tsx", "../../src/app/research/dpo/page.tsx", "DPOPaper", /2305\.18290/, /dpoLoss/, /No policy is trained|not training/i],
    ["../../src/app/research/moe/MoEPaper.tsx", "../../src/app/research/moe/page.tsx", "MoEPaper", /2101\.03961/, /loadBalancingLoss/, /No expert|not computed/i],
    ["../../src/app/research/flow-matching/FlowMatchingPaper.tsx", "../../src/app/research/flow-matching/page.tsx", "FlowMatchingPaper", /2210\.02747/, /conditionalPath/, /No velocity network is trained/i],
  ];
  for (const [componentPath, pagePath, name, citation, math, limits] of cases) {
    const component = read(componentPath);
    const page = read(pagePath);
    assert.match(component, citation, `${name} cites its primary source`);
    assert.match(component, math, `${name} computes from its shared module`);
    assert.match(component, limits, `${name} states its limits`);
    assert.match(page, new RegExp(name), `${name} page mounts the component`);
    assert.doesNotMatch(component, /benchmark (replicated|results show)|state-of-the-art accuracy|trained (model|network) (here|on this)/i);
  }
});
