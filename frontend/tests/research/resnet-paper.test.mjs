import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  gradientFactor,
  gradientTrace,
  plainBlockForward,
  residualBlockForward,
} from "../../src/lib/research/residual-gradients.ts";

test("plain gradient vanishes/explodes exponentially while residual stays near identity for small a", () => {
  const plain = gradientFactor(20, 0.1, false);
  const residual = gradientFactor(20, 0.1, true);
  assert.ok(Math.abs(plain - 1e-20) < 1e-30, `plain ${plain}`);
  assert.ok(Math.abs(residual - 1.1 ** 20) < 1e-12, `residual ${residual}`);
  assert.ok(residual > 1 && residual < 10);
  // Explosion side: persistently positive branch Jacobians compound through
  // the shortcut too — residual (1.5)^10 grows while plain (0.5)^10 vanishes.
  assert.ok(gradientFactor(10, 0.5, true) > gradientFactor(10, 0.5, false));
  assert.ok(gradientFactor(10, 0.5, true) > 50);
});

test("residual multiplier keeps magnitude for a = -0.1 while plain alternates and vanishes", () => {
  const even = gradientTrace(10, -0.1);
  assert.equal(even.length, 11);
  assert.ok(even[10].plain > 0, "even depth plain factor is positive");
  assert.ok(Math.abs(even[10].plain) < 1e-9);
  assert.ok(Math.abs(even[10].residual - 0.9 ** 10) < 1e-12);
  assert.ok(even[9].plain < 0, "odd depth plain factor is negative");
  assert.equal(even[0].plain, 1);
  assert.equal(even[0].residual, 1);
});

test("block forwards implement identity shortcut vs plain branch, with bounds validated", () => {
  assert.equal(residualBlockForward(3, 0.5), 3.5);
  assert.equal(residualBlockForward(3, 0), 3, "zero branch passes the identity through");
  assert.equal(plainBlockForward(0.5), 0.5);
  assert.throws(() => gradientFactor(-1, 0.1, true), /Depth/);
  assert.throws(() => gradientFactor(2.5, 0.1, true), /Depth/);
  assert.throws(() => gradientFactor(5, 2, true), /Jacobian/);
  assert.throws(() => residualBlockForward(Number.NaN, 1), /finite/);
});

test("resnet paper page computes from the shared math, cites the primary source, and states its limits", () => {
  const component = fs.readFileSync(new URL("../../src/app/research/resnet/ResNetPaper.tsx", import.meta.url), "utf8");
  const page = fs.readFileSync(new URL("../../src/app/research/resnet/page.tsx", import.meta.url), "utf8");
  assert.match(component, /gradientFactor\(depth, jacobian, false\)/u);
  assert.match(component, /gradientFactor\(depth, jacobian, true\)/u);
  assert.match(component, /https:\/\/arxiv\.org\/abs\/1512\.03385/u);
  assert.match(component, /\(1 \+ a\)\^L/u);
  assert.match(component, /training error is higher|deeper model.{0,80}training error/u);
  assert.match(component, /No training and no benchmark replication/u);
  assert.match(component, /\/labs\/vision/u);
  assert.match(page, /ResNetPaper/u);
  assert.doesNotMatch(component, /ImageNet accuracy|benchmark (replicated|results)|top-1 error of \d/u);
});
