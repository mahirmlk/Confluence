import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  makeTinyShapeImage,
  patchify,
  runViTPatchPass,
} from "@confluence/vision-core/vit-core";

test("patchify splits row-major with exact patch contents", () => {
  const pixels = Array.from({ length: 256 }, (_, i) => i / 255);
  const patches = patchify(pixels, 4);
  assert.equal(patches.length, 16);
  assert.deepEqual(patches.map((p) => p.index), Array.from({ length: 16 }, (_, i) => i));
  assert.deepEqual([patches[5].gridX, patches[5].gridY], [1, 1]);
  // Patch 5 is rows 4..7, cols 4..7 of the original.
  const expected = [];
  for (let r = 4; r < 8; r += 1) for (let c = 4; c < 8; c += 1) expected.push((r * 16 + c) / 255);
  assert.deepEqual(patches[5].vector, expected);
  assert.equal(patchify(pixels, 8).length, 4);
  assert.equal(patchify(pixels, 16).length, 1);
  assert.equal(patchify(pixels, 2).length, 64);
  assert.throws(() => patchify(pixels, 3), /Patch size/);
  assert.throws(() => patchify([1, 2, 3], 4), /256 finite/);
});

test("shape images are seeded, bounded, and class-distinct", () => {
  const a = makeTinyShapeImage(2, 42);
  assert.deepEqual(a, makeTinyShapeImage(2, 42));
  assert.equal(a.length, 256);
  assert.ok(a.every((v) => v >= 0 && v <= 1));
  assert.notDeepEqual(makeTinyShapeImage(0, 42), makeTinyShapeImage(1, 42));
  assert.throws(() => makeTinyShapeImage(9), /label/);
});

test("attention rows are distributions and mixing measurably homogenizes tokens", () => {
  const pixels = makeTinyShapeImage(2, 42);
  const pass = runViTPatchPass(pixels, { patchSize: 4, dModel: 16, useCls: true, seed: 42 });
  assert.equal(pass.tokenCount, 17);
  assert.equal(pass.patchCount, 16);
  for (const row of pass.attentionWeights) {
    assert.ok(Math.abs(row.reduce((s, v) => s + v, 0) - 1) < 1e-9, "attention row must sum to 1");
    assert.ok(row.every((v) => v >= 0 && v <= 1));
  }
  assert.ok(pass.meanTokenCosineAfter > pass.meanTokenCosineBefore + 0.1,
    `${pass.meanTokenCosineBefore} -> ${pass.meanTokenCosineAfter}`);
  assert.ok(Math.max(...pass.attentionWeights.flat()) > 0.3, "attention is differentiated, not uniform");
  assert.equal(pass.tokensBefore.length, 17);
  assert.equal(pass.tokensBefore[0].length, 16);
  assert.equal(pass.tokensAfter.length, 17);
});

test("CLS toggle, patch size, and dimension change token geometry deterministically", () => {
  const pixels = makeTinyShapeImage(0, 7);
  const withCls = runViTPatchPass(pixels, { patchSize: 8, dModel: 8, useCls: true, seed: 1 });
  const withoutCls = runViTPatchPass(pixels, { patchSize: 8, dModel: 8, useCls: false, seed: 1 });
  assert.equal(withCls.tokenCount, 5);
  assert.equal(withoutCls.tokenCount, 4);
  assert.deepEqual(runViTPatchPass(pixels, { patchSize: 8, dModel: 8, seed: 1 }), withoutCls);
  assert.throws(() => runViTPatchPass(pixels, { patchSize: 3 }), /Patch size/);
  assert.throws(() => runViTPatchPass(pixels, { dModel: 999 }), /Model dimension/);
  assert.throws(() => runViTPatchPass([1, 2], {}), /256/);
});

test("vision lab mounts the ViT section with untrained-honesty copy", () => {
  const lab = fs.readFileSync(new URL("../src/app/labs/vision/VisionLab.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/labs/vision/VitSection.tsx", import.meta.url), "utf8");
  assert.match(lab, /<VitSection \/>/u);
  assert.match(section, /runViTPatchPass/u);
  assert.match(section, /NOT a trained|not trained|untrained/iu);
  assert.match(section, /attentionWeights|Attention weights/iu);
  assert.doesNotMatch(section, /fetch\(/u);
});
