import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  evaluateTextQuery,
  imageFeatures,
  makeMultimodalGallery,
  retrieveByText,
  textFeatures,
} from "@confluence/vision-core/multimodal-core";
import { makeTinyShapeImage } from "@confluence/vision-core/vit-core";

test("image features separate horizontal from vertical energy on synthetic shapes", () => {
  const horizontal = imageFeatures(makeTinyShapeImage(0, 5));
  const vertical = imageFeatures(makeTinyShapeImage(1, 5));
  const plus = imageFeatures(makeTinyShapeImage(2, 5));
  assert.equal(horizontal.length, 6);
  assert.ok(horizontal[0] > horizontal[1], `horizontal energy ${horizontal[0]} should exceed vertical ${horizontal[1]}`);
  assert.ok(vertical[1] > vertical[0], `vertical energy ${vertical[1]} should exceed horizontal ${vertical[0]}`);
  assert.ok(plus[2] >= Math.min(plus[0], plus[1]) - 1e-12);
  assert.ok(horizontal.every((v) => Number.isFinite(v)));
  assert.throws(() => imageFeatures([1, 2, 3]), /256 finite/);
});

test("text features map keywords onto the shared dimensions", () => {
  assert.deepEqual(textFeatures("horizontal bar"), [1, 0, 0, 0.3, 0.3, 0.5]);
  const plus = textFeatures("plus sign");
  assert.equal(plus[2], 1);
  assert.ok(plus[0] >= 0.7 && plus[1] >= 0.7);
  assert.equal(textFeatures("thick dense shape")[3], 0.8);
  assert.equal(textFeatures("thin sparse")[3], 0.15);
  assert.throws(() => textFeatures(""), /non-empty/);
  assert.throws(() => textFeatures("x".repeat(121)), /limited to 120/);
});

test("gallery is seeded and balanced; preset queries retrieve the right class at precision 1", () => {
  const gallery = makeMultimodalGallery(100);
  assert.equal(gallery.length, 30);
  assert.deepEqual(gallery.map((g) => g.label), [...Array(10).fill(0), ...Array(10).fill(1), ...Array(10).fill(2)]);
  assert.deepEqual(makeMultimodalGallery(100).map((g) => g.id), gallery.map((g) => g.id));
  const presets = [
    ["horizontal bar", 0],
    ["tall vertical shape", 1],
    ["plus sign cross", 2],
    ["wide horizontal dense shape", 0],
  ];
  for (const [query, expected] of presets) {
    const evaluation = evaluateTextQuery(gallery, query, expected, 3);
    assert.equal(evaluation.precisionAtK, 1, `${query} precision@3 should be 1, got ${evaluation.precisionAtK}`);
    assert.equal(evaluation.hits, 3);
    assert.equal(evaluation.relevantTotal, 10);
  }
});

test("retrieval is exact cosine order with deterministic tie-breaking", () => {
  const gallery = makeMultimodalGallery(100);
  const first = retrieveByText(gallery, "horizontal bar", 10);
  const scores = first.results.map((r) => r.score);
  assert.deepEqual(scores, [...scores].sort((a, b) => b - a));
  assert.ok(scores.every((s) => s >= -1 && s <= 1));
  assert.deepEqual(retrieveByText(gallery, "horizontal bar", 10), first);
  assert.throws(() => retrieveByText(gallery, "horizontal bar", 0), /k must be/);
  assert.throws(() => retrieveByText([], "horizontal bar", 3), /non-empty/);
  assert.throws(() => evaluateTextQuery(gallery, "horizontal bar", 9), /Expected label/);
});

test("vision lab mounts the multimodal section with not-a-dual-encoder copy", () => {
  const lab = fs.readFileSync(new URL("../src/app/labs/vision/VisionLab.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/labs/vision/MultimodalSection.tsx", import.meta.url), "utf8");
  assert.match(lab, /<MultimodalSection \/>/u);
  assert.match(section, /retrieveByText/u);
  assert.match(section, /NOT.*trained dual encoder|not.*trained dual encoder/iu);
  assert.doesNotMatch(section, /fetch\(/u);
});
