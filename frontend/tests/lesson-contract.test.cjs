const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const lesson = require("../src/app/labs/neural/xor-lesson-manifest.cjs");
const { validateLessonManifest } = require("../src/app/labs/neural/lesson-contract.cjs");

const VIEWS = [
  "experiment-controls",
  "learned-boundary",
  "loss-over-epochs",
  "representation-debugger",
  "sample-inspector",
];

test("authored XOR lesson satisfies the complete learning contract and links to real views", () => {
  assert.deepEqual(validateLessonManifest(lesson, { viewIds: VIEWS }), []);
  assert.equal(lesson.experiment.preset.values.optimizer, "adam");
  assert.equal(lesson.challenge.contrastingPreset.values.optimizer, "sgd");
  assert.equal(lesson.evidence.provenance.includes("TensorFlow.js CPU worker"), true);
  assert.equal(lesson.steps.kind, "temporal");
});

test("contract reports all missing learning sections in one pass", () => {
  const incomplete = structuredClone(lesson);
  delete incomplete.context.example;
  incomplete.math.symbols = [];
  incomplete.steps.items[1].evidence = " ";
  incomplete.references.sources[0].url = "http://not-secure.example";
  const issues = validateLessonManifest(incomplete, { viewIds: VIEWS });
  assert.ok(issues.includes("context.example: required non-empty text"));
  assert.ok(issues.includes("math.symbols: expected at least one authored entry"));
  assert.ok(issues.includes("steps.items[1]: title and evidence are required"));
  assert.ok(issues.includes("references.sources[0].url: expected an https URL"));
  assert.equal(issues.length >= 4, true);
});

test("contract catches links that point at no rendered experiment view", () => {
  const invalidLink = structuredClone(lesson);
  invalidLink.links[0].view = "future-placeholder";
  const issues = validateLessonManifest(invalidLink, { viewIds: VIEWS });
  assert.ok(issues.includes("links[0].view: unknown view #future-placeholder"));
});

test("every lesson deep link has a matching rendered anchor in the neural route", () => {
  const page = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/NeuralLab.tsx"), "utf8");
  const renderedIds = [...page.matchAll(/id="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(validateLessonManifest(lesson, { viewIds: renderedIds }), []);
});

test("malformed step values are reported instead of throwing", () => {
  const malformed = structuredClone(lesson);
  malformed.steps.items[0].title = 7;
  assert.doesNotThrow(() => validateLessonManifest(malformed));
  const issues = validateLessonManifest(malformed);
  assert.ok(issues.includes("steps.items[0]: title and evidence are required"));
});
