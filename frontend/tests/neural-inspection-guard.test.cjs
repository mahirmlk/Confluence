const assert = require("node:assert/strict");
const test = require("node:test");
const inspection = require("../src/app/labs/neural/neural-inspection.cjs");

const CHECKPOINT = [
  { weights: [{ values: [0.5, -0.5, 0.25, 0.75] }, { values: [0.1, -0.2] }] },
  { weights: [{ values: [0.9, -0.4] }, { values: [0.05] }] },
];

test("inspectSample computes the recorded-checkpoint forward pass and guards malformed inputs", () => {
  const result = inspection.inspectSample(CHECKPOINT, { x: 1, y: -1, label: 1 });
  assert.equal(result.hiddenActivation.length, 2);
  assert.ok(Math.abs(result.probability - inspection.predictProbability(CHECKPOINT, 1, -1)) < 1e-12);
  assert.ok(result.probability > 0 && result.probability < 1);
  assert.equal(result.gradient_norms.length, 2);
  assert.ok(result.gradient_norms.every((value) => Number.isFinite(value)));

  assert.throws(() => inspection.inspectSample(undefined, { x: 1, y: 0, label: 0 }), /finite two-layer checkpoint/);
  assert.throws(() => inspection.inspectSample(CHECKPOINT, null), /finite two-layer checkpoint/);
  assert.throws(() => inspection.inspectSample(CHECKPOINT, { x: Number.NaN, y: 0, label: 0 }), /finite two-layer checkpoint/);
  assert.throws(
    () => inspection.inspectSample([{ weights: [{ values: [1] }, { values: [0, 0] }] }, CHECKPOINT[1]], { x: 1, y: 1, label: 0 }),
    /tensor shapes do not match/,
  );
  assert.throws(() => inspection.predictProbability(undefined, 1, 1), /finite two-layer checkpoint/);
  assert.throws(() => inspection.predictProbability(CHECKPOINT, Number.POSITIVE_INFINITY, 0), /finite two-layer checkpoint/);
});

test("all SVG titles use single-string children (React #418 regression)", () => {
  const fs = require("node:fs");
  const path = require("node:path");
  const srcRoot = path.resolve(__dirname, "../src");
  const files = [];
  const walk = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.name.endsWith(".tsx")) files.push(full);
    }
  };
  walk(srcRoot);
  let scanned = 0;
  for (const file of files) {
    const source = fs.readFileSync(file, "utf8").replace(/\r\n/gu, "\n");
    for (const match of source.matchAll(/<title>([\s\S]*?)<\/title>/gu)) {
      scanned += 1;
      const content = match[1].trim();
      const isPlainText = !content.includes("{");
      const isSingleExpression = content.startsWith("{") && content.endsWith("}");
      assert.ok(
        isPlainText || isSingleExpression,
        `${path.relative(srcRoot, file)}: <title> must have a single string child, found: ${content.slice(0, 120)}`,
      );
    }
  }
  assert.ok(scanned >= 30, `expected to scan many SVG titles, scanned ${scanned}`);
});
