import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "ddpm-math.ts",
  "dpo-math.ts",
  "flash-attention-math.ts",
  "flow-matching-math.ts",
  "lora-math.ts",
  "moe-math.ts",
  "residual-gradients.ts",
];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/research", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/research-core");
  assert.equal(pkg.private, true);
  for (const sub of ["ddpm-math", "dpo-math", "flash-attention-math", "flow-matching-math", "lora-math", "moe-math", "residual-gradients"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-research-core/u);
});

test("package kernels run standalone with exact measured values", async () => {
  const ddpm = await import("../src/ddpm-math.ts");
  const betas = ddpm.linearBetaSchedule(1000);
  assert.equal(betas[0], ddpm.DDPM_BETA_MIN);
  assert.equal(betas[999], ddpm.DDPM_BETA_MAX);
  assert.equal(ddpm.alphaBarAt(0, betas), 1);
  assert.ok(ddpm.alphaBarAt(999, betas) > 0 && ddpm.alphaBarAt(999, betas) < 1e-3);
  assert.ok(Math.abs(ddpm.forwardSample(2, 0.5, 0.25) - (Math.sqrt(0.25) * 2 + Math.sqrt(0.75) * 0.5)) < 1e-12);

  const dpo = await import("../src/dpo-math.ts");
  assert.ok(Math.abs(dpo.dpoLoss(0, 0, 0, 0, 0.1) - Math.LN2) < 1e-12, "policy=reference must give ln2");
  assert.ok(dpo.dpoLoss(-0.1, -1, -2, -0.5, 0.5) < Math.LN2, "favored chosen pair must beat ln2");
  assert.throws(() => dpo.dpoLoss(2, 0, -2, 0, 0.5), /log-probability must be finite/u, "positive log-probabilities are rejected");

  const flash = await import("../src/flash-attention-math.ts");
  assert.equal(flash.attentionMacs(4, 2), 64);
  const merged = flash.mergeSoftmaxBlocks(1, 2, 3, 4);
  assert.equal(merged.max, 3);
  assert.ok(Math.abs(merged.sum - (2 * Math.exp(-2) + 4)) < 1e-12);

  const flow = await import("../src/flow-matching-math.ts");
  assert.deepEqual(flow.conditionalPath([0, 0], [2, 4], 0), [0, 0]);
  assert.deepEqual(flow.conditionalPath([0, 0], [2, 4], 1), [2, 4]);
  assert.deepEqual(flow.conditionalVelocity([0, 0], [2, 4]), [2, 4]);

  const moe = await import("../src/moe-math.ts");
  assert.deepEqual(moe.softmax([0, 0]), [0.5, 0.5]);
  const route = moe.top1Routing([1, 5, 2]);
  assert.equal(route.expert, 1);
  assert.ok(route.probability > 0.93 && route.probability < 0.94);
  assert.equal(moe.expertCapacity(10, 4, 1.25), 4);

  const residual = await import("../src/residual-gradients.ts");
  assert.equal(residual.gradientFactor(3, 0.5, false), 0.125);
  assert.equal(residual.gradientFactor(3, 0.5, true), 3.375);
});
