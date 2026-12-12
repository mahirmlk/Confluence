import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const LAB_FILES = [
  "diffusion-core.mjs", "diffusion-core.d.mts",
  "diffusion-ui.mjs", "diffusion-ui.d.mts",
  "flow-core.mjs", "flow-core.d.mts",
  "sampler-core.mjs", "sampler-core.d.mts",
  "image-diffusion-core.mjs", "image-diffusion-core.d.mts",
];
const LIB_FILES = [
  "vae-core.mjs", "vae-core.d.mts",
  "gan-core.mjs", "gan-core.d.mts",
  "guidance-core.mjs", "guidance-core.d.mts",
];
const hash = (buf) => createHash("sha256").update(
  buf.toString("utf8").replace(/\r\n/gu, "\n")
    .replaceAll("../../vision-core/src/vit-core.mjs", "VITCORE")
    .replaceAll("../../../lib/vision/vit-core.mjs", "VITCORE"),
).digest("hex");

test("every synced file matches its frontend home (EOL-normalized)", () => {
  for (const file of LAB_FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/app/labs/generative", file));
    assert.equal(hash(copy), hash(source), file);
  }
  for (const file of LIB_FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/generative", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/generative-core");
  assert.equal(pkg.private, true);
  for (const sub of ["diffusion-core", "diffusion-ui", "flow-core", "sampler-core", "vae-core", "gan-core", "guidance-core"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-generative-core/u);
});

test("package sources run standalone (diffusion schedule + sampler)", async () => {
  const diffusion = await import("../src/diffusion-core.mjs");
  const samplers = await import("../src/sampler-core.mjs");
  const schedule = diffusion.buildSchedule(64);
  assert.equal(schedule.alphaBar.length, 65);
  const result = samplers.runSamplerComparison({ sampler: "ddim-eta0", nfe: 16, samples: 60, seed: 1000 });
  assert.ok(Number.isFinite(result.wasserstein) && result.wasserstein < 0.5);
});
