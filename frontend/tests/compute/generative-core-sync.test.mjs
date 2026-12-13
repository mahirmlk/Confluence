import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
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
    .replaceAll("@confluence/vision-core/vit-core", "VITCORE")
    .replaceAll("../../../lib/vision/vit-core.mjs", "VITCORE"),
).digest("hex");
const pkgRoot = path.resolve(here, "../../../packages/generative-core");

test("frontend generative copies match the generative-core package sources", () => {
  for (const file of LAB_FILES) {
    const source = fs.readFileSync(path.join(pkgRoot, "src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/app/labs/generative", file));
    assert.equal(hash(copy), hash(source), file);
  }
  for (const file of LIB_FILES) {
    const source = fs.readFileSync(path.join(pkgRoot, "src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/generative", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("frontend lifecycle hooks run all five syncs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
    assert.match(pkg.scripts[hook], /sync-generative-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-forecast-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-agent-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-retrieval-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-evaluation-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-classical-ml-workspace-validator\.cjs/u, hook);
  }
});
