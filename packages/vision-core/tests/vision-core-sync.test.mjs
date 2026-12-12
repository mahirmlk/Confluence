import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "image-ops.ts",
  "detection-core.mjs",
  "detection-core.d.mts",
  "vit-core.mjs",
  "vit-core.d.mts",
  "multimodal-core.mjs",
  "multimodal-core.d.mts",
];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/vision", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/vision-core");
  assert.equal(pkg.private, true);
  for (const sub of ["image-ops", "detection-core", "vit-core", "multimodal-core"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-vision-core/u);
});

test("package sources run standalone (patchify + retrieval)", async () => {
  const vit = await import("../src/vit-core.mjs");
  const multi = await import("../src/multimodal-core.mjs");
  const image = vit.makeTinyShapeImage(0, 42);
  const pass = vit.runViTPatchPass(image, { patchSize: 4, dModel: 8, seed: 1 });
  assert.equal(pass.tokenCount, 16);
  const gallery = multi.makeMultimodalGallery(100);
  const evaluation = multi.evaluateTextQuery(gallery, "horizontal bar", 0, 3);
  assert.equal(evaluation.precisionAtK, 1);
});
