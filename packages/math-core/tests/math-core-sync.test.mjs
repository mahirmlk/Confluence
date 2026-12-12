import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = fs.readdirSync(path.join(root, "src")).sort();
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  assert.ok(FILES.length >= 26, `expected >=26 kernel files, got ${FILES.length}`);
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/math", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares every kernel export and the sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/math-core");
  assert.equal(pkg.private, true);
  for (const file of FILES.filter((f) => f.endsWith(".mjs"))) {
    assert.ok(pkg.exports[`./${file.replace(/\.mjs$/, "")}`], `missing export for ${file}`);
  }
  assert.match(pkg.scripts.sync, /sync-math-core/u);
});

test("package kernels run standalone (vectors + matrix transform)", async () => {
  const vectors = await import("../src/vector-core.mjs");
  const orthogonal = vectors.inspectVectors([1, 0], [0, 1]);
  assert.equal(orthogonal.dot, 0);
  assert.ok(Math.abs(orthogonal.cosineSimilarity) < 1e-12);
  const matrices = await import("../src/matrix-core.mjs");
  const transformed = matrices.inspectMatrixTransform([[2, 0], [0, 1]], [3, 4]);
  assert.ok(JSON.stringify(transformed).includes("6"), "scaled x component should appear in the inspection");
});
