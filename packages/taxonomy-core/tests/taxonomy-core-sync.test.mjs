import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  const source = fs.readFileSync(path.join(root, "src", "index.ts"));
  const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/taxonomy", "index.ts"));
  assert.equal(hash(copy), hash(source));
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/taxonomy-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./taxonomy"], "./src/index.ts");
  assert.match(pkg.scripts.sync, /sync-taxonomy-core/u);
});

test("package taxonomy is complete and well-formed standalone", async () => {
  const { BOUNDARY_TAXONOMY } = await import("../src/index.ts");
  const tags = Object.keys(BOUNDARY_TAXONOMY);
  assert.equal(tags.length, 13);
  for (const tag of ["linear", "instance-based", "tree-based", "margin-kernel", "probabilistic", "neural", "boosting", "centroid-based", "density-based", "hierarchical", "distribution-based", "graph-based", "manifold"]) {
    assert.ok(tags.includes(tag), `missing taxonomy tag ${tag}`);
  }
  const labels = new Set();
  const colors = new Set();
  for (const entry of Object.values(BOUNDARY_TAXONOMY)) {
    assert.ok(entry.label.trim().length > 0);
    assert.ok(entry.description.trim().length > 0);
    assert.match(entry.color, /^#[0-9a-f]{6}$/u);
    labels.add(entry.label);
    colors.add(entry.color);
  }
  assert.equal(labels.size, 13, "labels must stay unique across surfaces");
  assert.equal(colors.size, 13, "colors must stay unique so families remain distinguishable at a glance");
});
