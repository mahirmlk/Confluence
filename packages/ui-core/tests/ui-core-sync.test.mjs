import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  { source: "store.ts", target: "store/index.ts" },
  { source: "useIsMobile.ts", target: "hooks/useIsMobile.ts" },
];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const { source, target } of FILES) {
    const pkg = fs.readFileSync(path.join(root, "src", source));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib", target));
    assert.equal(hash(copy), hash(pkg), target);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/ui-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./store"], "./src/store.ts");
  assert.equal(pkg.exports["./use-is-mobile"], "./src/useIsMobile.ts");
  assert.match(pkg.scripts.sync, /sync-ui-core/u);
});

// Runtime imports (zustand/react) resolve frontend-side until the
// workspace migration, so this package asserts content invariants
// textually; runtime behavior is covered by frontend suites
// against the synced copies.
test("package sources carry the catalog and hook contracts", () => {
  const store = fs.readFileSync(path.join(root, "src", "store.ts"), "utf8");
  assert.match(store, /export const ALGORITHMS/u);
  assert.match(store, /export type AlgorithmFamily/u);
  assert.match(store, /from "zustand"/u);
  for (const name of ["logistic-regression", "knn", "random-forest", "mlp"]) {
    assert.ok(store.includes(`name: "${name}"`), `catalog missing ${name}`);
  }
  const hook = fs.readFileSync(path.join(root, "src", "useIsMobile.ts"), "utf8");
  assert.match(hook, /export function useIsMobile/u);
  assert.match(hook, /breakpoint = 768/u);
  assert.match(hook, /window\.matchMedia/u);
});
