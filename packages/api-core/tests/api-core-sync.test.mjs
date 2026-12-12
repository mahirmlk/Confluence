import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["client.ts"];
const SPECIFIER_PAIRS = [
  ["../../../frontend/src/lib/api/types", "./types"],
  ["../../app-core/src/config.ts", "@/lib/config"],
];
const normalize = (text) => SPECIFIER_PAIRS.reduce(
  (acc, [pkg, front], index) => acc.replaceAll(pkg, `SPEC${index}`).replaceAll(front, `SPEC${index}`),
  text.replace(/\r\n/gu, "\n"),
);
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("every synced file matches its frontend copy (EOL + specifier normalized)", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/api", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/api-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./client"], "./src/client.ts");
  assert.match(pkg.scripts.sync, /sync-api-core/u);
});

// axios resolves frontend-side until the workspace migration, so
// this package asserts content invariants textually; runtime
// behavior is covered by frontend suites against the synced copy.
test("package source carries the client surface", () => {
  const client = fs.readFileSync(path.join(root, "src", "client.ts"), "utf8");
  assert.match(client, /export const api = axios\.create/u);
  assert.match(client, /from "axios"/u);
  assert.match(client, /import type \{ components \}/u, "generated types stay type-only");
  for (const name of [
    "getModelAutopsy", "predictClassification", "predictRegression", "predictClustering",
    "listDatasetsV2", "getDatasetDetailV2", "explainPrediction", "compareHyperparameters",
    "runBenchmark", "pcaExplore", "generateCode", "assistantChat",
  ]) {
    assert.ok(client.includes(`export async function ${name}`), `missing endpoint ${name}`);
  }
  for (const iface of ["ModelAutopsyResponse", "DatasetListV2Response"]) {
    assert.ok(client.includes(`export interface ${iface}`), `missing interface ${iface}`);
  }
  assert.ok(client.includes("export type PredictionResponse"), "missing PredictionResponse alias");
});
