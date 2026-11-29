const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../src/app/datasets/studio.tsx"), "utf8");
const worker = fs.readFileSync(path.join(__dirname, "../src/app/datasets/csv-profile.worker.ts"), "utf8");

test("Dataset Studio reuses the catalog and existing evidence panel", () => {
  assert.match(source, /listDatasetsV2\(\)/);
  assert.match(source, /getDatasetDetailV2\(dataset\.name\)/);
  assert.match(source, /<DatasetInfoPanel dataset=\{selectedDataset\.metadata\}/);
});

test("local CSV intake requires consent and profiles bytes in-browser without invoking upload APIs", () => {
  assert.match(source, /checked=\{consent\}/);
  assert.match(source, /disabled=\{!consent\}/);
  assert.match(source, /file\.arrayBuffer\(\)/);
  assert.match(source, /new Worker\(new URL\("\.\/csv-profile\.worker\.ts"/);
  assert.match(worker, /new TextDecoder\("utf-8", \{ fatal: true \}\)/);
  assert.match(worker, /subtle\.digest\("SHA-256", bytes\)/);
  assert.doesNotMatch(source, /uploadCsv|uploadDataset|api\.post\(/i);
  assert.match(source, /not uploaded, persisted, or sent to providers/);
});

test("the local profile exposes target/feature roles and explicitly leaves splits and leakage unverified", () => {
  assert.match(source, /targetIndex === index \? "Target" : "Feature"/);
  assert.match(source, /No train\/validation\/test split has been created/);
  assert.match(source, /Leakage checks, duplicate detection/);
  assert.match(source, /Provenance status: unverified/);
});
