const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../src/app/datasets/studio.tsx"), "utf8");
const worker = fs.readFileSync(path.join(__dirname, "../src/app/datasets/csv-profile.worker.ts"), "utf8");
const selector = fs.readFileSync(path.join(__dirname, "../src/components/controls/DatasetSelector.tsx"), "utf8");
const cache = fs.readFileSync(path.join(__dirname, "../src/lib/datasets/catalog-cache.ts"), "utf8");

test("Dataset Studio reuses the catalog and existing evidence panel", () => {
  assert.match(source, /listDatasetsV2\(\)/);
  assert.match(source, /getDatasetDetailV2\(dataset\.name\)/);
  assert.match(source, /<DatasetInfoPanel dataset=\{selectedDataset\.metadata\}/);
});

test("registered dataset metadata is cached locally while sample rows retain the live detail path", () => {
  assert.match(source, /readDatasetCatalogCache\(\)/);
  assert.match(source, /writeDatasetCatalogCache\(response\)/);
  assert.match(source, /getDatasetDetailV2\(dataset\.name\)/);
  assert.match(source, /readDatasetDetailCache\(dataset\.name\)/);
  assert.match(source, /writeDatasetDetailCache\(detail\)/);
  assert.match(source, /previously loaded five-row sample saved in this browser/);
  assert.match(selector, /readDatasetCatalogCache\(\)/);
  assert.match(selector, /writeDatasetCatalogCache\(res\)/);
  assert.match(cache, /indexedDB\.open\(DATABASE_NAME, 1\)/);
  assert.match(cache, /let settled = false;[\s\S]{0,180}const fail = \(error: unknown\) => \{[\s\S]{0,100}if \(settled\) return;[\s\S]{0,80}settled = true;[\s\S]{0,80}reject\(error\);/);
  assert.match(cache, /request\.onblocked = \(\) => fail\(new Error\("The local dataset catalog cache is blocked by another tab\./);
  assert.match(cache, /request\.onsuccess = \(\) => \{\s*const database = request\.result;\s*if \(settled\) \{\s*database\.close\(\);\s*return;/);
  assert.match(cache, /request\.onupgradeneeded = \(\) => \{\s*\/\/ A blocked open can settle as a rejection before another tab closes\.[\s\S]{0,180}if \(settled\) \{\s*request\.transaction\?\.abort\(\);/);
  assert.match(cache, /MAX_CACHE_AGE_MS/);
  assert.match(cache, /schema_version: CACHE_SCHEMA_VERSION/);
  assert.match(cache, /response\.datasets\.every\(isDatasetMeta\)/);
  assert.match(cache, /MAX_DETAIL_CACHE_BYTES/);
  assert.match(cache, /MAX_CACHED_DETAILS = 16/);
  assert.match(cache, /const existingRequest = store\.getAll\(\)/);
  assert.match(cache, /record\.response\.sample\.length > 5/);
  assert.match(cache, /writeDatasetDetailCache/);
});

test("local tabular intake requires consent and profiles bytes in-browser without invoking upload APIs", () => {
  assert.match(source, /checked=\{consent\}/);
  assert.match(source, /disabled=\{!consent\}/);
  assert.match(source, /file\.arrayBuffer\(\)/);
  assert.match(source, /new Worker\(new URL\("\.\/csv-profile\.worker\.ts"/);
  assert.match(worker, /new TextDecoder\("utf-8", \{ fatal: true \}\)/);
  assert.match(worker, /subtle\.digest\("SHA-256", bytes\)/);
  assert.doesNotMatch(source, /uploadCsv|uploadDataset|api\.post\(/i);
  assert.match(source, /never sent to the catalog API or a model provider/);
  assert.match(source, /saveCsvHandoff\(localDataset\.sourceFile, target, selectedFeatures\)/);
  assert.match(source, /file_type: fileType/);
  assert.match(source, /\.csv,\.tsv,\.txt,\.json/);
  assert.match(source, /Use this dataset in the ML lab/);
});

test("CSV, TSV, delimited TXT, and flat JSON all use the local worker by default; only an explicit legacy action transfers a file", () => {
  const uploadPanel = fs.readFileSync(path.join(__dirname, "../src/components/controls/UploadPanel.tsx"), "utf8");
  assert.match(uploadPanel, /\["csv", "tsv", "txt", "json"\]/);
  assert.match(uploadPanel, /file_type: extension as "csv" \| "tsv" \| "txt" \| "json"/);
  assert.match(uploadPanel, /worker\.postMessage\(\{ request_id: requestId, bytes, file_type:/);
  assert.match(worker, /file_type: "csv" \| "tsv" \| "txt" \| "json"/);
  assert.match(worker, /!\["csv", "tsv", "txt", "json"\]\.includes\(event\.data\.file_type\)/);
  assert.match(worker, /parseTabSeparatedText\(decoded, limits\)/);
  assert.match(worker, /parseTextTable\(decoded, limits\)/);
  assert.match(worker, /parseJsonTable\(decoded, limits\)/);
  assert.match(uploadPanel, /if \(!info && file && error\)/);
  assert.match(uploadPanel, /The file stayed in this browser/);
  assert.match(uploadPanel, /Send to legacy server API/);
  assert.match(uploadPanel, /body\.append\("file", file\)/);
});

test("CSV, TSV, and TXT all use the local worker by default; only an explicit legacy action transfers a file", () => {
  const uploadPanel = fs.readFileSync(path.join(__dirname, "../src/components/controls/UploadPanel.tsx"), "utf8");
  assert.match(uploadPanel, /\["csv", "tsv", "txt", "json"\]/);
  assert.match(uploadPanel, /file_type: extension as "csv" \| "tsv" \| "txt" \| "json"/);
  assert.match(uploadPanel, /worker\.postMessage\(\{ request_id: requestId, bytes, file_type:/);
  assert.match(worker, /file_type: "csv" \| "tsv" \| "txt" \| "json"/);
  assert.match(worker, /!\["csv", "tsv", "txt", "json"\]\.includes\(event\.data\.file_type\)/);
  assert.match(worker, /parseTabSeparatedText\(decoded, limits\)/);
  assert.match(worker, /parseTextTable\(decoded, limits\)/);
  assert.match(worker, /parseJsonTable\(decoded, limits\)/);
  assert.match(uploadPanel, /if \(!info && file && error\)/);
  assert.match(uploadPanel, /The file stayed in this browser/);
  assert.match(uploadPanel, /Send to legacy server API/);
  assert.match(uploadPanel, /body\.append\("file", file\)/);
});

test("the local profile exposes target/feature roles and explicitly leaves splits and leakage unverified", () => {
  assert.match(source, /targetIndex === index \? "Target" : selectedFeatures\.includes\(column\.name\) \? "Selected feature" : "Available"/);
  assert.match(source, /Numeric feature mapping/);
  assert.match(source, /targetCopyColumns\.map\(\(\{ name, comparableRows, totalRows \}\) => `\$\{name\} \(\$\{comparableRows\}\/\$\{totalRows\} rows compared\)`\)/);
  assert.match(source, /including categorical or unselected fields/);
  assert.match(source, /mappingProfile\.completeRows/);
  assert.match(source, /Exact duplicate rows/);
  assert.match(source, /not, by themselves, evidence of train\/test leakage/);
  assert.match(source, /No train\/validation\/test split has been created/);
  assert.match(source, /target-proxy review have not been run/);
  assert.match(source, /Provenance status: unverified/);
});
