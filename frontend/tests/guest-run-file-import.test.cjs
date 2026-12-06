const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../src/components/workspace/GuestRunWorkspace.tsx"), "utf8");
const artifactContract = fs.readFileSync(path.join(__dirname, "../src/lib/compute/run-artifact-envelope.ts"), "utf8");
const importStart = source.indexOf("const importLocalRunFile = async (file: File) => {");
const importEnd = source.indexOf("\n  const removeCloudRun", importStart);
const importHandler = source.slice(importStart, importEnd);

test("local JSON import is byte-bounded, strict about fields and sanitized before IndexedDB", () => {
  assert.ok(importStart >= 0 && importEnd > importStart, "local import handler is present");
  assert.match(source, /IMPORT_FILE_BYTES_LIMIT = 4 \* 1024 \* 1024/u);
  assert.match(importHandler, /file\.size <= 0 \|\| file\.size > IMPORT_FILE_BYTES_LIMIT/u);
  assert.match(importHandler, /JSON\.parse\(await file\.text\(\)\)/u);
  assert.match(importHandler, /Object\.keys\(parsed\)\.some\(\(key\) => !allowedKeys\.has\(key\)\)/u);
  assert.match(importHandler, /RUN_SNAPSHOT_FIELDS\.filter\(\(key\) => Object\.hasOwn\(parsed, key\)\)/u);
  assert.match(importHandler, /await importGuestRunSnapshot\(snapshot, parentRunId, destination, experimentId \|\| null\)/u);
  assert.match(importHandler, /await unwrapRunArtifactEnvelope\(parsed\)/u);
  assert.match(artifactContract, /payload_sha256/u);
  assert.match(source, /createRunArtifactEnvelope\(/u);
  assert.match(importHandler, /payload\.provenance\.engine !== "Pyodide Web Worker"/u);
  assert.match(importHandler, /JSON\.stringify\(payload\.provenance\) !== JSON\.stringify\(envelope\.provenance\)/u);
  assert.match(source, /Import run JSON into this project/u);
  assert.match(source, /does not rerun the experiment or upload the file/u);
});

test("local JSON import does not use a network or execute imported content", () => {
  assert.doesNotMatch(importHandler, /fetch\(|sendBeacon|XMLHttpRequest|eval\(|new Function/u);
});
