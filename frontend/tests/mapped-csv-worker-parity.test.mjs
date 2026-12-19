import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("mapped CSV fixture matches the fixed Pyodide worker source contract", async () => {
  const [fixtureText, sourceBytes, worker, validator, engine, ui] = await Promise.all([
    read("fixtures/mapped-csv-classification-v1.json"),
    readFile(resolve(here, "fixtures/mapped-csv-classification-v1.csv")),
    read("../public/workers/ml-core.worker.js"),
    read("../public/workers/classical-ml-workspace-validator.js"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    ((await Promise.all([read("../src/components/lab/ExperimentView.tsx"), read("../src/components/lab/LabShell.tsx"), read("../src/components/lab/CompareView.tsx"), read("../src/components/lab/NotebookView.tsx"), read("../src/components/lab/SetupFolder.tsx"), read("../src/components/lab/LabSession.tsx")])).join("")),
  ]);
  const fixture = JSON.parse(fixtureText);
  // The fixture is stored LF-canonical in Git but Windows checkouts may
  // materialize CRLF. Hash the LF-normalized bytes so the pinned fixture
  // identity is stable across platforms (row parsing below also tolerates CRLF).
  const sourceSha256 = createHash("sha256").update(Buffer.from(sourceBytes.toString("utf8").replace(/\r\n/gu, "\n"), "utf8")).digest("hex");
  const sourceLines = sourceBytes.toString("utf8").trimEnd().split(/\r?\n/u);
  const sourceHeaders = sourceLines[0].split(",");
  const mappedRows = sourceLines.slice(1).flatMap((line, sourceIndex) => {
    const [left, right, label] = line.split(",");
    return left && right && label
      ? [{ X: [Number(left), Number(right)], label, rowId: `${sourceSha256}:${sourceIndex}` }]
      : [];
  });
  const classNames = [...new Set(mappedRows.map((row) => row.label))].sort();
  assert.equal(fixture.schema_version, 1);
  assert.equal(fixture.source_sha256, sourceSha256);
  assert.deepEqual(fixture.feature_names, sourceHeaders.slice(0, 2));
  assert.deepEqual(fixture.class_names, classNames);
  assert.deepEqual(fixture.X, mappedRows.map((row) => row.X));
  assert.deepEqual(fixture.y, mappedRows.map((row) => classNames.indexOf(row.label)));
  assert.deepEqual(fixture.row_ids, mappedRows.map((row) => row.rowId));
  assert.equal(fixture.X.length, fixture.y.length);
  assert.equal(fixture.X.length, fixture.row_ids.length);
  assert.equal(new Set(fixture.row_ids).size, fixture.row_ids.length);
  assert.ok(fixture.row_ids.every((id) => id.startsWith(`${fixture.source_sha256}:`)));

  assert.match(engine, /"uploaded-classification"/u);
  assert.match(engine, /"uploaded-autopsy"/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(worker, /if \(request\.operation === "uploaded-classification"\)/u);
  assert.match(worker, /if \(request\.operation === "uploaded-autopsy"\)/u);
  assert.match(validator, /operation === "uploaded-classification"[\s\S]*?\["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "resolution"\]/u);
  assert.match(validator, /operation === "uploaded-autopsy"[\s\S]*?\["operation", "algorithm", "hyperparameters", "X", "y", "feature_names", "class_names", "source_sha256", "row_ids"/u);
  assert.match(worker, /run_uploaded_classification_visualization\(/u);
  assert.match(worker, /np\.asarray\(request\["X"\], dtype=float\), np\.asarray\(request\["y"\], dtype=int\)/u);
  assert.match(worker, /request\["algorithm"\], request\["hyperparameters"\], request\["resolution"\]/u);
  assert.match(worker, /build_failure_autopsy\(/u);
  assert.match(worker, /test_fraction=request\["test_fraction"\]/u);
  assert.match(worker, /random_state=request\["random_state"\]/u);
  assert.match(worker, /failure\["source_row_id"\] = request\["row_ids"\]\[failure\["sample_id"\]\]/u);
  assert.match(worker, /holdout_sample_ids = result\["split"\]\["holdout_sample_ids"\]/u);
  assert.match(worker, /holdout_source_row_ids = \[request\["row_ids"\]\[sample_id\] for sample_id in holdout_sample_ids\]/u);
  assert.match(worker, /result\["local_source_identity"\] = \{[\s\S]*?"source_sha256": request\["source_sha256"\]\.lower\(\),[\s\S]*?"row_count": len\(request\["row_ids"\]\),[\s\S]*?"holdout_source_row_ids": holdout_source_row_ids/u);
  assert.match(worker, /holdout rows do not match the uploaded CSV fingerprint/u);

  assert.match(ui, /operation: "uploaded-classification"/u);
  assert.match(ui, /operation: "uploaded-autopsy"/u);
  assert.match(ui, /source_sha256: uploadedCsv\.sha256/u);
  assert.match(ui, /row_ids: uploadedCsv\.rowIds/u);
});