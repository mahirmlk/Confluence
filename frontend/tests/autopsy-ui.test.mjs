import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const explorerPath = resolve(here, "../src/components/training/WrongPredictionExplorer.tsx");
const appPath = resolve(here, "../src/app/app/page.tsx");
const clientPath = resolve(here, "../../packages/api-core/src/client.ts");

test("existing training-error inspection remains available beside held-out review", async () => {
  const [explorer, app] = await Promise.all([
    readFile(explorerPath, "utf8"),
    ((async () => { const parts = await Promise.all([readFile(resolve(here, "../src/components/lab/ExperimentView.tsx"), "utf8"), readFile(resolve(here, "../src/components/lab/LabShell.tsx"), "utf8"), readFile(resolve(here, "../src/components/lab/CompareView.tsx"), "utf8"), readFile(resolve(here, "../src/components/lab/NotebookView.tsx"), "utf8"), readFile(resolve(here, "../src/components/lab/SetupFolder.tsx"), "utf8"), readFile(resolve(here, "../src/components/lab/LabSession.tsx"), "utf8")]); return parts.join(""); })()),
  ]);

  assert.match(explorer, /api\.post<WrongPredictionsResult>\("\/wrong-predictions"/u);
  assert.match(explorer, /Training errors/u);
  assert.match(explorer, /Held-out review/u);
  assert.match(explorer, /operation: "training-errors"/u);
  assert.match(explorer, /This is training-set resubstitution/u);
  assert.match(explorer, /runServerTrainingFallback/u);
  assert.match(app, /dataSource=\{dataSource\}/u);
});

test("held-out review is synthetic-only and shows the stratified refit semantics", async () => {
  const explorer = await readFile(explorerPath, "utf8");

  assert.match(explorer, /dataSource !== "synthetic"/u);
  assert.match(explorer, /Inline, custom and generator data are not sent or substituted/u);
  assert.match(explorer, /stratified 75% training split/u);
  assert.match(explorer, /untouched 25% holdout/u);
  assert.match(explorer, /Rows are actual classes; columns are predicted classes/u);
  assert.match(explorer, /Candidate confusion matrix/u);
  assert.match(explorer, /same seeded split/u);
  assert.match(explorer, /immutable baseline case/u);
});

test("supported synthetic classifiers expose a bounded local Pyodide Autopsy path", async () => {
  const explorer = await readFile(explorerPath, "utf8");
  const client = await readFile(resolve(here, "../../packages/compute-core/src/local-ml.ts"), "utf8");
  const coordinator = await readFile(resolve(here, "../../packages/compute-core/src/pyodide-run-coordinator.ts"), "utf8");

  assert.match(explorer, /Run locally with Pyodide/u);
  assert.match(explorer, /Use server fallback/u);
  const serverAutopsy = explorer.slice(explorer.indexOf("const runAutopsy = async"), explorer.indexOf("const runLocalAutopsy = async"));
  const localAutopsy = explorer.slice(explorer.indexOf("const runLocalAutopsy = async"), explorer.indexOf("const cancelAutopsy ="));
  assert.match(serverAutopsy, /getModelAutopsy\(/u);
  assert.doesNotMatch(localAutopsy, /getModelAutopsy|api\.post/u);
  assert.match(explorer, /dataset_name: datasetName/u);
  assert.match(explorer, /new PyodideRunCoordinator\(client\)/u);
  assert.match(explorer, /coordinator\.start<ModelAutopsyResponse>\(localRequest/u);
  assert.match(explorer, /localCoordinatorRef\.current\?\.cancel\(localRunIdRef\.current\)/u);
  assert.doesNotMatch(explorer, /client\.runAutopsy\(/u);
  assert.match(coordinator, /moduleId = "classical-ml-workspace"/u);
  assert.match(explorer, /Cancel run/u);
  assert.match(client, /runAutopsy\(/u);
  assert.match(client, /LocalAutopsyRequest/u);
});

test("typed client invokes the bounded autopsy route and supports cancellation", async () => {
  const client = await readFile(clientPath, "utf8");

  assert.match(client, /export interface ModelAutopsyRequest/u);
  assert.match(client, /export interface ModelAutopsyResponse/u);
  assert.match(client, /"\/api\/evaluation\/autopsy"/u);
  assert.match(client, /\{ signal \}/u);
});

test("held-out confusion cells expose recorded outcomes and route errors to their evidence", async () => {
  const explorer = await readFile(explorerPath, "utf8");
  const selection = explorer.slice(explorer.indexOf("const selectConfusionCell"), explorer.indexOf("const localAutopsyLimit"));

  assert.match(explorer, /baseline\.cases\.filter\(\(item\) => item\.expected_class === selectedMatrixCell\.expectedClass/u);
  assert.match(explorer, /aria-label=\{`Actual \$\{classLabel\(expectedClass\)\}, predicted \$\{classLabel\(predictedClass\)\}: \$\{count\} recorded held-out sample/u);
  assert.match(explorer, /aria-pressed=\{isSelected\}/u);
  assert.match(explorer, /Actual \{classLabel\(selectedMatrixCell\.expectedClass\)\} → predicted/u);
  assert.match(explorer, /selectedCellCases\.map\(\(item\) =>/u);
  assert.match(explorer, /item\.expected_class !== item\.predicted_class/u);
  assert.match(selection, /baseline\?\.failures\.findIndex\(\(item\) => item\.sample_id === sampleId\)/u);
  assert.match(selection, /failureDetailsRef\.current\?\.focus\(\)/u);
  assert.doesNotMatch(selection, /runAutopsy|runLocalAutopsy|predict|inference/u);
  assert.match(explorer, /ref=\{failureDetailsRef\} tabIndex=\{-1\}/u);
  assert.match(explorer, /failure\.features\.map/u);
  assert.match(explorer, /failure\.probabilities\.map/u);
  assert.match(explorer, /failure\.neighbors\.map/u);
});

test("candidate confusion cells stay aggregate-only and baseline case selection stays explicit", async () => {
  const explorer = await readFile(explorerPath, "utf8");
  const matrix = explorer.slice(explorer.indexOf("<h3 className=\"font-medium mb-2\">{candidate ? \"Candidate confusion matrix\""), explorer.indexOf("{failure ? <div ref={failureDetailsRef}"));

  assert.match(matrix, /Candidate cells show aggregate counts only/u);
  assert.match(matrix, /candidate\s*\?\s*count/u);
  assert.match(matrix, /: <button/u);
  assert.match(matrix, /selectRecordedError\(item\.sample_id, item\.expected_class, item\.predicted_class\)/u);
  assert.match(matrix, /baseline\?\.failures\.some/u);
  assert.match(matrix, /outside the bounded failure response/u);
});
