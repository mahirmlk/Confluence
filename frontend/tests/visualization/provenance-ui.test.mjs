import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = (readFileSync(new URL("../../src/components/lab/ExperimentView.tsx", import.meta.url), "utf8") + readFileSync(new URL("../../src/components/lab/LabShell.tsx", import.meta.url), "utf8") + readFileSync(new URL("../../src/components/lab/CompareView.tsx", import.meta.url), "utf8") + readFileSync(new URL("../../src/components/lab/NotebookView.tsx", import.meta.url), "utf8") + readFileSync(new URL("../../src/components/lab/SetupFolder.tsx", import.meta.url), "utf8") + readFileSync(new URL("../../src/components/lab/LabSession.tsx", import.meta.url), "utf8"));

test("the workspace keeps API, live local, and saved replay provenance distinct", () => {
  assert.match(source, /mode: "api-result"/);
  assert.match(source, /mode: "local-computation"/);
  assert.match(source, /mode: "saved-replay"/);
  assert.match(source, /saved local replay · computation was not rerun/);
});

test("every currently supported local preview records its worker provenance", () => {
  for (const algorithm of ["logistic-regression", "gaussian-nb", "knn", "decision-tree", "random-forest"]) {
    assert.match(source, new RegExp(`makeLocalResultProvenance\\("${algorithm}"`));
  }
  assert.match(source, /makeLocalResultProvenance\(algorithm, clusteringRequest\.hyperparameters/u);
});

test("saved replay evidence includes the saved run time and replay time", () => {
  assert.match(source, /createdAt: run\.created_at/);
  assert.match(source, /runId: run\.id/);
  assert.match(source, /Saved at:/);
  assert.match(source, /Replayed by this browser at:/);
});
