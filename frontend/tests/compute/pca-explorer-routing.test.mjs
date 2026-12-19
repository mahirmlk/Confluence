import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const [component, worker, engine, core, runtimeCache, app] = await Promise.all([
  readFile(new URL("../../src/components/tools/PCAExplorer.tsx", import.meta.url), "utf8"),
  readFile(new URL("../../public/workers/ml-core.worker.js", import.meta.url), "utf8"),
  readFile(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8"),
  readFile(new URL("../../../packages/ml-core/src/confluence_ml/algorithms/pca_explorer.py", import.meta.url), "utf8"),
  readFile(new URL("../../public/runtime-cache-sw.js", import.meta.url), "utf8"),
  (async () => { const parts = await Promise.all([readFile(new URL("../../src/components/lab/ExperimentView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/LabShell.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/CompareView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/NotebookView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/SetupFolder.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/LabSession.tsx", import.meta.url), "utf8")]); return parts.join(""); })(),
]);

test("PCA Explorer uses a catalogued local command and retains the server route", () => {
  assert.match(component, /mode, setMode = useState<"local" \| "server">\("local"\)/u);
  assert.match(component, /operation: "pca-explore"/u);
  assert.match(component, /pcaExplore\(\{ dataset_name/u);
  assert.match(component, /cancelLocal\(activeRunRef\.current\)/u);
  assert.match(component, /Local input: \{capability\.source\}/u);
  assert.match(component, /provenance\.pyodide_version/u);
  assert.match(component, /Browser computation is the default/u);
  assert.match(component, /local failures never switch paths automatically/u);
  assert.match(component, /if \(mode === "local"\)[\s\S]*?\} else \{\s*const data = await pcaExplore/u);
  assert.match(app, /<PCAExplorer[\s\S]*runLocal=\{runCataloguedLocal\}/u);
});

test("the fixed Worker command bounds inputs and calls the shared unscaled PCA implementation", () => {
  assert.match(engine, /"pca-explore"/u);
  assert.match(worker, /operation === "pca-explore"/u);
  assert.match(worker, /request\.n_samples > 1000/u);
  assert.match(worker, /from confluence_ml\.algorithms\.pca_explorer import explore_pca/u);
  assert.match(worker, /explore_pca\(X, y, builtin_feature_names/u);
  assert.match(core, /model = PCA\(\)/u);
  assert.match(core, /model\.fit_transform\(values\)/u);
  assert.match(runtimeCache, /core-0\.1\.46/u);
});
