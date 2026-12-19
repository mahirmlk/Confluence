const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");

test("Comparison Mode runs each selected family through the catalogued local coordinator by default", () => {
  const component = read("src/components/comparison/ComparisonMode.tsx");
  const page = (read("src/components/lab/ExperimentView.tsx") + read("src/components/lab/LabShell.tsx") + read("src/components/lab/CompareView.tsx") + read("src/components/lab/NotebookView.tsx") + read("src/components/lab/SetupFolder.tsx") + read("src/components/lab/LabSession.tsx"));

  assert.match(component, /operation: "synthetic-classification"/u);
  assert.match(component, /operation: "regression"/u);
  assert.match(component, /operation: "clustering"/u);
  assert.match(component, /operation: "dim-reduction"/u);
  assert.match(component, /runLocalExperiment<ComparisonSlot\["result"\]>/u);
  assert.match(component, /createRunArtifactEnvelope/u);
  assert.match(component, /provenance: output\.artifactProvenance/u);
  assert.match(component, /Export run JSON/u);
  assert.match(component, /no fit ran/u);
  assert.doesNotMatch(component, /Use Server for All|predictClassification|predictRegression|predictClustering/u);
  assert.match(component, /cancelLocalExperiment\(slot\.runHandle/u);
  // Wiring moved with the §8 split: LabShell passes the coordinator into
  // CompareView, which renders ComparisonMode with the baseline props.
  assert.match(page, /<CompareView runLocalExperiment=\{runCataloguedLocal\} cancelLocalExperiment=\{cancelLocalRequest\} baselineAlgorithm=\{[^}]+\} baselineFamily=\{[^}]+\}/u);
  assert.match(page, /<ComparisonMode\s+runLocalExperiment=\{runLocalExperiment\}\s+cancelLocalExperiment=\{cancelLocalExperiment\}\s+baselineAlgorithm=\{baselineAlgorithm\}\s+baselineFamily=\{baselineFamily\}\s+\/>/u);
});
