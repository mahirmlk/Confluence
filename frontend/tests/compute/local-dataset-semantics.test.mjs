import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

const projectRoot = fileURLToPath(new URL("../../", import.meta.url));
const capabilitySource = fs.readFileSync(`${projectRoot}/../packages/compute-core/src/local-dataset-capabilities.ts`, "utf8");
const workerSource = fs.readFileSync(`${projectRoot}/public/workers/ml-core.worker.js`, "utf8");
const panelSource = fs.readFileSync(`${projectRoot}/src/components/controls/AlgorithmPanel.tsx`, "utf8");
const helpSource = fs.readFileSync(`${projectRoot}/src/components/controls/HelpPanel.tsx`, "utf8");
const workspaceSource = ["ExperimentView", "LabShell", "CompareView", "NotebookView", "SetupFolder", "LabSession"]
  .map((name) => fs.readFileSync(`${projectRoot}/src/components/lab/${name}.tsx`, "utf8"))
  .join("\n");
const heatmapSource = fs.readFileSync(`${projectRoot}/src/components/canvas/HeatmapCanvas.tsx`, "utf8");
const calibrationPanelSource = fs.readFileSync(`${projectRoot}/src/components/metrics/LocalCalibrationPanel.tsx`, "utf8");
const fairnessPanelSource = fs.readFileSync(`${projectRoot}/src/components/metrics/LocalFairnessPanel.tsx`, "utf8");
const robustnessPanelSource = fs.readFileSync(`${projectRoot}/src/components/metrics/LocalRobustnessPanel.tsx`, "utf8");
const permutationPanelSource = fs.readFileSync(`${projectRoot}/src/components/metrics/PermutationImportancePanel.tsx`, "utf8");

test("local synthetic classification documents dataset-specific perturbation semantics", () => {
  for (const fixture of ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]) {
    assert.match(capabilitySource, new RegExp(`["']?${fixture}["']?:\\s*\\{[\\s\\S]*?generatorParameter:`, "u"));
  }
  assert.match(capabilitySource, /within-quadrant Gaussian variance, not its standard deviation/u);
  assert.match(capabilitySource, /after labels are assigned/u);
  assert.match(capabilitySource, /after cell labels are assigned/u);
  assert.match(panelSource, /isLocalSyntheticClassificationDataset\(datasetName\)/u);
  assert.match(panelSource, /localDatasetCapability\.generatorParameter/u);
  assert.match(helpSource, /Other fixtures use the documented dataset-specific perturbation/u);
});

test("registered classification controls disclose unchanged rows and enforce dataset row bounds", () => {
  assert.match(panelSource, /registeredClassificationCapability\.rows/u);
  assert.match(panelSource, /Noise is fixed at zero/u);
  assert.match(panelSource, /registeredClassificationCapability\.featureNames\.join/u);
  assert.match(panelSource, /setNSamples\(registeredClassificationCapability\.rows\)/u);
});

test("local calibration presents the selected binary fixture and its actual noise semantics", () => {
  assert.match(workspaceSource, /isLocalBinarySyntheticClassificationDataset\(guestRunConfig\.dataset_name\)/u);
  assert.match(workspaceSource, /seeded \$\{guestRunConfig\.dataset_name\} fixture · noise \$\{guestRunConfig\.noise\}/u);
  assert.match(calibrationPanelSource, /of \{inputDescription\}/u);
});

test("local subgroup and shift diagnostics identify their exact selected inputs", () => {
  assert.match(workspaceSource, /LocalFairnessPanel inputDescription=\{guestRunConfig\.dataset_name === "uploaded-csv"/u);
  assert.match(workspaceSource, /LocalRobustnessPanel inputDescription=\{guestRunConfig\.dataset_name === "uploaded-csv"/u);
  assert.match(workspaceSource, /standardizedFeatureShift=\{guestRunConfig\.dataset_name === "uploaded-csv"\}/u);
  assert.match(workspaceSource, /activePanel === "calibration"[\s\S]*guestRunConfig\.dataset_name !== "uploaded-csv" && !isLocalBinarySyntheticClassificationDataset/u);
  assert.match(workspaceSource, /activePanel === "fairness"[\s\S]*guestRunConfig\.dataset_name !== "uploaded-csv" && !isLocalBinarySyntheticClassificationDataset/u);
  assert.match(fairnessPanelSource, /in \{inputDescription\}/u);
  assert.match(robustnessPanelSource, /holdout from \{inputDescription\}/u);
  assert.match(workspaceSource, /fixture · noise \$\{guestRunConfig\.noise\} \(\$\{localBuiltin2dDatasetCapability/u);
  assert.match(robustnessPanelSource, /training standard deviations/u);
  assert.match(robustnessPanelSource, /Mapped CSV rows stay in this browser and are not sent to a server/u);
  assert.match(workerSource, /operation === "uploaded-fairness"/u);
  assert.match(workerSource, /held_out_group_diagnostics\([\s\S]*group_feature_index=request\["group_feature_index"\]/u);
  assert.match(workerSource, /operation === "uploaded-robustness"/u);
  assert.match(workerSource, /standardized_shift=True/u);
  assert.match(robustnessPanelSource, /Inspect source row IDs used for each measured score/u);
});

test("permutation importance identifies the exact mapped CSV or seeded synthetic input", () => {
  assert.match(workspaceSource, /PermutationImportancePanel inputDescription=\{guestRunConfig\.dataset_name === "uploaded-csv"/u);
  assert.match(workspaceSource, /Mapped CSV \$\{guestRunConfig\.source_sha256\.slice\(0, 12\)\}/u);
  assert.match(permutationPanelSource, /Inputs: \{inputDescription\}/u);
  assert.doesNotMatch(permutationPanelSource, /Inputs are the current seeded synthetic blobs configuration/u);
});

test("local calibration uses and identifies mapped CSV rows when the displayed run is uploaded", () => {
  assert.match(workspaceSource, /operation: "uploaded-calibration"/u);
  assert.match(workspaceSource, /supportsLocalUploadedCalibration\(/u);
  assert.match(workspaceSource, /LocalCalibrationPanel inputDescription=\{guestRunConfig\.dataset_name === "uploaded-csv"/u);
  assert.match(workerSource, /operation === "uploaded-calibration"/u);
  assert.match(workerSource, /Pipeline\(\[\("scale", StandardScaler\(\)\), \("classifier",/u);
});

test("classification canvas retains authored class names for its legend", () => {
  assert.match(workspaceSource, /class_names\?: string\[\]/u);
  assert.match(workspaceSource, /viz_metadata\?\.class_names/u);
  assert.match(heatmapSource, /vizMetadata\?\.class_names/u);
  assert.match(workspaceSource, /ariaLabel=\{classificationHeatmapAriaLabel\(result, algorithm, dataSource ===/u);
  assert.match(workspaceSource, /Background color shows the estimated probability/u);
  assert.match(workspaceSource, /Background regions show predicted classes/u);
});
