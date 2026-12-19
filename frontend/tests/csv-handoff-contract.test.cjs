const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const read = (file) => fs.readFileSync(path.join(__dirname, file), "utf8");
const handoff = read("../../packages/datasets-core/src/csv-handoff.ts");
const studio = read("../src/app/datasets/studio.tsx");
const uploadPanel = read("../src/components/controls/UploadPanel.tsx");
const inlineEditor = read("../src/components/controls/InlineDataEditor.tsx");
const app = (read("../src/components/lab/ExperimentView.tsx") + read("../src/components/lab/LabShell.tsx") + read("../src/components/lab/CompareView.tsx") + read("../src/components/lab/NotebookView.tsx") + read("../src/components/lab/SetupFolder.tsx") + read("../src/components/lab/LabSession.tsx"));
const mlWorker = read("../public/workers/ml-core.worker.js");
const mlValidator = read("../public/workers/classical-ml-workspace-validator.js");
const pipelineLab = read("../src/app/labs/pipelines/PipelineLab.tsx");
const pipelineNotebook = read("../../packages/compute-core/src/pipeline-notebook-export.ts");

test("CSV handoff is a bounded, expiring, one-time same-origin IndexedDB transfer", () => {
  assert.match(handoff, /confluence-local-csv-handoff/);
  assert.match(handoff, /ACCEPTED_EXTENSIONS = new Set\(\["csv", "tsv", "txt", "json"\]\)/);
  assert.match(handoff, /10 \* 1024 \* 1024/);
  assert.match(handoff, /15 \* 60 \* 1000/);
  assert.match(handoff, /transaction\.objectStore\(STORE_NAME\)\.put/);
  assert.match(handoff, /saveCsvHandoff\(file: File, targetName: string, featureNames: string\[\]\)/);
  assert.match(handoff, /featureNames\.length < 2 \|\| featureNames\.length > 10/);
  assert.match(handoff, /new Set\(featureNames\)\.size !== featureNames\.length/);
  assert.match(handoff, /featureNames: \[\.\.\.featureNames\]/);
  assert.match(handoff, /store\.delete\(HANDOFF_KEY\)/);
  assert.match(handoff, /export async function clearCsvHandoff\(\)/);
  assert.match(handoff, /Number\.isFinite\(record\.expiresAt\)/);
  assert.match(handoff, /record\.expiresAt < Date\.now\(\)/);
  assert.match(handoff, /record\.featureNames\.length < 2 \|\| record\.featureNames\.length > 10/);
  assert.match(handoff, /featureNames: \[\.\.\.record\.featureNames\]/);
  assert.doesNotMatch(handoff, /fetch\(|axios\.|navigator\.sendBeacon/);
});

test("the ML upload panel reuses the handoff file and keeps an authored target selection", () => {
  assert.match(uploadPanel, /initialHandoff\?: \{ file: File; targetName: string; featureNames: string\[\] \}/);
  assert.match(uploadPanel, /readLocally\(initialHandoff\.file, initialHandoff\.targetName, initialHandoff\.featureNames\)/);
  assert.match(uploadPanel, /validHandoffMapping/);
  assert.match(uploadPanel, /preferredFeatures\.every\(\(name\) => numeric\.includes\(name\) && name !== preferredTarget\)/);
  assert.match(uploadPanel, /if \(!value\.trim\(\)\) return null/);
  assert.match(uploadPanel, /preferredTarget && event\.data\.parsed\.columns\.includes\(preferredTarget\)/);
  assert.match(uploadPanel, /onStartRead\?\.\(\)/);
});

test("pasted CSV is strictly parsed and handed to the existing local column-mapping path", () => {
  assert.match(inlineEditor, /parseCsvText\(text, INLINE_CSV_LIMITS\)/);
  assert.match(inlineEditor, /maxRows: 10000, maxColumns: 50/);
  assert.match(inlineEditor, /MAX_INLINE_BYTES = 10 \* 1024 \* 1024/);
  assert.doesNotMatch(inlineEditor, /const label = Number\(row\[target\.index\]|Number\.isInteger\(label\)/);
  assert.match(inlineEditor, /onLocalHandoff\(new File\(\[csvText\], "pasted-dataset\.csv"/);
  assert.match(inlineEditor, /Use locally in workspace/);
  assert.doesNotMatch(inlineEditor, /Send numeric data to legacy server API|axios|API_URL/);
  assert.doesNotMatch(inlineEditor, /split\(\/[,\\t]/);
  assert.match(app, /const handleInlineCsvHandoff = useCallback\([\s\S]*?setCsvHandoff\(\{ file, targetName, featureNames \}\);[\s\S]*?setDataSource\("upload"\)/);
  assert.match(app, /<InlineDataEditor onLocalHandoff=\{handleInlineCsvHandoff\}/);
  assert.doesNotMatch(app, /Send custom points to legacy server API/);
  assert.match(app, /Local classification fits the plotted points in this browser/);
});

test("the app consumes local handoffs only in the upload workspace", () => {
  assert.match(app, /const \[localFirstMode, setLocalFirstMode\] = useState\(true\)/);
  assert.match(app, /const \[localFirstArmed, setLocalFirstArmed\] = useState\(false\)/);
  assert.match(app, /Local-first mode is selected\. Choose Run locally to download the pinned runtime and start computation/);
  assert.match(app, /const startLocalFirstRun = useCallback\(\(\) => \{\s+setLocalFirstMode\(true\);\s+setLocalFirstArmed\(true\);/);
  assert.match(app, /if \(localFirstMode && !localFirstArmed\)[\s\S]*?if \(localFirstMode\) \{[\s\S]*?setTimeout\(\(\) => \{ runLocalForCurrentConfig\(\); \}, 300\)/);
  assert.match(app, /consumeCsvHandoff\(\)/);
  assert.match(app, /route\.searchParams\.has\("localCsvHandoff"\)/);
  assert.match(app, /store\.setFamily\("classification"\)/);
  assert.match(app, /setDataSource\("upload"\)/);
  assert.match(app, /onStartRead=\{handleCsvHandoffReadStart\}/);
  assert.match(app, /initialHandoff=\{csvHandoff\}/);
  assert.match(app, /clearUploadedCsv\(false\)/);
});

test("Dataset Studio offers a bounded pipeline handoff that reuses the one-time local CSV contract", () => {
  assert.match(studio, /pipelineMappingLimitReason/u);
  assert.match(studio, /mappingProfile\.completeRows < 10 \|\| mappingProfile\.completeRows > 1000/u,
    "basic local visualization keeps its independent complete-row limit");
  assert.match(studio, /mappingProfile\.pipelineEligibleRows < 120 \|\| mappingProfile\.pipelineEligibleRows > 1000/u);
  assert.match(studio, /mappingProfile\.pipelineClassNames\.length !== 2/u);
  assert.match(studio, /\/labs\/pipelines\?pipelineCsvHandoff=1/u);
  assert.match(pipelineLab, /consumeCsvHandoff\(\)/u);
  assert.match(pipelineLab, /file_type: extension as "csv" \| "tsv" \| "txt" \| "json"/u);
  assert.match(pipelineLab, /pipelineCsvHandoff/u);
  assert.match(pipelineLab, /csv-profile\.worker\.ts/u);
  assert.match(pipelineLab, /operation: "uploaded-pipeline"/u);
  assert.match(pipelineLab, /source_sha256: mappedCsv\.source_sha256/u);
  assert.match(pipelineLab, /source_format: mappedCsv\.source_format/u);
  assert.match(pipelineLab, /source_format: result\.dataset\.source_format/u);
  assert.match(pipelineLab, /row_ids: mappedCsv\.row_ids/u);
  assert.match(pipelineLab, /blank feature cells retained for training-only median imputation/u);
  assert.match(pipelineLab, /excluded_blank_target_count/u);
  assert.match(pipelineLab, /excluded_invalid_feature_row_count/u);
  assert.match(pipelineLab, /missing_feature_cell_count/u);
  assert.match(pipelineNotebook, /Path\(input\("Path to the original tabular file: "\)\.strip\(\)\)\.expanduser\(\)/u);
  assert.match(pipelineNotebook, /E\["source_format"\] == "json"/u);
  assert.match(pipelineNotebook, /E\["source_format"\] == "tsv"/u);
  assert.match(pipelineNotebook, /E\["source_format"\] == "txt"/u);
  assert.match(pipelineNotebook, /reject_duplicate_json_keys/u);
  assert.match(pipelineNotebook, /headers = \[name\.strip\(\) for name in original_headers\][\s\S]*?set\(obj\) != set\(original_headers\)/u);  assert.match(pipelineNotebook, /actual_sha256 != E\["source_sha256"\]:/u);
  assert.match(pipelineNotebook, /needed = \[\*E\["feature_names"\], E\["target_name"\]\]/u);
  assert.match(pipelineNotebook, /len\(X_rows\) != E\["included_row_count"\]:/u);
  assert.match(pipelineNotebook, /allow_missing_features = "missing_feature_cell_count" in E/u);
  assert.match(pipelineNotebook, /if not valid_numeric_row:[\s\S]*?if label not in E\["class_names"\]:/u);
  assert.match(pipelineNotebook, /missing_feature_cells != E\["missing_feature_cell_count"\]/u);
  assert.match(pipelineNotebook, /SimpleImputer retains and fills them with 0/u);
  assert.match(pipelineNotebook, /actual_holdout_ids != expected_holdout_ids/u);
  assert.match(pipelineNotebook, /Nothing in this notebook is run by Confluence\./u);
  assert.match(pipelineLab, /No server endpoint or credentials are included\./u);
  assert.match(mlWorker, /run_mapped_csv_pipeline_experiment/u);
  assert.match(mlWorker, /source_sha256=request\["source_sha256"\]/u);
  assert.match(mlWorker, /if \(request\.operation === "uploaded-pipeline"\)[\s\S]*?run_mapped_csv_pipeline_experiment/u);
});

test("mapped CSV computation requires an explicit local start, stays cancellable, and never falls through to the server run API", () => {
  assert.match(app, /const \[localCsvMode, setLocalCsvMode\] = useState\(false\)/);
  assert.match(app, /if \(dataSource === "upload" && localCsvInput\) \{\s+if \(!localCsvMode\)[\s\S]*?Choose Run locally to start the worker; no computation or runtime download has started/u);
  assert.match(app, /const runLocalCsvPreview = useCallback\(async \(\) =>/);
  assert.match(app, /operation: "uploaded-classification"[\s\S]*?runCataloguedLocal<PredictionResponse>/u);
  assert.match(app, /Starting the local CSV worker…[\s\S]*?cancelLocalRequest\(localRequestRef\.current\)/u);
  assert.match(app, /const startLocalCsvRun = useCallback\(\(\) =>[\s\S]*?void runLocalCsvPreview\(\)/u);
  assert.match(app, /localCsvInput \? localCsvRunEligible \? startLocalCsvRun : undefined/u);
  assert.doesNotMatch(app, /sent to the server run API|values were not sent to the server/u);
  assert.match(app, /Mapped CSV values are ready and remain in this browser/u);
  assert.match(app, /localCsvInput \? runLocalCsvPreview : runLocalForCurrentConfig/);
  assert.match(app, /runLocalCsvPreview\(\)/);
});

test("drawn points reuse the bounded Python classifier worker and keep the API handoff explicit", () => {
  assert.match(app, /const handleCustomPointsChange = useCallback\(\(points: CustomPoint\[\]\) => \{[\s\S]*?resultGenerationRef\.current\+\+;[\s\S]*?cancelLocalRequest\(localRequestRef\.current\);[\s\S]*?cancelLocalRequest\(analysisRequestRef\.current\);[\s\S]*?setCustomDatasetId\(null\);[\s\S]*?setResult\(null\)/);
  assert.match(app, /const runLocalCustomPointsPreview = useCallback\(async \(\) =>/);
  assert.match(app, /operation: "uploaded-classification"[\s\S]*?X: points, y: labels, feature_names: \["Feature 1", "Feature 2"\]/);
  assert.match(app, /class_names: \["Blue class", "Red class"\]/);
  assert.match(app, /localCustomPointsLimitReason\(/);
  assert.match(app, /if \(dataSource === "custom"\) \{[\s\S]*?if \(!localFirstArmed\)[\s\S]*?no API request or runtime download has started/);
  assert.match(app, /Local classifier used all \$\{points\.length\} plotted points\. Point coordinates stayed in this browser\./);
  assert.match(app, /\(dataSource === "upload" && localCsvInput\) \|\| dataSource === "custom"/);
  assert.match(app, /Point explanations are unavailable for the custom point editor because the local worker does not retain its fitted estimator/);
  assert.match(app, /if \(hasMappedLocalCsv \|\| dataSource === "custom"\) setActivePanel\("decision"\)/);
  assert.match(app, /No point query was sent to the server/);
  assert.doesNotMatch(app, /Send custom points to legacy server API/);
  assert.match(mlWorker, /importScripts\("\/workers\/classical-ml-workspace-validator\.js"\)/);
  assert.match(mlWorker, /const request = validate\(rawRequest\);\s+const pyodide = await getRuntime\(requestId\)/,
    "the shared validator must accept or reject uploaded requests before Pyodide starts");
  assert.match(mlWorker, /if \(request\.operation === "uploaded-classification"\)[\s\S]*?run_uploaded_classification_visualization/);
  assert.match(mlValidator, /if \(operation === "uploaded-classification"\)[\s\S]*?request\.X\.length < 10[\s\S]*?request\.X\.length > MAX_SAMPLES[\s\S]*?request\.feature_names\.length !== request\.X\[0\]\.length/);
  assert.match(mlValidator, /Mapped local input must contain 10 to 1,000 complete rows and 2 to 10 finite numeric features\./);
});

test("replacing or clearing the Dataset Studio file deletes a pending handoff", () => {
  assert.match(studio, /void clearCsvHandoff\(\)/g);
  assert.match(studio, /pending local handoff could not be removed/);
});
