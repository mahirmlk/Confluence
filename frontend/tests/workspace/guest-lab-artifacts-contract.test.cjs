const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const read = (file) => fs.readFileSync(path.join(__dirname, "../../src", file), "utf8");
const workspace = read("../../packages/storage-core/src/guest-runs.ts");
const contract = read("../../packages/compute-core/src/lab-artifact-contract.ts");
const syncOutboxStart = workspace.indexOf("export interface GuestSyncOutboxEntry");
const syncOutboxEnd = workspace.indexOf("export function createGuestSyncOutboxEntry", syncOutboxStart);
const syncOutboxContract = workspace.slice(syncOutboxStart, syncOutboxEnd);
const queueSyncStart = workspace.indexOf("export async function queueGuestSync");
const queueSyncEnd = workspace.indexOf("export async function removeGuestSyncOutbox", queueSyncStart);
const queueSync = workspace.slice(queueSyncStart, queueSyncEnd);
const library = read("components/workspace/GuestLabArtifactLibrary.tsx");
const saveButton = read("components/workspace/SaveGuestLabArtifactButton.tsx");
const pipelineNotebook = read("../../packages/compute-core/src/pipeline-notebook-export.ts");
const autopsy = read("components/training/WrongPredictionExplorer.tsx");
const autopsyArtifact = read("../../packages/compute-core/src/model-autopsy-artifact.ts");

test("local lab artifacts stay bounded, project-scoped, immutable, and outside cloud sync", () => {
  assert.match(workspace, /GUEST_LAB_ARTIFACT_LIMIT = 25/u);
  assert.match(workspace, /GUEST_LAB_ARTIFACT_BYTES_LIMIT = GUEST_RUN_BYTES_LIMIT/u);
  assert.match(workspace, /estimateGuestWorkspaceBytes\(runs, annotations, lineage, drafts, experiments, labArtifacts\)/u);
  assert.match(workspace, /LAB_ARTIFACT_STORE_NAME = "lab_artifacts"/u);
  assert.match(workspace, /artifactStore\.add\(record\)/u);
  assert.match(workspace, /record\.byte_length > GUEST_LAB_ARTIFACT_BYTES_LIMIT/u);
  assert.match(workspace, /used \+ record\.byte_length > GUEST_WORKSPACE_BYTES_LIMIT/u);
  assert.match(workspace, /for \(const artifact of artifacts\)[\s\S]*?artifact\.project_id === projectId[\s\S]*?delete\(artifact\.id\)/u);
  assert.match(workspace, /export async function clearGuestRuns[\s\S]*?tx\.objectStore\(LAB_ARTIFACT_STORE_NAME\)\.clear\(\)/u);
  assert.match(syncOutboxContract, /run_ids: string\[\]/u);
  assert.doesNotMatch(syncOutboxContract, /artifact|envelope/u,
    "the explicitly uploaded outbox records run IDs and excludes local lab-artifact payloads");
  assert.match(queueSync, /outboxStore\.put\(entry\)/u);
  assert.doesNotMatch(queueSync, /LAB_ARTIFACT_STORE_NAME/u);
});

test("import validates digest and module semantics before read-only replay", () => {
  assert.match(contract, /unwrapRunArtifactEnvelope\(value\)/u);
  for (const moduleId of ["generative-diffusion", "reinforcement-learning", "agent-workflow", "agent-evaluation", "neural-network", "pipeline-engineering"]) {
    assert.ok(contract.includes(`"${moduleId}"`), `semantic validator covers ${moduleId}`);
  }
  assert.match(library, /file\.size > IMPORT_BYTES_LIMIT/u);
  assert.match(library, /IMPORT_BYTES_LIMIT = GUEST_LAB_ARTIFACT_BYTES_LIMIT/u);
  assert.match(library, /replay as recorded results without recomputation/u);
  assert.match(library, /it is never executed/iu);
  assert.match(library, /compareGuestLabRunArtifacts\(baseline\.envelope, candidate\.envelope\)/u);
  assert.match(library, /Comparison unavailable: /u);
  assert.match(library, /function formatComparisonValue\(value: number \| null, unit: string\)/u);
  assert.match(library, /unit === "pixels" \|\| unit === "documents" \|\| unit === "rows"/u);
  assert.match(library, /Baseline \{formatComparisonValue\(metric\.baseline, metric\.unit\)\} \{metric\.unit\}/u);
  assert.match(contract, /pipelineEvaluationCompatibilityKey\(beforeEvaluation\) !== pipelineEvaluationCompatibilityKey\(afterEvaluation\)/u);
  assert.match(contract, /[Mm]odel configuration is allowed to differ/u);
  assert.match(contract, /module_id === "model-autopsy"[\s\S]*?compareModelAutopsyArtifacts/u);
  assert.match(autopsy, /SaveGuestLabArtifactButton buildEnvelope=\{\(\) => createAutopsyArtifactEnvelope\(baseline/u);
  assert.match(autopsy, /Save local Autopsy evidence[\s\S]*?Raw held-out feature values and neighbor feature vectors are omitted/u);
  assert.match(autopsyArtifact, /right\.parentRunId !== baseline\.run_id/u);
  assert.match(autopsyArtifact, /not independently recomputed from source data/u);
});

test("supported artifact producers expose explicit local save controls", () => {
  for (const file of [
    "app/labs/generative/GenerativeDiffusionLab.tsx",
    "app/labs/reinforcement/page.tsx",
    "app/labs/neural/NeuralLab.tsx",
    "components/agents/AgentWorkflowLab.tsx",
    "components/agents/AgentEvaluationLab.tsx",
    "app/labs/pipelines/PipelineLab.tsx",
  ]) {
    assert.match(read(file), /SaveGuestLabArtifactButton/u, `${file} can save its versioned envelope locally`);
  }
  assert.match(saveButton, /saveGuestLabArtifact\(envelope, projectId, title\)/u);
  assert.match(saveButton, /No upload occurred/u);
});

test("mapped CSV pipeline notebook export is local, source-checked, and reproduces the recorded holdout", () => {
  assert.match(library, /artifact\.module_id === "pipeline-engineering"[\s\S]*?downloadPipelineArtifactNotebook\(artifact\.envelope\)/u);
  assert.match(pipelineNotebook, /Path\(input\("Path to the original tabular file:/u);
  assert.match(pipelineNotebook, /actual_sha256 != E\["source_sha256"\]/u);
  assert.match(pipelineNotebook, /def delimited_records\(delimiter\)/u);
  assert.match(pipelineNotebook, /E\["source_format"\] == "json"/u);
  assert.match(pipelineNotebook, /parse_int=lambda token: token/u);
  assert.match(pipelineNotebook, /E\["source_format"\] == "tsv"/u);
  assert.match(pipelineNotebook, /E\["source_format"\] == "txt"/u);
  assert.match(pipelineNotebook, /actual_holdout_ids != expected_holdout_ids/u);
  assert.match(pipelineNotebook, /test_size=len\(E\["cases"\]\)/u);
  assert.match(pipelineNotebook, /summary\.evaluated_cases !== evaluation\.cases\.length/u);
  assert.match(pipelineNotebook, /Metric deltas \(reproduced - recorded\)/u);
  assert.match(pipelineNotebook, /function trustedVersion\(value: unknown\)/u);
  assert.match(pipelineNotebook, /no command was generated from those values/u);
  assert.match(pipelineNotebook, /no uploaded feature rows/iu);
  assert.match(pipelineNotebook, /Nothing in this notebook is run by Confluence/u);
  assert.match(pipelineNotebook, /createPipelineArtifactNotebook/u);
  assert.match(pipelineNotebook, /application\/x-ipynb\+json/u);
  assert.match(pipelineNotebook, /scikit-learn version can produce small numerical differences/u);
});
