const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const read = (file) => fs.readFileSync(path.join(__dirname, "../../src", file), "utf8");
const workspace = read("lib/workspace/guest-runs.ts");
const contract = read("lib/compute/lab-artifact-contract.ts");
const library = read("components/workspace/GuestLabArtifactLibrary.tsx");
const saveButton = read("components/workspace/SaveGuestLabArtifactButton.tsx");

test("local lab artifacts stay bounded, project-scoped, immutable, and outside cloud sync", () => {
  assert.match(workspace, /GUEST_LAB_ARTIFACT_LIMIT = 25/u);
  assert.match(workspace, /GUEST_LAB_ARTIFACT_BYTES_LIMIT = GUEST_RUN_BYTES_LIMIT/u);
  assert.match(workspace, /estimateGuestWorkspaceBytes\(runs, annotations, lineage, drafts, experiments, labArtifacts\)/u);
  assert.match(workspace, /LAB_ARTIFACT_STORE_NAME = "lab_artifacts"/u);
  assert.match(workspace, /artifactStore\.add\(record\)/u);
  assert.match(workspace, /record\.byte_length > GUEST_LAB_ARTIFACT_BYTES_LIMIT/u);
  assert.match(workspace, /used \+ record\.byte_length > GUEST_WORKSPACE_BYTES_LIMIT/u);
  assert.match(workspace, /for \(const artifact of artifacts\)[\s\S]*?artifact\.project_id === projectId[\s\S]*?delete\(artifact\.id\)/u);
  assert.match(workspace, /export async function clearGuestRuns[\s\S]*?LAB_ARTIFACT_STORE_NAME\)\.clear\(\)/u);
  assert.doesNotMatch(workspace, /SYNC_OUTBOX_STORE_NAME[^;]*LAB_ARTIFACT_STORE_NAME/u);
});

test("import validates digest and module semantics before read-only replay", () => {
  assert.match(contract, /unwrapRunArtifactEnvelope\(value\)/u);
  for (const moduleId of ["generative-diffusion", "reinforcement-learning", "agent-workflow", "agent-evaluation", "neural-network", "pipeline-engineering"]) {
    assert.ok(contract.includes(`"${moduleId}"`), `semantic validator covers ${moduleId}`);
  }
  assert.match(library, /file\.size > IMPORT_BYTES_LIMIT/u);
  assert.match(library, /IMPORT_BYTES_LIMIT = GUEST_LAB_ARTIFACT_BYTES_LIMIT/u);
  assert.match(library, /replay as recorded results without recomputation/u);
  assert.match(library, /it is never executed/u);
  assert.match(library, /compareGuestLabRunArtifacts\(baseline\.envelope, candidate\.envelope\)/u);
  assert.match(library, /Comparison unavailable: /u);
  assert.match(contract, /pipelineEvaluationCompatibilityKey(beforeEvaluation) !== pipelineEvaluationCompatibilityKey(afterEvaluation)/u);
  assert.match(contract, /[Mm]odel configuration is allowed to differ/u);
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
