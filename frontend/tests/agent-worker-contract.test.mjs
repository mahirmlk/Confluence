import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const worker = await readFile(new URL("../../packages/agent-core/src/agent.worker.ts", import.meta.url), "utf8");
const client = await readFile(new URL("../src/components/agents/AgentWorkflowLab.tsx", import.meta.url), "utf8");
const evaluationWorker = await readFile(new URL("../../packages/agent-core/src/evaluation.worker.ts", import.meta.url), "utf8");
const evaluationClient = await readFile(new URL("../src/components/agents/AgentEvaluationLab.tsx", import.meta.url), "utf8");

test("agent workflow worker emits correlated common lifecycle and honest deterministic provenance", () => {
  assert.match(worker, /EXPERIMENT_EVENT_SCHEMA_VERSION/u);
  assert.match(worker, /LOCAL_COMPUTE_PROTOCOL_VERSION/u);
  assert.match(worker, /run_id: message\.runId/u);
  assert.match(worker, /attempt_id: message\.attemptId/u);
  assert.match(worker, /request_id: message\.requestId/u);
  assert.match(worker, /type: "queued"/u);
  assert.match(worker, /type: "started"/u);
  assert.match(worker, /type: "result"/u);
  assert.match(worker, /algorithm: "agent-workflow"/u);
  assert.match(worker, /worker_elapsed_ms: Math\.ceil\(result\.durationMs\)/u);
  assert.doesNotMatch(worker, /seed:/u);
});

test("agent workflow UI routes through the sandbox engine and validates the saved trace", () => {
  assert.match(client, /new SandboxRunCoordinator/u);
  assert.match(client, /runner\.start<\{ workflow: unknown \}>\("agent-workflow"/u);
  assert.match(client, /isWorkflowResult\(workflow, run\.runId\)/u);
  assert.match(client, /provenance\.algorithm !== "agent-workflow"/u);
  assert.match(client, /coordinatorRef\.current\?\.cancel\(runId\)/u);
  assert.match(client, /createRunArtifactEnvelope/u);
  assert.match(client, /module_id: "agent-workflow"/u);
  assert.match(client, /payload: \{ config: \{ query: artifactContext\.query \}, result \}/u);
  assert.match(client, /Export checksummed trace JSON/u);
});

test("fixed Agent Evaluation worker and UI use the common lifecycle and validate case evidence", () => {
  assert.match(evaluationWorker, /EXPERIMENT_EVENT_SCHEMA_VERSION/u);
  assert.match(evaluationWorker, /LOCAL_COMPUTE_PROTOCOL_VERSION/u);
  assert.match(evaluationWorker, /run_id: message\.runId/u);
  assert.match(evaluationWorker, /attempt_id: message\.attemptId/u);
  assert.match(evaluationWorker, /algorithm: "agent-evaluation"/u);
  assert.match(evaluationWorker, /result: \{ evaluation: result \}/u);
  assert.doesNotMatch(evaluationWorker, /seed:/u);
  assert.match(evaluationClient, /new SandboxRunCoordinator/u);
  assert.match(evaluationClient, /runner\.start<\{ evaluation: unknown \}>\("agent-evaluation"/u);
  assert.match(evaluationClient, /isAgentEvaluationResult\(evaluation\)/u);
  assert.match(evaluationClient, /provenance\.algorithm !== "agent-evaluation"/u);
  assert.match(evaluationClient, /coordinatorRef\.current\?\.cancel\(runId\)/u);
  assert.match(evaluationClient, /workflowTemplate\[spanIndex\]/u);
  assert.match(evaluationClient, /createRunArtifactEnvelope/u);
  assert.match(evaluationClient, /module_id: "agent-evaluation"/u);
  assert.match(evaluationClient, /payload: \{ config: \{\}, result \}/u);
  assert.match(evaluationClient, /Export checksummed evaluation JSON/u);
});
