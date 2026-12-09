import assert from "node:assert/strict";
import test from "node:test";
import { validateGuestLabRunArtifact } from "../../src/lib/compute/lab-artifact-contract.ts";
import { createRunArtifactEnvelope } from "../../src/lib/compute/run-artifact-envelope.ts";
import { runRetrievalArtifactExperiment, RETRIEVAL_EXPERIMENT_VERSION } from "../../src/lib/retrieval/experiment.mjs";
import { corpus } from "../../src/lib/retrieval/corpus.mjs";

const retrievalConfig = (overrides = {}) => ({
  contentVersion: RETRIEVAL_EXPERIMENT_VERSION,
  operation: "retrieve",
  queryId: "split-evidence",
  customQuery: "",
  chunkSize: 420,
  overlap: 64,
  topK: 5,
  topic: "all",
  k1: 1.2,
  b: 0.75,
  graphDepth: 2,
  contextBudget: 1200,
  manualChoices: {},
  selectedChunkId: null,
  ...overrides,
});

async function artifact(config = retrievalConfig(), runId = "retrieval-run-1", { placeholderResult = false } = {}) {
  const result = placeholderResult ? {} : runRetrievalArtifactExperiment(config);
  return createRunArtifactEnvelope({
    run_id: runId,
    module_id: "retrieval",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: { engine: "JavaScript Web Worker", algorithm: "retrieval" },
    config_field: "config",
    payload: { config, result },
  });
}

test("accepts deterministic retrieval, context assembly, and exact source offsets", async () => {
  const config = retrievalConfig();
  const saved = await validateGuestLabRunArtifact(await artifact(config));
  assert.deepEqual(saved.payload.result, runRetrievalArtifactExperiment(saved.payload.config));
  assert.ok(saved.payload.result.index.length > 0);
  assert.equal(saved.payload.result.contextA.budget, config.contextBudget);
  assert.equal(saved.payload.result.contextB.budget, config.contextBudget);
  assert.ok(saved.payload.result.evaluation.precisionAtK >= 0 && saved.payload.result.evaluation.precisionAtK <= 1);
  for (const chunk of saved.payload.result.index) {
    const source = corpus.find((document) => document.id === chunk.documentId);
    assert.ok(source);
    assert.equal(source.content.slice(chunk.start, chunk.end), chunk.text);
  }
});

test("recomputes manual evidence choices and rejects altered retrieval evidence", async () => {
  const defaultResult = runRetrievalArtifactExperiment(retrievalConfig());
  const candidateId = defaultResult.contextA.selected[0]?.id;
  assert.ok(candidateId);
  const config = retrievalConfig({ manualChoices: { [candidateId]: "include" }, selectedChunkId: defaultResult.search.results[0]?.chunk.id ?? null });
  const valid = await artifact(config);
  const saved = await validateGuestLabRunArtifact(valid);
  assert.equal(saved.payload.config.manualChoices[candidateId], "include");

  const altered = structuredClone(valid.payload.result);
  altered.search.results[0].score += 1;
  const forged = await createRunArtifactEnvelope({
    run_id: "retrieval-run-forged",
    module_id: "retrieval",
    execution_mode: "live-local",
    created_at: "2026-12-09T00:00:00.000Z",
    engine_id: "JavaScriptEngine",
    provenance: valid.provenance,
    config_field: "config",
    payload: { config, result: altered },
  });
  await assert.rejects(validateGuestLabRunArtifact(forged), /contract/u);
});

test("rejects stale versions, invalid bounds, and evidence IDs outside the current run", async () => {
  const invalid = [
    retrievalConfig({ contentVersion: "stale" }),
    retrievalConfig({ customQuery: "q".repeat(241), queryId: "custom" }),
    retrievalConfig({ chunkSize: 239 }),
    retrievalConfig({ contextBudget: 129 }),
    retrievalConfig({ manualChoices: { "not-a-current-candidate": "include" } }),
  ];
  for (const [index, config] of invalid.entries()) {
    const envelope = await artifact(config, `retrieval-invalid-${index}`, { placeholderResult: true });
    await assert.rejects(validateGuestLabRunArtifact(envelope), /contract/u);
  }
});
