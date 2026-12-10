import assert from "node:assert/strict";
import test from "node:test";
import {
  WorkspaceExperimentDeleteResultSchema,
  WorkspaceExperimentListSchema,
  WorkspaceExperimentUpsertResultSchema,
  WorkspaceExperimentUpsertSchema,
} from "../src/workspace.js";

const projectId = "50c711f8-e3f7-4c6a-a4b0-d0a90f59b419";
const experimentId = "d73cb2f2-46bf-4af4-8f21-a26a3c778e01";
const sample = {
  schema_version: 1,
  project_id: projectId,
  module_id: "classical-ml-workspace",
  title: "  Baseline  ",
  notes: "A local-first experiment.",
  tags: ["baseline", "fraud lesson"],
  baseline_run_id: null,
  parent_experiment_id: null,
  created_at: "2026-12-10T12:00:00.000Z",
  updated_at: "2026-12-10T12:01:00.000Z",
  expected_revision: null,
};

test("experiment metadata contract normalizes bounded text and supports optimistic create", () => {
  const parsed = WorkspaceExperimentUpsertSchema.parse(sample);
  assert.equal(parsed.title, "Baseline");
  assert.deepEqual(parsed.tags, ["baseline", "fraud lesson"]);
  assert.equal(parsed.expected_revision, null);
});

test("experiment metadata rejects unknown fields, invalid references and stale time ordering", () => {
  assert.equal(WorkspaceExperimentUpsertSchema.safeParse({ ...sample, raw_run: { output: "must stay local" } }).success, false);
  assert.equal(WorkspaceExperimentUpsertSchema.safeParse({ ...sample, baseline_run_id: "bad-id" }).success, false);
  assert.equal(WorkspaceExperimentUpsertSchema.safeParse({ ...sample, module_id: "unregistered-module" }).success, false);
  assert.equal(WorkspaceExperimentUpsertSchema.safeParse({ ...sample, updated_at: "2026-12-10T11:59:00.000Z" }).success, false);
  assert.equal(WorkspaceExperimentUpsertSchema.safeParse({ ...sample, notes: "x".repeat(2001) }).success, false);
  assert.equal(WorkspaceExperimentUpsertSchema.safeParse({ ...sample, tags: ["same", "SAME"] }).success, false);
});

test("experiment list and tombstone results require revisioned, metadata-only records", () => {
  const experiment = {
    schema_version: 1 as const,
    id: experimentId,
    project_id: projectId,
    module_id: "classical-ml-workspace",
    title: "Baseline",
    notes: "A local-first experiment.",
    tags: ["baseline"],
    baseline_run_id: null,
    parent_experiment_id: null,
    created_at: "2026-12-10T12:00:00.000Z",
    updated_at: "2026-12-10T12:01:00.000Z",
    revision: 1,
    deleted_at: null,
  };
  assert.equal(WorkspaceExperimentUpsertResultSchema.safeParse({ experiment }).success, true);
  assert.equal(WorkspaceExperimentListSchema.safeParse({ experiments: [experiment], nextCursor: null }).success, true);
  assert.equal(WorkspaceExperimentDeleteResultSchema.safeParse({ deleted: true, revision: 2, deleted_at: "2026-12-10T12:02:00.000Z" }).success, true);
  assert.equal(WorkspaceExperimentUpsertResultSchema.safeParse({ experiment: { ...experiment, raw_payload: "private" } }).success, false);
});
