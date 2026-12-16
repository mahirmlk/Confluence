const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");

const here = __dirname;
const replayPath = join(here, "../../src/components/workspace/SavedModelAutopsyReplay.tsx");
const comparisonPath = join(here, "../../src/components/workspace/SavedModelAutopsyComparison.tsx");
const libraryPath = join(here, "../../src/components/workspace/GuestLabArtifactLibrary.tsx");

test("Model Autopsy replay renders bounded saved evidence without executing it", () => {
  const replay = readFileSync(replayPath, "utf8");
  assert.match(replay, /validateModelAutopsyArtifactPayload\(value\)/u);
  assert.match(replay, /Recorded Model Autopsy · no model inference ran/u);
  assert.match(replay, /Recorded held-out metrics/u);
  assert.match(replay, /confusion_matrix/u);
  assert.match(replay, /Full recorded holdout case ledger/u);
  assert.match(replay, /correct|misclassified/u);
  assert.match(replay, /Class probabilities unavailable/u);
  assert.match(replay, /Measured observations/u);
  assert.match(replay, /Hypotheses · possible explanations, not causal findings/u);
  assert.match(replay, /Proposed test · not run/u);
  assert.match(replay, /Raw feature values were omitted/u);
  assert.match(replay, /adaptModelAutopsyEvaluation\(payload, runId\)/u);
  assert.match(replay, /evaluated \{summary\.evaluated_cases\}\/\{summary\.total_cases\} · evaluation failures \{summary\.failed_cases\}/u);
  assert.match(replay, /Requested metrics/u);
  assert.match(replay, /undefined · \$\{value\.unavailable_reason/u);
  assert.match(replay, /legacy v1 artifact has no full holdout ledger/u);
  assert.doesNotMatch(replay, /PyodideRunCoordinator|\.post\(|\.runAutopsy\(/u);
});

test("only the Model Autopsy inspector uses its specialized recorded replay", () => {
  const library = readFileSync(libraryPath, "utf8");
  assert.match(library, /import \{ SavedModelAutopsyReplay \} from "\.\/SavedModelAutopsyReplay"/u);
  assert.match(library, /artifact\.module_id === "model-autopsy"\s*\? <SavedModelAutopsyReplay payload=\{artifact\.envelope\.payload\} runId=\{artifact\.envelope\.run_id\} \/>/u);
  assert.match(library, /summary derived from saved labels; no model inference/u);
  assert.match(library, /: <pre[\s\S]*JSON\.stringify\(artifact\.envelope\.payload, null, 2\)/u);
});

test("saved Autopsy comparisons use the shared evaluator and exact source holdout identities", () => {
  const comparison = readFileSync(comparisonPath, "utf8");
  const library = readFileSync(libraryPath, "utf8");

  assert.match(comparison, /adaptModelAutopsyEvaluation\(/u);
  assert.match(comparison, /compareModelAutopsyEvaluations\(/u);
  assert.match(comparison, /Same-suite Evaluation Studio metric deltas/u);
  assert.match(comparison, /comparison\.metrics\.map/u);
  assert.match(comparison, /Comparison unavailable: \{comparison\.reason \?\?/u);
  assert.match(comparison, /Compare ordered cases/u);
  assert.match(comparison, /Source holdout row ID/u);
  assert.match(comparison, /Baseline prediction/u);
  assert.match(comparison, /Candidate prediction/u);
  assert.match(comparison, /Outcome changed/u);
  assert.match(comparison, /aria-label="Saved Model Autopsy case comparison"/u);
  assert.doesNotMatch(comparison, /feature_names|\.features|PyodideRunCoordinator|\.post\(/u);
  assert.match(library, /comparison\.metrics\.map/u);
  assert.match(library, /bothModelAutopsy && baseline && candidate && <SavedModelAutopsyComparison/u);
  assert.match(library, /baseline=\{\{ envelope: baseline\.envelope, title: baseline\.title \}\}/u);
  assert.ok(library.indexOf("comparison.metrics.map") < library.indexOf("<SavedModelAutopsyComparison"), "preserve aggregate metrics before adding case-level details");
});
