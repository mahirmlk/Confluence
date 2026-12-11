import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("evaluation studio adapts saved autopsy artifacts through the shared suite contracts", async () => {
  const [page, studio] = await Promise.all([
    read("../../src/app/evals/page.tsx"),
    read("../../src/components/evals/EvaluationStudio.tsx"),
  ]);

  assert.match(page, /EvaluationStudio/u);
  assert.match(studio, /listGuestLabArtifacts/u);
  assert.match(studio, /adaptModelAutopsyEvaluation/u);
  assert.match(studio, /compareModelAutopsyEvaluations/u);
  assert.match(studio, /evaluateRegressionGate/u);
  assert.match(studio, /insufficient-data|Insufficient|insufficient/u);
  assert.doesNotMatch(studio, /fetch\(|XMLHttpRequest/u);
});
