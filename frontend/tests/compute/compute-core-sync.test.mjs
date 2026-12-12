import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
const FILES = [
  "fairness-metrics.ts",
  "robustness-metrics.ts",
  "local-result-cache.ts",
  "local-runtime-probe.ts",
  "runtime-asset-cache.ts",
  "dedicated-worker-events.ts",
  "local-classifier-capabilities.ts",
  "local-dataset-capabilities.ts",
  "pipeline-evaluation.ts",
  "lab-artifact-contract.ts",
  "specialized-lab-comparison.ts",
  "model-autopsy-artifact.ts",
  "model-autopsy-evaluation.ts",
  "local-first-routing.ts",
  "lab-route-capability.ts",
  "pipeline-notebook-export.ts",
  "local-ml.ts",
  "experiment-engine.ts",
  "javascript-run-coordinator.ts",
  "pyodide-run-coordinator.ts",
  "sandbox-run-coordinator.ts",
];
// [package-relative specifier, frontend-relative specifier] pairs the
// sync script translates on copy; parity hashes normalize both forms.
const SPECIFIER_PAIRS = [
  ["../../schemas/src/worker-contract.ts", "./worker-contract.ts"],
  ["../../schemas/src/run-artifact-envelope.ts", "./run-artifact-envelope.ts"],
  ["../../evaluation-core/src/evaluation-suite.ts", "./evaluation-suite.ts"],
  ["../../../frontend/src/lib/api/client", "../api/client"],
  ["../../forecast-core/src/baselines.mjs", "../forecast/baselines.mjs"],
  ["../../math-core/src/vector-core.mjs", "../math/vector-core.mjs"],
  ["../../math-core/src/matrix-core.mjs", "../math/matrix-core.mjs"],
  ["../../math-core/src/matrix-svd-core.mjs", "../math/matrix-svd-core.mjs"],
  ["../../math-core/src/info-theory-core.mjs", "../math/info-theory-core.mjs"],
  ["../../math-core/src/bayes-core.mjs", "../math/bayes-core.mjs"],
  ["../../math-core/src/chain-rule-core.mjs", "../math/chain-rule-core.mjs"],
  ["../../math-core/src/binomial-core.mjs", "../math/binomial-core.mjs"],
  ["../../math-core/src/derivatives-core.mjs", "../math/derivatives-core.mjs"],
  ["../../math-core/src/span-core.mjs", "../math/span-core.mjs"],
  ["../../math-core/src/sampling-core.mjs", "../math/sampling-core.mjs"],
  ["../../math-core/src/optimization-core.mjs", "../math/optimization-core.mjs"],
  ["../../math-core/src/multivariable-core.mjs", "../math/multivariable-core.mjs"],
  ["../../math-core/src/mutual-information-core.mjs", "../math/mutual-information-core.mjs"],
  ["../../llm-core/src/sampling.mjs", "../transformer/sampling.mjs"],
  ["../../llm-core/src/tokenizer-core.mjs", "../llm/tokenizer-core.mjs"],
  ["../../llm-core/src/tokenizer-experiment.mjs", "../llm/tokenizer-experiment.mjs"],
  ["../../llm-core/src/inference-efficiency.mjs", "../llm/inference-efficiency.mjs"],
  ["../../retrieval-core/src/experiment.mjs", "../retrieval/experiment.mjs"],
  ["../../vision-core/src/image-ops.ts", "../vision/image-ops.ts"],
  ["../../transformer-core/src/experiment.ts", "../transformer/experiment.ts"],
  ["../../module-registry/index.cjs", "./lab-registry.cjs"],
  ["../../schemas/src/run-artifact-envelope", "./run-artifact-envelope"],
  ["../../schemas/src/worker-contract", "./worker-contract"],
  ["../../rl-core/src/gridworld.ts", "../rl/gridworld.ts"],
  ["./experiment-engine.ts", "./experiment-engine"],
  ["./local-runtime-probe.ts", "./local-runtime-probe"],
  ["./local-ml.ts", "./local-ml"],
];
// local-ml's frontend form uses the "@/lib/api/client" alias while
// model-autopsy-artifact uses "../api/client"; canonicalize the alias
// to the package form before tokenizing pairs.
const normalize = (text) => SPECIFIER_PAIRS.reduce(
  (acc, [pkg, front], index) => acc.replaceAll(pkg, `SPEC${index}`).replaceAll(front, `SPEC${index}`),
  text.replace(/\r\n/gu, "\n").replaceAll("@/lib/api/client", "../../../frontend/src/lib/api/client"),
);
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("frontend compute copies match the compute-core package sources", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.resolve(here, "../../../packages/compute-core/src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/compute", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("frontend lifecycle hooks run all nine syncs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
    assert.match(pkg.scripts[hook], /sync-compute-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-schemas\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-learn-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-vision-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-generative-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-forecast-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-agent-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-retrieval-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-evaluation-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-classical-ml-workspace-validator\.cjs/u, hook);
  }
});
