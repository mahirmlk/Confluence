import assert from "node:assert/strict";
import test from "node:test";
import { outputVocabulary, runTinyTransformer } from "../../src/lib/transformer/tiny-transformer.ts";
import { createSamplingArtifact, runSamplingExperiment } from "../../src/lib/transformer/sampling.mjs";

const options = { mode: "sample", seed: 42, maxNewTokens: 4, temperature: 0.8, topK: 3 };

test("greedy decoding selects the highest actual output probability at every step", () => {
  const prompt = "the cat";
  const result = runSamplingExperiment(prompt, { mode: "greedy", seed: 7, maxNewTokens: 3 });
  assert.equal(result.generatedTokens, 3);
  for (const step of result.steps) {
    const forward = runTinyTransformer(step.context);
    assert.deepEqual(step.logits, forward.logits);
    assert.deepEqual(step.probabilities, forward.probabilities);
    const best = forward.probabilities.indexOf(Math.max(...forward.probabilities));
    assert.equal(step.selectedTokenId, best);
    assert.equal(step.selectedToken, outputVocabulary()[best]);
  }
  assert.equal(result.finalContext, `${prompt} ${result.generatedText}`.replace(/\s+\./g, "."));
  assert.match(result.provenance, /not pretrained and not trained/i);
});

test("seeded temperature/top-k sampling is reproducible and keeps excluded tokens at zero", () => {
  const first = runSamplingExperiment("the cat", options);
  const second = runSamplingExperiment("the cat", options);
  assert.deepEqual(first, second);
  assert.equal(first.mode, "sample");
  for (const step of first.steps) {
    const nonzero = step.probabilities.filter((probability) => probability > 0);
    assert.equal(nonzero.length, options.topK);
    assert.ok(Math.abs(nonzero.reduce((sum, probability) => sum + probability, 0) - 1) < 1e-12);
    assert.ok(step.selectedProbability > 0);
  }
});

test("temperature changes the supported distribution while top-k one is deterministic", () => {
  const cool = runSamplingExperiment("the", { ...options, temperature: 0.2, topK: 6, maxNewTokens: 1 });
  const warm = runSamplingExperiment("the", { ...options, temperature: 2, topK: 6, maxNewTokens: 1 });
  const entropy = (p) => -p.filter((value) => value > 0).reduce((sum, value) => sum + value * Math.log(value), 0);
  assert.ok(entropy(cool.steps[0].probabilities) < entropy(warm.steps[0].probabilities));
  const deterministic = runSamplingExperiment("the", { ...options, topK: 1, maxNewTokens: 4 });
  for (const step of deterministic.steps) {
    assert.equal(step.probabilities.filter((probability) => probability > 0).length, 1);
    assert.equal(step.selectedProbability, 1);
  }
});

test("top-p filtering exposes the pre-filter and final renormalized distributions", () => {
  const result = runSamplingExperiment("the cat", {
    ...options,
    topK: null,
    topP: 0.1,
    repetitionPenalty: 1,
    maxNewTokens: 1,
  });
  const step = result.steps[0];
  assert.equal(step.candidates.filter(({ retained }) => retained).length, 1);
  assert.equal(step.probabilities.filter((probability) => probability > 0).length, 1);
  assert.ok(Math.abs(step.probabilities.reduce((sum, probability) => sum + probability, 0) - 1) < 1e-12);
  assert.deepEqual(step.modelProbabilities, runTinyTransformer("the cat").probabilities);
  assert.equal(result.topP, 0.1);
});

test("repetition penalty uses prior visible output tokens and keeps model evidence separate", () => {
  const baseline = runSamplingExperiment("the cat cat", { ...options, topK: 6, topP: 1, repetitionPenalty: 1, maxNewTokens: 1 });
  const penalized = runSamplingExperiment("the cat cat", { ...options, topK: 6, topP: 1, repetitionPenalty: 3, maxNewTokens: 1 });
  assert.notDeepEqual(penalized.steps[0].distributionBeforeFiltering, baseline.steps[0].distributionBeforeFiltering);
  assert.deepEqual(penalized.steps[0].modelProbabilities, baseline.steps[0].modelProbabilities);
  assert.equal(penalized.repetitionPenalty, 3);
});

test("reports an explicit context limit when the prompt leaves one token position", () => {
  const result = runSamplingExperiment("the cat sat on mat .", { ...options, maxNewTokens: 6 });
  assert.equal(result.generatedTokens, 1);
  assert.equal(result.requestedTokens, 6);
  assert.equal(result.truncatedByContext, true);
  assert.equal(result.stopReason, "context-limit");
});

test("rejects unsupported prompts and out-of-range sampling options", () => {
  assert.throws(() => runSamplingExperiment("", options), /prompt/i);
  assert.throws(() => runSamplingExperiment("the ".repeat(20), options), /characters|tokens/i);
  assert.throws(() => runSamplingExperiment("the", { ...options, seed: -1 }), /seed/i);
  assert.throws(() => runSamplingExperiment("the", { ...options, temperature: 0 }), /temperature/i);
  assert.throws(() => runSamplingExperiment("the", { ...options, topK: 7 }), /top-k/i);
  assert.throws(() => runSamplingExperiment("the", { ...options, topP: 0 }), /top-p/i);
  assert.throws(() => runSamplingExperiment("the", { ...options, repetitionPenalty: 0 }), /repetition penalty/i);
  assert.throws(() => runSamplingExperiment("the", { ...options, maxNewTokens: 7 }), /budget/i);
});

test("export artifact preserves the measured run, seed, probability evidence, and fixture caveat", () => {
  const run = runSamplingExperiment("the cat", {
    mode: "sample", seed: 73, temperature: 0.7, topK: 3, topP: 0.8,
    repetitionPenalty: 1.2, maxNewTokens: 3,
  });
  const artifact = createSamplingArtifact(run);

  assert.equal(artifact.schemaVersion, 1);
  assert.equal(artifact.kind, "confluence.tiny-transformer-sampling");
  assert.equal(artifact.execution, "deterministic-local-computation");
  assert.equal(artifact.configuration.seed, 73);
  assert.equal(artifact.configuration.prompt, "the cat");
  assert.equal(artifact.result.generatedText, run.generatedText);
  assert.deepEqual(artifact.result.steps[0].probabilities, run.steps[0].probabilities);
  assert.match(artifact.model.limitation, /not trained or pretrained/u);
  artifact.result.steps[0].probabilities[0] = -1;
  assert.notEqual(artifact.result.steps[0].probabilities[0], run.steps[0].probabilities[0]);
});
