import assert from "node:assert/strict";
import test from "node:test";
import { outputVocabulary, runTinyTransformer } from "../../src/lib/transformer/tiny-transformer.ts";
import { runSamplingExperiment } from "../../src/lib/transformer/sampling.mjs";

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
  assert.throws(() => runSamplingExperiment("the", { ...options, maxNewTokens: 7 }), /budget/i);
});
