const test = require("node:test");
const assert = require("node:assert/strict");
const { inspectActivationSubstitution } = require("../src/app/labs/neural/neural-inspection.cjs");

const weights = [
  { name: "hidden", weights: [
    { shape: [2, 2], values: [1, -1, 2, 1] },
    { shape: [2], values: [0, 0] },
  ] },
  { name: "output", weights: [
    { shape: [2, 1], values: [2, -1] },
    { shape: [1], values: [0] },
  ] },
];
const sample = { id: 7, x: 1, y: -1, label: 1 };

test("activation substitutions match independent scalar forward references", () => {
  const z = [-1, -2];
  const references = {
    tanh: { values: z.map(Math.tanh), derivatives: z.map((value) => 1 - Math.tanh(value) ** 2) },
    relu: { values: z.map((value) => Math.max(0, value)), derivatives: [0, 0] },
    leaky_relu: { values: z.map((value) => 0.01 * value), derivatives: [0.01, 0.01] },
    sigmoid: {
      values: z.map((value) => 1 / (1 + Math.exp(-value))),
      derivatives: z.map((value) => {
        const output = 1 / (1 + Math.exp(-value));
        return output * (1 - output);
      }),
    },
  };

  for (const [activation, reference] of Object.entries(references)) {
    const result = inspectActivationSubstitution(weights, sample, activation);
    const logit = reference.values[0] * 2 - reference.values[1];
    assert.deepEqual(result.preactivation, z);
    assert.ok(result.values.every((value, index) => Math.abs(value - reference.values[index]) < 1e-12));
    assert.ok(result.derivatives.every((value, index) => Math.abs(value - reference.derivatives[index]) < 1e-12));
    assert.ok(Math.abs(result.logit - logit) < 1e-12);
    assert.ok(Math.abs(result.probability - 1 / (1 + Math.exp(-logit))) < 1e-12);
    assert.match(result.provenance, /weights frozen; not retrained/);
  }
});

test("activation substitutions reject unsupported variants, non-finite input and wrong shapes", () => {
  assert.throws(() => inspectActivationSubstitution(weights, sample, "softplus"), /Unsupported activation/);
  assert.throws(() => inspectActivationSubstitution(weights, { ...sample, x: Number.NaN }, "relu"), /finite two-feature/);
  const malformed = structuredClone(weights);
  malformed[0].weights[0].values.pop();
  assert.throws(() => inspectActivationSubstitution(malformed, sample, "relu"), /tensor shapes/);
});
