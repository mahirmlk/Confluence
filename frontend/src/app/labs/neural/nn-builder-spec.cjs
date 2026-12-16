"use strict";
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS mirrors the neural engine pattern. */

const ACTIVATIONS = Object.freeze(["tanh", "relu", "sigmoid", "linear"]);
const MAX_HIDDEN_LAYERS = 4;
const MIN_UNITS = 2;
const MAX_UNITS = 32;
const MAX_DROPOUT = 0.5;
const MAX_PARAMETERS = 20_000;
const INPUT_DIM = 2;
const OUTPUT_DIM = 1;

/**
 * Validate a bounded MLP specification for the XOR fixture:
 * 1-4 hidden dense layers (units 2-32, tanh/relu/sigmoid/linear,
 * optional dropout 0-0.5) followed by a fixed sigmoid output of width 1.
 * Returns every violation found plus shape/parameter accounting when valid.
 */
function validateArchitecture(layers, inputDim = INPUT_DIM) {
  const errors = [];
  if (!Array.isArray(layers) || layers.length === 0) {
    return { ok: false, errors: ["Architecture needs at least one hidden layer."], summary: null };
  }
  if (layers.length > MAX_HIDDEN_LAYERS) {
    errors.push(`At most ${MAX_HIDDEN_LAYERS} hidden layers are supported in this bounded builder.`);
  }
  layers.forEach((layer, index) => {
    const label = `Hidden layer ${index + 1}`;
    if (!layer || typeof layer !== "object" || Array.isArray(layer)) {
      errors.push(`${label} must be an object with units, activation and dropout.`);
      return;
    }
    if (!Number.isInteger(layer.units) || layer.units < MIN_UNITS || layer.units > MAX_UNITS) {
      errors.push(`${label} units must be an integer from ${MIN_UNITS} to ${MAX_UNITS}.`);
    }
    if (!ACTIVATIONS.includes(layer.activation)) {
      errors.push(`${label} activation must be one of: ${ACTIVATIONS.join(", ")}.`);
    }
    const dropout = layer.dropout ?? 0;
    if (typeof dropout !== "number" || !Number.isFinite(dropout) || dropout < 0 || dropout > MAX_DROPOUT) {
      errors.push(`${label} dropout must be between 0 and ${MAX_DROPOUT}.`);
    }
  });
  if (errors.length > 0) return { ok: false, errors, summary: null };

  const shapes = [];
  const paramCounts = [];
  let previous = inputDim;
  for (const layer of layers) {
    shapes.push([previous, layer.units]);
    paramCounts.push(previous * layer.units + layer.units);
    previous = layer.units;
  }
  shapes.push([previous, OUTPUT_DIM]);
  paramCounts.push(previous * OUTPUT_DIM + OUTPUT_DIM);
  const totalParams = paramCounts.reduce((sum, value) => sum + value, 0);
  if (totalParams > MAX_PARAMETERS) {
    errors.push(`Architecture has ${totalParams} parameters, above the ${MAX_PARAMETERS} builder budget.`);
    return { ok: false, errors, summary: null };
  }
  return {
    ok: true,
    errors: [],
    summary: {
      inputDim,
      outputDim: OUTPUT_DIM,
      hiddenLayers: layers.length,
      shapes,
      paramCounts,
      totalParams,
      memoryBytes: totalParams * 4,
    },
  };
}

function assertValidArchitecture(layers, inputDim = INPUT_DIM) {
  const result = validateArchitecture(layers, inputDim);
  if (!result.ok) throw new RangeError(result.errors.join(" "));
  return result.summary;
}

module.exports = {
  ACTIVATIONS,
  MAX_HIDDEN_LAYERS,
  MIN_UNITS,
  MAX_UNITS,
  MAX_DROPOUT,
  MAX_PARAMETERS,
  validateArchitecture,
  assertValidArchitecture,
};
