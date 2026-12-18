"use strict";

function inspectSample(weights, sample) {
  const hidden = weights?.[0];
  const output = weights?.[1];
  const inputKernel = hidden?.weights?.[0]?.values;
  const hiddenBias = hidden?.weights?.[1]?.values;
  const outputKernelValues = output?.weights?.[0]?.values;
  const outputBiasValue = output?.weights?.[1]?.values?.[0];
  if (!inputKernel || !hiddenBias || !outputKernelValues || !Number.isFinite(outputBiasValue)
    || !Number.isFinite(sample?.x) || !Number.isFinite(sample?.y)) {
    throw new Error("Sample inspection requires a finite two-layer checkpoint and a finite two-feature sample.");
  }
  const hiddenUnits = hiddenBias.length;
  if (hiddenUnits < 1 || inputKernel.length !== hiddenUnits * 2 || outputKernelValues.length !== hiddenUnits) {
    throw new Error("Checkpoint tensor shapes do not match the two-feature network.");
  }
  const hiddenPreactivation = new Array(hiddenUnits);
  const hiddenActivation = new Array(hiddenUnits);
  for (let unit = 0; unit < hiddenUnits; unit++) {
    const value = sample.x * inputKernel[unit] +
      sample.y * inputKernel[hiddenUnits + unit] + hiddenBias[unit];
    hiddenPreactivation[unit] = value;
    hiddenActivation[unit] = Math.tanh(value);
  }
  const outputKernel = outputKernelValues;
  const outputBias = outputBiasValue;
  let logit = outputBias;
  for (let unit = 0; unit < hiddenUnits; unit++) logit += hiddenActivation[unit] * outputKernel[unit];
  const probability = 1 / (1 + Math.exp(-logit));
  const target = sample.label;
  const epsilon = 1e-7;
  const loss = -(target * Math.log(Math.max(epsilon, probability)) +
    (1 - target) * Math.log(Math.max(epsilon, 1 - probability)));

  // For sigmoid + binary cross-entropy, dL/d(logit) = probability - target.
  const outputDelta = probability - target;
  const outputKernelGradient = hiddenActivation.map((activation) => activation * outputDelta);
  const hiddenDelta = outputKernel.map((weight, unit) =>
    outputDelta * weight * (1 - hiddenActivation[unit] ** 2)
  );
  const hiddenKernelGradient = [
    ...hiddenDelta.map((gradient) => sample.x * gradient),
    ...hiddenDelta.map((gradient) => sample.y * gradient),
  ];
  const gradientNorms = [
    Math.sqrt(hiddenKernelGradient.reduce((sum, value) => sum + value * value, 0) + hiddenDelta.reduce((sum, value) => sum + value * value, 0)),
    Math.sqrt(outputKernelGradient.reduce((sum, value) => sum + value * value, 0) + outputDelta * outputDelta),
  ];

  return {
    hiddenPreactivation,
    hiddenActivation,
    logit,
    probability,
    target,
    loss,
    gradients: {
      output_delta: outputDelta,
      hidden_delta: hiddenDelta,
      hidden_kernel: hiddenKernelGradient,
      hidden_bias: hiddenDelta,
      output_kernel: outputKernelGradient,
      output_bias: [outputDelta],
    },
    gradient_norms: gradientNorms,
  };
}

function predictProbability(weights, x, y) {
  const hidden = weights?.[0];
  const output = weights?.[1];
  const kernel = hidden?.weights?.[0]?.values;
  const bias = hidden?.weights?.[1]?.values;
  const outputKernel = output?.weights?.[0]?.values;
  const outputBias = output?.weights?.[1]?.values?.[0];
  if (!kernel || !bias || !outputKernel || !Number.isFinite(outputBias) || !Number.isFinite(x) || !Number.isFinite(y)) {
    throw new Error("Prediction requires a finite two-layer checkpoint and finite inputs.");
  }
  const units = bias.length;
  let logit = outputBias;
  for (let unit = 0; unit < units; unit++) {
    const preactivation = x * kernel[unit] + y * kernel[units + unit] + bias[unit];
    logit += Math.tanh(preactivation) * outputKernel[unit];
  }
  return 1 / (1 + Math.exp(-logit));
}

const ACTIVATION_VARIANTS = Object.freeze({
  tanh: {
    label: "tanh",
    equation: "tanh(z)",
    derivative: "1 − tanh²(z)",
    apply: (value) => Math.tanh(value),
    slope: (value, output) => 1 - output * output,
  },
  relu: {
    label: "ReLU",
    equation: "max(0, z)",
    derivative: "1 for z > 0; 0 for z ≤ 0",
    apply: (value) => Math.max(0, value),
    slope: (value) => value > 0 ? 1 : 0,
  },
  leaky_relu: {
    label: "Leaky ReLU (α = 0.01)",
    equation: "max(0.01z, z)",
    derivative: "0.01 for z < 0; 1 for z ≥ 0",
    apply: (value) => value >= 0 ? value : 0.01 * value,
    slope: (value) => value >= 0 ? 1 : 0.01,
  },
  sigmoid: {
    label: "sigmoid",
    equation: "1 / (1 + e⁻ᶻ)",
    derivative: "σ(z)(1 − σ(z))",
    apply: (value) => 1 / (1 + Math.exp(-value)),
    slope: (_value, output) => output * (1 - output),
  },
});

/**
 * Re-evaluate one recorded sample after substituting only the hidden activation.
 * The trained weights are deliberately frozen: this is a forward-pass lesson,
 * not an optimizer run or a valid comparison of model quality.
 */
function inspectActivationSubstitution(weights, sample, activationId) {
  const activation = ACTIVATION_VARIANTS[activationId];
  if (!activation) throw new Error("Unsupported activation variant.");
  if (!Number.isFinite(sample?.x) || !Number.isFinite(sample?.y)) {
    throw new Error("Activation inspection requires finite two-feature input.");
  }
  const hidden = weights?.[0];
  const output = weights?.[1];
  const inputKernel = hidden?.weights?.[0]?.values;
  const hiddenBias = hidden?.weights?.[1]?.values;
  const outputKernel = output?.weights?.[0]?.values;
  const outputBias = output?.weights?.[1]?.values?.[0];
  if (!inputKernel || !hiddenBias || !outputKernel || !Number.isFinite(outputBias)) {
    throw new Error("Activation inspection requires a finite two-layer checkpoint.");
  }
  const hiddenUnits = hiddenBias.length;
  if (hiddenUnits < 1 || inputKernel.length !== hiddenUnits * 2 || outputKernel.length !== hiddenUnits) {
    throw new Error("Checkpoint tensor shapes do not match the two-feature network.");
  }
  const preactivation = new Array(hiddenUnits);
  const values = new Array(hiddenUnits);
  const derivatives = new Array(hiddenUnits);
  let logit = outputBias;
  for (let unit = 0; unit < hiddenUnits; unit++) {
    const z = sample.x * inputKernel[unit] + sample.y * inputKernel[hiddenUnits + unit] + hiddenBias[unit];
    const value = activation.apply(z);
    const slope = activation.slope(z, value);
    if (![z, value, slope].every(Number.isFinite)) throw new Error("Activation produced a non-finite value.");
    preactivation[unit] = z;
    values[unit] = value;
    derivatives[unit] = slope;
    logit += value * outputKernel[unit];
  }
  if (!Number.isFinite(logit)) throw new Error("Activation substitution produced a non-finite logit.");
  return {
    activation: activationId,
    label: activation.label,
    equation: activation.equation,
    derivative: activation.derivative,
    preactivation,
    values,
    derivatives,
    logit,
    probability: 1 / (1 + Math.exp(-logit)),
    provenance: "single-sample forward pass with recorded weights frozen; not retrained",
  };
}

module.exports = { ACTIVATION_VARIANTS, inspectActivationSubstitution, inspectSample, predictProbability };
