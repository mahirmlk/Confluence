"use strict";

function inspectSample(weights, sample) {
  const hidden = weights[0];
  const output = weights[1];
  const inputKernel = hidden.weights[0];
  const hiddenBias = hidden.weights[1].values;
  const hiddenUnits = hiddenBias.length;
  const hiddenPreactivation = new Array(hiddenUnits);
  const hiddenActivation = new Array(hiddenUnits);
  for (let unit = 0; unit < hiddenUnits; unit++) {
    const value = sample.x * inputKernel.values[unit] +
      sample.y * inputKernel.values[hiddenUnits + unit] + hiddenBias[unit];
    hiddenPreactivation[unit] = value;
    hiddenActivation[unit] = Math.tanh(value);
  }
  const outputKernel = output.weights[0].values;
  const outputBias = output.weights[1].values[0];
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
  const hidden = weights[0];
  const output = weights[1];
  const kernel = hidden.weights[0];
  const bias = hidden.weights[1].values;
  const units = bias.length;
  const outputKernel = output.weights[0].values;
  let logit = output.weights[1].values[0];
  for (let unit = 0; unit < units; unit++) {
    const preactivation = x * kernel.values[unit] + y * kernel.values[units + unit] + bias[unit];
    logit += Math.tanh(preactivation) * outputKernel[unit];
  }
  return 1 / (1 + Math.exp(-logit));
}

module.exports = { inspectSample, predictProbability };
