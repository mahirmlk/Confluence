"use strict";

// eslint-disable-next-line @typescript-eslint/no-require-imports -- This CommonJS helper shares its analyzer with the paired CJS module and Node tests.
const { inspectSample } = require("./neural-inspection.cjs");

const MAX_SAMPLES = 512;

function analyzeRepresentations(weights, samples) {
  if (!Array.isArray(weights) || weights.length !== 2) throw new TypeError("Expected the recorded two-layer XOR checkpoint.");
  if (!Array.isArray(samples) || samples.length === 0 || samples.length > MAX_SAMPLES) {
    throw new RangeError(`Representation inspection requires 1–${MAX_SAMPLES} samples.`);
  }
  const hiddenBias = weights[0]?.weights?.[1]?.values;
  if (!Array.isArray(hiddenBias) || hiddenBias.length < 2 || hiddenBias.length > 16) {
    throw new TypeError("The checkpoint must contain between 2 and 16 tanh hidden units.");
  }
  const weightValues = weights.flatMap((layer) => layer.weights.flatMap((tensor) => tensor.values));
  const nonFiniteWeightCount = weightValues.filter((value) => !Number.isFinite(value)).length;
  const invalidSamples = [];
  const validSamples = [];
  for (const sample of samples) {
    if (!sample || !Number.isFinite(sample.x) || !Number.isFinite(sample.y) || (sample.label !== 0 && sample.label !== 1)) {
      invalidSamples.push(sample?.id ?? null);
    } else {
      validSamples.push(sample);
    }
  }
  if (nonFiniteWeightCount > 0) {
    return { sample_count: samples.length, analyzed_count: 0, non_finite_weight_count: nonFiniteWeightCount, invalid_samples: invalidSamples, units: [], points: [], gradient_rms_by_layer: [], class_separation: null };
  }
  if (validSamples.length === 0) {
    return { sample_count: samples.length, analyzed_count: 0, class_counts: [0, 0], non_finite_weight_count: 0, non_finite_activation_count: 0, invalid_samples: invalidSamples, units: [], points: [], gradient_rms_by_layer: [], class_separation: null };
  }
  const points = validSamples.map((sample) => {
    const result = inspectSample(weights, sample);
    return {
      id: sample.id,
      label: sample.label,
      split: sample.split ?? "unknown",
      x: sample.x,
      y: sample.y,
      hidden_activation: result.hiddenActivation,
      hidden_gradient: result.gradients.hidden_delta,
      probability: result.probability,
      loss: result.loss,
      gradient_norms: result.gradient_norms,
    };
  });
  const units = hiddenBias.map((_, unit) => {
    const values = points.map((point) => point.hidden_activation[unit]);
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
    const standardDeviation = Math.sqrt(variance);
    const classMean = [0, 1].map((label) => {
      const selected = points.filter((point) => point.label === label).map((point) => point.hidden_activation[unit]);
      return selected.length ? selected.reduce((sum, value) => sum + value, 0) / selected.length : null;
    });
    return {
      unit,
      mean,
      standard_deviation: standardDeviation,
      saturation_rate: values.filter((value) => Math.abs(value) >= 0.95).length / values.length,
      low_response_rate: values.filter((value) => Math.abs(value) < 0.05).length / values.length,
      class_mean: classMean,
      finite: values.every(Number.isFinite),
    };
  });
  const classGroups = [0, 1].map((label) => points.filter((point) => point.label === label));
  let classSeparation = null;
  if (classGroups.every((group) => group.length > 0)) {
    const dimensions = hiddenBias.length;
    const centroids = classGroups.map((group) => Array.from({ length: dimensions }, (_, unit) =>
      group.reduce((sum, point) => sum + point.hidden_activation[unit], 0) / group.length
    ));
    const centroidDistance = Math.sqrt(centroids[0].reduce((sum, value, unit) => sum + (value - centroids[1][unit]) ** 2, 0));
    const squaredResiduals = classGroups.flatMap((group, label) => group.flatMap((point) =>
      point.hidden_activation.map((value, unit) => (value - centroids[label][unit]) ** 2)
    ));
    const pooledRmsRadius = Math.sqrt(squaredResiduals.reduce((sum, value) => sum + value, 0) / points.length);
    classSeparation = {
      centroid_distance: centroidDistance,
      pooled_rms_radius: pooledRmsRadius,
      ratio: pooledRmsRadius > 0 ? centroidDistance / pooledRmsRadius : (centroidDistance > 0 ? null : 0),
      definition: "Euclidean distance between class centroids divided by pooled within-class RMS radius; descriptive, not a standardized score.",
    };
  }
  const gradientRmsByLayer = [0, 1].map((layer) => {
    const values = points.map((point) => point.gradient_norms[layer]);
    return {
      layer: layer + 1,
      label: layer === 0 ? "hidden tanh" : "output sigmoid",
      rms: Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / Math.max(1, values.length)),
      maximum: Math.max(0, ...values),
      finite: values.every(Number.isFinite),
    };
  });
  return {
    sample_count: samples.length,
    analyzed_count: points.length,
    class_counts: [classGroups[0].length, classGroups[1].length],
    non_finite_weight_count: nonFiniteWeightCount,
    non_finite_activation_count: points.filter((point) => !point.hidden_activation.every(Number.isFinite)).length,
    non_finite_result_count: points.filter((point) => !point.hidden_activation.every(Number.isFinite) || !point.hidden_gradient.every(Number.isFinite) || !point.gradient_norms.every(Number.isFinite) || !Number.isFinite(point.probability) || !Number.isFinite(point.loss)).length,
    invalid_samples: invalidSamples,
    units,
    points,
    gradient_rms_by_layer: gradientRmsByLayer,
    class_separation: classSeparation,
  };
}

function buildPyTorchReference({ weights, samples, trainIds, validationIds, config, epoch, metrics, predictions }) {
  const analysis = analyzeRepresentations(weights, samples);
  if (analysis.invalid_samples.length || analysis.non_finite_weight_count || analysis.non_finite_activation_count) {
    throw new TypeError("Cannot export a checkpoint with invalid samples or non-finite values.");
  }
  const ids = new Set(samples.map((sample) => sample.id));
  if (!Array.isArray(trainIds) || !Array.isArray(validationIds) ||
      [...trainIds, ...validationIds].some((id) => !ids.has(id)) ||
      new Set([...trainIds, ...validationIds]).size !== samples.length ||
      trainIds.length + validationIds.length !== samples.length) {
    throw new TypeError("Training and validation IDs must partition the exported samples.");
  }
  if (!Array.isArray(predictions) || predictions.length !== samples.length || !predictions.every(Number.isFinite)) {
    throw new TypeError("A finite checkpoint prediction is required for each exported sample.");
  }
  if (!config || config.hiddenUnits !== analysis.units.length || !Number.isInteger(epoch) || epoch < 1 ||
      !metrics || Object.values(metrics).some((value) => !Number.isFinite(value))) {
    throw new TypeError("Checkpoint metadata must match the model and contain finite measured metrics.");
  }
  const payload = {
    metadata: { source: "Confluence TensorFlow.js local XOR run", framework: "TensorFlow.js", framework_version: "4.22.0", epoch, seed: config.seed, config, metrics, data_note: "Exact seeded sample values and recorded split IDs from this run are embedded below. PyTorch optimizer trajectories are a reference implementation and will not numerically reproduce TensorFlow.js training." },
    samples: samples.map(({ id, x, y, label }) => ({ id, x, y, label })),
    train_ids: trainIds,
    validation_ids: validationIds,
    weights,
    expected_probabilities: predictions,
  };
  const json = JSON.stringify(payload, null, 2);
  return `"""PyTorch reference export for a Confluence local XOR experiment.
Generated checkpoint values reproduce the selected snapshot's predictions up to
floating-point tolerance. The training loop is a PyTorch reference; optimizer
state and TensorFlow.js update order are not included, so its future trajectory
will differ from the recorded TensorFlow.js run.
Run: python confluence_neural_reference.py
Requires: Python 3.10+ and PyTorch (CPU is sufficient).
"""
import json
import torch
from torch import nn

RUN = json.loads(r'''${json}''')

class XorMLP(nn.Module):
    def __init__(self, hidden_units):
        super().__init__()
        self.hidden = nn.Linear(2, hidden_units)
        self.output = nn.Linear(hidden_units, 1)

    def forward(self, x):
        return torch.sigmoid(self.output(torch.tanh(self.hidden(x))))

def load_exported_weights(model, layers):
    with torch.no_grad():
        model.hidden.weight.copy_(torch.tensor(layers[0]["weights"][0]["values"], dtype=torch.float32).reshape(2, -1).T)
        model.hidden.bias.copy_(torch.tensor(layers[0]["weights"][1]["values"], dtype=torch.float32))
        model.output.weight.copy_(torch.tensor(layers[1]["weights"][0]["values"], dtype=torch.float32).reshape(1, -1))
        model.output.bias.copy_(torch.tensor(layers[1]["weights"][1]["values"], dtype=torch.float32))

def train_reference(model, learning_rate, optimizer_name, epochs, batch_size):
    """Continue from the exported checkpoint using a PyTorch optimizer."""
    optimizer_class = torch.optim.Adam if optimizer_name == "adam" else torch.optim.SGD
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCELoss()
    train_rows = {row["id"]: row for row in RUN["samples"] if row["id"] in set(RUN["train_ids"])}
    validation_rows = {row["id"]: row for row in RUN["samples"] if row["id"] in set(RUN["validation_ids"])}
    x_train = torch.tensor([[row["x"], row["y"]] for row in train_rows.values()], dtype=torch.float32)
    y_train = torch.tensor([[row["label"]] for row in train_rows.values()], dtype=torch.float32)
    x_validation = torch.tensor([[row["x"], row["y"]] for row in validation_rows.values()], dtype=torch.float32)
    y_validation = torch.tensor([[row["label"]] for row in validation_rows.values()], dtype=torch.float32)
    history = []
    for epoch_index in range(epochs):
        model.train()
        order = torch.randperm(len(x_train))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_predictions = model(x_train)
            validation_predictions = model(x_validation)
            history.append({"epoch": epoch_index + 1, "train_loss": float(loss_fn(train_predictions, y_train).item()), "validation_loss": float(loss_fn(validation_predictions, y_validation).item()), "validation_accuracy": float(((validation_predictions >= 0.5) == y_validation.bool()).float().mean().item())})
    return history

def main():
    config = RUN["metadata"]["config"]
    torch.manual_seed(RUN["metadata"]["seed"])
    model = XorMLP(config["hiddenUnits"])
    load_exported_weights(model, RUN["weights"])
    model.eval()
    all_x = torch.tensor([[row["x"], row["y"]] for row in RUN["samples"]], dtype=torch.float32)
    with torch.no_grad():
        probabilities = model(all_x).flatten().tolist()
    max_abs_error = max(abs(actual - expected) for actual, expected in zip(probabilities, RUN["expected_probabilities"]))
    print(json.dumps({"checkpoint_epoch": RUN["metadata"]["epoch"], "recorded_metrics": RUN["metadata"]["metrics"], "checkpoint_max_abs_prediction_error": max_abs_error, "train_samples": len(RUN["train_ids"]), "validation_samples": len(RUN["validation_ids"])}, indent=2))
    torch.save({"model_state_dict": model.state_dict(), "metadata": RUN["metadata"], "source_weights": RUN["weights"]}, "confluence-neural-checkpoint.pt")
    history = train_reference(model, config["learningRate"], config["optimizer"], config["epochs"], config["batchSize"])
    print(json.dumps({"reference_training_epochs": len(history), "final_reference_train_loss": history[-1]["train_loss"] if history else None}, indent=2))

if __name__ == "__main__":
    main()
`;
}

module.exports = { analyzeRepresentations, buildPyTorchReference, MAX_SAMPLES };
