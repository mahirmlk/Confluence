import { isLocalClassifierAlgorithm, localClassifierParameterError } from "../../compute-core/src/local-classifier-capabilities.ts";

export const MAX_QUESTION_CHARS = 240;
export const COPILOT_PROVENANCE = "Deterministic local explanation from a saved guest run; no model or network request.";

const finite = (value) => typeof value === "number" && Number.isFinite(value);

function isGrid(value, resolution) {
  return Array.isArray(value)
    && value.length === resolution
    && value.every((row) => Array.isArray(row)
      && row.length === resolution
      && row.every((cell) => finite(cell) && cell >= 0 && cell <= 1));
}

/** Validate persisted data again at the read boundary; IndexedDB is user-editable local storage. */
export function validateGuestRunSnapshot(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return { valid: false, reason: "Snapshot must be an object." };
  const run = value;
  if (run.schema_version !== 1 || typeof run.id !== "string" || run.id.length < 1 || run.id.length > 100
    || typeof run.title !== "string" || run.title.length > 160
    || typeof run.created_at !== "string" || !Number.isFinite(Date.parse(run.created_at))) {
    return { valid: false, reason: "Snapshot identity or version is invalid." };
  }
  const config = run.config;
  if (!config || config.family !== "classification" || !isLocalClassifierAlgorithm(config.algorithm)
    || typeof config.dataset_name !== "string" || config.dataset_name.length < 1 || config.dataset_name.length > 40
    || !config.hyperparameters || typeof config.hyperparameters !== "object" || Array.isArray(config.hyperparameters)
    || localClassifierParameterError(config.algorithm, config.hyperparameters) !== null
    || !finite(config.noise) || config.noise < 0 || config.noise > 5
    || !Number.isInteger(config.n_samples) || config.n_samples < 10 || config.n_samples > 1_000
    || !Number.isInteger(config.resolution) || config.resolution < 10 || config.resolution > 120
    || !Number.isInteger(config.seed) || config.seed < 0 || config.seed > 100_000) {
    return { valid: false, reason: "Snapshot configuration is outside the supported local preview contract." };
  }
  const result = run.result;
  if (!result || result.algorithm !== config.algorithm || !isGrid(result.grid, config.resolution)
    || !result.points || !Array.isArray(result.points.X) || result.points.X.length !== config.n_samples
    || !Array.isArray(result.points.y) || result.points.y.length !== config.n_samples
    || !result.points.X.every((point) => Array.isArray(point) && point.length === 2 && point.every(finite))
    || !result.points.y.every((label) => label === 0 || label === 1)) {
    return { valid: false, reason: "Snapshot result is incomplete or malformed." };
  }
  const bounds = result.grid_bounds;
  if (!bounds || ![bounds.x_min, bounds.x_max, bounds.y_min, bounds.y_max].every(finite)
    || bounds.x_min >= bounds.x_max || bounds.y_min >= bounds.y_max) {
    return { valid: false, reason: "Snapshot plot bounds are invalid." };
  }
  const provenance = run.provenance;
  if (!provenance || provenance.engine !== "Pyodide Web Worker" || provenance.seed !== config.seed
    || !/^[a-f0-9]{64}$/i.test(provenance.ml_core_sha256 ?? "")
    || ![provenance.pyodide_version, provenance.python_version, provenance.scikit_learn_version, provenance.scikit_image_version, provenance.numpy_version].every((item) => typeof item === "string" && item.length <= 40)) {
    return { valid: false, reason: "Snapshot provenance is missing or invalid." };
  }
  return { valid: true, snapshot: run };
}

function gridSummary(grid) {
  let minimum = Infinity;
  let maximum = -Infinity;
  let total = 0;
  for (const row of grid) {
    for (const value of row) {
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
      total += value;
    }
  }
  return { minimum, maximum, mean: total / (grid.length * grid.length), center: grid[Math.floor(grid.length / 2)][Math.floor(grid.length / 2)] };
}

function fact(label, value, meaning) {
  return { label, value: String(value), meaning };
}

/** Answer only from fields and values that exist in this validated immutable snapshot. */
export function answerGroundedQuestion(snapshotInput, questionInput) {
  const checked = validateGuestRunSnapshot(snapshotInput);
  if (!checked.valid) return { status: "unavailable", answer: `I can’t use this saved run: ${checked.reason}`, facts: [], provenance: COPILOT_PROVENANCE };
  if (typeof questionInput !== "string") return { status: "invalid-question", answer: "Enter a question as text.", facts: [], provenance: COPILOT_PROVENANCE };
  const question = questionInput.trim();
  if (!question) return { status: "invalid-question", answer: "Enter a question about this saved run.", facts: [], provenance: COPILOT_PROVENANCE };
  if (question.length > MAX_QUESTION_CHARS) return { status: "invalid-question", answer: `Questions are limited to ${MAX_QUESTION_CHARS} characters.`, facts: [], provenance: COPILOT_PROVENANCE };

  const run = checked.snapshot;
  const normalized = question.toLocaleLowerCase();
  const facts = [
    fact("Saved run", run.title, `Run ID ${run.id}`),
    fact("Algorithm", run.config.algorithm, "Recorded in the saved configuration"),
    fact("Dataset", run.config.dataset_name, "Recorded dataset name from the saved configuration"),
  ];

  if (run.config.algorithm === "logistic-regression" && finite(run.config.hyperparameters.C) && /\b(c|regulari[sz]|penalty|overfit|complexity)\b/.test(normalized)) {
    facts.push(fact("C", run.config.hyperparameters.C, "Recorded inverse regularization strength"));
    return {
      status: "answered",
      answer: `This saved run used scikit-learn logistic regression with C = ${run.config.hyperparameters.C}. In that implementation, C is the inverse regularization strength: smaller C applies stronger regularization, while larger C permits a less-regularized fit. The usual binary model maps a linear score z = wᵀx + b through σ(z) = 1 / (1 + e⁻ᶻ) to produce a class probability. This snapshot does not store held-out validation or calibration metrics, so I can explain the parameter but cannot say whether this setting generalizes better.`,
      facts,
      references: [{ label: "scikit-learn 1.6.1 LogisticRegression API", href: "https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html" }],
      provenance: COPILOT_PROVENANCE,
    };
  }

  const parameterMeanings = {
    C: "Inverse regularization strength recorded for this run",
    max_depth: "Maximum decision-tree depth recorded for this run",
    n_neighbors: "Neighbors averaged for each prediction",
    n_estimators: "Ensemble members recorded for this run",
    var_smoothing: "Variance smoothing applied before class probabilities",
    reg_param: "Covariance regularization recorded for this run",
    alpha: "Perceptron learning-rate parameter recorded for this run",
    length_scale: "RBF kernel length scale recorded for this run",
    hidden_layer_sizes: "Hidden units in the bounded MLP recorded for this run",
    degree: "Polynomial kernel degree recorded for this run",
  };
  const parameterExplanations = {
    max_depth: "max_depth caps tree depth: smaller values constrain the tree and usually generalize better on small data, while larger values can memorize noise.",
    n_neighbors: "n_neighbors averages that many nearest training points: small values fit local detail including noise, larger values smooth the boundary.",
    n_estimators: "n_estimators sets the ensemble size: more members usually stabilize predictions with diminishing returns.",
    var_smoothing: "var_smoothing shrinks variance estimates toward a fraction of the largest feature variance, avoiding extreme probabilities from near-constant features.",
    reg_param: "reg_param shrinks class covariances toward a spherical shape, softening extreme probabilities.",
    alpha: "alpha scales perceptron updates before calibration; this snapshot stores the calibrated probabilities, not the raw perceptron scores.",
    length_scale: "length_scale controls how quickly GP correlation decays with distance: larger values produce smoother boundaries.",
    hidden_layer_sizes: "hidden_layer_sizes is the hidden-unit count of this bounded single-hidden-layer MLP.",
    degree: "degree sets the polynomial kernel degree for this SVM.",
    C: "C is the inverse regularization strength: smaller C applies stronger regularization, while larger C permits a less-regularized fit.",
  };
  const recordedParams = Object.entries(run.config.hyperparameters);
  const asksAboutParameter = /\b(max_depth|depth|n_neighbors|neighbors?|n_estimators|estimators?|trees?|var_smoothing|reg_param|alpha|length_scale|hidden_layer_sizes|hidden units?|degree|kernel|hyperparameters?|params?|regulari[sz]ation|penalty|overfit|complexity)\b/.test(normalized)
    || recordedParams.some(([key]) => new RegExp(`\\b${key.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`).test(normalized));
  if (asksAboutParameter) {
    for (const [key, value] of recordedParams) {
      facts.push(fact(key, value, parameterMeanings[key] ?? "Recorded hyperparameter for this run"));
    }
    const explained = Object.keys(parameterExplanations).filter((key) => (key === "C" ? /\bc\b/.test(normalized) : normalized.includes(key)) || (key === "max_depth" && normalized.includes("depth")) || (key === "n_neighbors" && normalized.includes("neighbor")) || (key === "n_estimators" && normalized.includes("tree")) || (key === "hidden_layer_sizes" && normalized.includes("hidden")));
    const explanationText = explained.map((key) => parameterExplanations[key]).join(" ");
    const recordedText = recordedParams.length > 0
      ? recordedParams.map(([key, value]) => `${key} = ${value}`).join(", ")
      : "worker defaults (no explicit hyperparameters recorded)";
    return {
      status: "answered",
      answer: `This saved run used ${run.config.algorithm} with ${recordedText}. ${explanationText} This snapshot does not store held-out validation or calibration metrics, so I can explain the recorded settings but cannot say whether this setting generalizes better.`.replace("  ", " "),
      facts,
      provenance: COPILOT_PROVENANCE,
    };
  }

  if (/\b(probabilit|surface|grid|boundary|contour)\b/.test(normalized)) {
    const summary = gridSummary(run.result.grid);
    facts.push(
      fact("Grid", `${run.result.grid.length} × ${run.result.grid.length}`, "Model output sampled over the stored plot bounds"),
      fact("Mean positive-class probability", summary.mean.toFixed(5), "Arithmetic mean over grid cells, not an accuracy score"),
      fact("Range", `${summary.minimum.toFixed(5)}–${summary.maximum.toFixed(5)}`, "Smallest to largest stored grid value"),
      fact("Center cell", summary.center.toFixed(5), "Stored grid value at the central row and column"),
      fact("Plot bounds", `x ${run.result.grid_bounds.x_min.toFixed(3)}…${run.result.grid_bounds.x_max.toFixed(3)}, y ${run.result.grid_bounds.y_min.toFixed(3)}…${run.result.grid_bounds.y_max.toFixed(3)}`, "Coordinate range used for the saved surface"),
    );
    return {
      status: "answered",
      answer: `This run stores a ${run.result.grid.length} × ${run.result.grid.length} grid of ${run.config.algorithm} positive-class probability outputs. I computed the summary below directly from those ${run.result.grid.length ** 2} saved cells. A probability surface describes model outputs across the displayed coordinates; it is not a validation metric, and the snapshot does not establish calibration or test accuracy.`,
      facts,
      provenance: COPILOT_PROVENANCE,
    };
  }

  if (/\b(validation|accuracy|accurate|performance|quality|calibrat\w*|metric|score|confidence)\b/.test(normalized)) {
    facts.push(fact("Stored validation metrics", "none", "This run snapshot stores a probability grid and generated points, not held-out evaluation results"));
    return {
      status: "answered",
      answer: "This saved guest run does not contain held-out accuracy, validation loss, calibration, or other quality metrics. The displayed probabilities are model outputs, not calibrated confidence guarantees. To answer a performance question, run a supported evaluation with a recorded test split and save that result first.",
      facts,
      provenance: COPILOT_PROVENANCE,
    };
  }

  if (/\b(noise|seed|sample|data|dataset|provenance|runtime)\b/.test(normalized)) {
    facts.push(
      fact("Noise", run.config.noise, "Configured noise level for synthetic data generation"),
      fact("Samples", run.config.n_samples, "Generated point count recorded in the run"),
      fact("Seed", run.config.seed, "Seed recorded in both the run configuration and runtime provenance"),
      fact("Runtime", `${run.provenance.engine}; Pyodide ${run.provenance.pyodide_version}; Python ${run.provenance.python_version}; scikit-learn ${run.provenance.scikit_learn_version}`, "Version provenance stored with the result"),
    );
    return { status: "answered", answer: "These details come from the saved run’s configuration and runtime provenance. They describe how this local result was produced; they do not establish generalization or data quality.", facts, provenance: COPILOT_PROVENANCE };
  }

  return {
    status: "unsupported-topic",
    answer: "I can explain the saved run’s recorded hyperparameters, probability surface, data settings, runtime provenance, or which evaluation metrics are absent. I only use fields recorded in this local snapshot; I do not call a model or infer unrecorded results.",
    facts,
    provenance: COPILOT_PROVENANCE,
  };
}

/** Compare stored grids only when the experiment and coordinate systems match. */
export function compareGroundedRuns(leftInput, rightInput) {
  const leftCheck = validateGuestRunSnapshot(leftInput);
  const rightCheck = validateGuestRunSnapshot(rightInput);
  if (!leftCheck.valid || !rightCheck.valid) return { compatible: false, reason: "One or both saved runs are invalid.", meanAbsoluteGridChange: null };
  const left = leftCheck.snapshot;
  const right = rightCheck.snapshot;
  const equalBounds = Object.keys(left.result.grid_bounds).every((key) => Math.abs(left.result.grid_bounds[key] - right.result.grid_bounds[key]) <= 1e-12);
  const compatible = left.config.algorithm === right.config.algorithm
    && left.config.dataset_name === right.config.dataset_name
    && left.config.resolution === right.config.resolution
    && equalBounds;
  if (!compatible) return { compatible: false, reason: "Comparison needs the same algorithm, dataset, grid resolution and plot bounds.", meanAbsoluteGridChange: null };
  let sum = 0;
  for (let row = 0; row < left.config.resolution; row += 1) {
    for (let column = 0; column < left.config.resolution; column += 1) sum += Math.abs(left.result.grid[row][column] - right.result.grid[row][column]);
  }
  const changed = {};
  for (const key of new Set([...Object.keys(left.config.hyperparameters), ...Object.keys(right.config.hyperparameters)])) {
    if (left.config.hyperparameters[key] !== right.config.hyperparameters[key]) {
      changed[key] = { from: left.config.hyperparameters[key], to: right.config.hyperparameters[key] };
    }
  }
  changed.noise = left.config.noise === right.config.noise ? null : { from: left.config.noise, to: right.config.noise };
  return {
    compatible: true,
    changed,
    meanAbsoluteGridChange: sum / (left.config.resolution ** 2),
    interpretation: "Stored probability-surface difference only; not an accuracy or quality score.",
  };
}
