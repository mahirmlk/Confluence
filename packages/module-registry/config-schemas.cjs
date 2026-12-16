"use strict";

const classicalMlWorkspaceValidator = require("./classical-ml-workspace-validator.cjs");

const integer = (minimum, maximum) => ({ type: "integer", minimum, maximum });
const number = (minimum, maximum, options = {}) => ({ type: "number", minimum, maximum, ...options });
const string = (maximum, minimum = 0, options = {}) => ({ type: "string", minLength: minimum, maxLength: maximum, ...options });
const enumeration = (...values) => ({ enum: values });
const array = (items, minimum, maximum, options = {}) => ({ type: "array", items, minItems: minimum, maxItems: maximum, ...options });
const object = (properties, required = Object.keys(properties)) => ({
  type: "object", properties, required, additionalProperties: false,
});
const constant = (value) => ({ const: value });
const alternatives = (...oneOf) => ({ oneOf });

const diffusionOptions = object({
  steps: integer(8, 100),
  betaStart: { type: "number", const: 0.02 },
  betaEnd: number(0.02, 0.5, { exclusiveMaximum: true }),
  sampleCount: integer(64, 512),
  seed: integer(0, 2_147_483_647),
});

const flowMatchingOptions = object({
  targetId: enumeration("two-blobs", "shifted-blob"),
  particleCount: integer(32, 512),
  steps: integer(8, 64),
  method: enumeration("euler", "midpoint"),
  seed: integer(0, 9_999),
  });

const forecastConfig = object({
  length: integer(48, 240),
  period: integer(2, 24),
  trainingFraction: number(0.6, 0.85),
  seed: integer(0, 2_147_483_647),
  level: number(-1000, 1000),
  trendPerStep: number(-20, 20),
  seasonalAmplitude: number(0, 100),
  noiseStd: number(0, 50),
});

const gridConfig = object({
  width: integer(2, 10),
  height: integer(2, 10),
  start: integer(0, 99),
  goal: integer(0, 99),
  obstacles: array(integer(0, 99), 0, 96, { uniqueItems: true }),
  slipProbability: number(0, 0.75),
  stepReward: { type: "number" },
  goalReward: { type: "number" },
  discount: number(0, 1),
});

const validateGridworldLayout = (value) => {
  const config = value?.config;
  if (!config) return false;
  const cellCount = config.width * config.height;
  return Number.isInteger(cellCount) && cellCount <= 100
    && config.start < cellCount && config.goal < cellCount
    && config.start !== config.goal
    && config.obstacles.every((cell) => cell < cellCount && cell !== config.start && cell !== config.goal);
};

const validateInfoTheoryWeights = (value) => {
  const hasPositive = (weights) => Array.isArray(weights)
    && weights.some((weight) => typeof weight === "number" && weight > 0);
  return hasPositive(value?.p) && hasPositive(value?.q);
};

const validateBinomialThreshold = (value) => Number.isInteger(value?.k)
  && Number.isInteger(value?.n) && value.k >= 0 && value.k <= value.n;

const validateMutualInformationJoint = (value) => Array.isArray(value?.joint)
  && value.joint.flat().some((weight) => typeof weight === "number" && weight > 0);

const trainingOptions = object({
  interactionBudget: integer(0, 5000),
  alpha: number(0.01, 1),
  epsilon: number(0, 1),
  maxEpisodeSteps: integer(1, 100),
  seed: integer(0, 2_147_483_647),
});

const comparisonOptions = object({
  interactionBudget: integer(0, 5000),
  alpha: number(0.01, 1),
  epsilon: number(0, 1),
  maxEpisodeSteps: integer(1, 100),
  seeds: array(integer(0, 2_147_483_647), 4, 4, { uniqueItems: true }),
  evaluationEpisodes: integer(1, 100),
});

const transformerMicroscopeConfig = alternatives(...[1, 2, 3, 4].map((rank) => object({
  prompt: string(120, 1, { pattern: "\\S" }),
  factors: object({
    A: array(array(number(-4, 4), rank, rank), 4, 4),
    B: array(array(number(-4, 4), 4, 4), rank, rank),
    alpha: number(0, 8),
  }),
})));
const pipelineRequest = (classifier, hyperparameters) => object({
  operation: constant("pipeline"),
  dataset_kind: enumeration("signal", "null"),
  n_samples: integer(120, 1000),
  n_features: integer(8, 64),
  scaler: enumeration("standard", "robust", "minmax"),
  select_features: integer(1, 68),
  pca_components: integer(0, 68),
  classifier: constant(classifier),
  hyperparameters: object(hyperparameters, []),
  leakage: { type: "boolean" },
  random_state: constant(42),
});
const uploadedPipelineRequest = (classifier, hyperparameters) => object({
  operation: constant("uploaded-pipeline"),
  source_format: enumeration("csv", "tsv", "txt", "json"),
  X: array(array(alternatives({ type: "number" }, { type: "null" }), 2, 10), 120, 1000),
  y: array(integer(0, 1), 120, 1000),
  feature_names: array(string(128, 1), 2, 10, { uniqueItems: true }),
  target_name: string(128, 1),
  class_names: array(string(128, 1), 2, 2, { uniqueItems: true }),
  source_sha256: string(64, 64, { pattern: "^[a-f0-9]{64}$" }),
  row_ids: array(string(70, 66, { pattern: "^[a-f0-9]{64}:[0-9]{1,5}$" }), 120, 1000, { uniqueItems: true }),
  source_row_count: integer(120, 10000),
  excluded_row_count: integer(0, 9880),
  excluded_blank_target_count: integer(0, 9880),
  excluded_invalid_feature_row_count: integer(0, 9880),
  missing_feature_cell_count: integer(0, 10000),
  scaler: enumeration("standard", "robust", "minmax"),
  select_features: integer(1, 10),
  pca_components: integer(0, 10),
  classifier: constant(classifier),
  hyperparameters: object(hyperparameters, []),
  random_state: constant(42),
});

const CONFIG_SCHEMAS = Object.freeze({
  "classical-ml-workspace": Object.freeze({
    version: 1,
    // The operation discriminator is declarative here; the shared semantic
    // validator below owns the strict per-operation keys, shapes, and bounds.
    schema: {
      type: "object",
      properties: { operation: enumeration(...classicalMlWorkspaceValidator.operations) },
      additionalProperties: true,
    },
    validate(value) {
      try {
        classicalMlWorkspaceValidator.validate(value);
        return true;
      } catch {
        return false;
      }
    },
  }),
  "agent-guardrails": Object.freeze({
    version: 1,
    schema: object({
      sessionId: string(36, 36, { pattern: "^[0-9a-f-]{36}$" }),
      requestId: integer(1, 2_147_483_647),
      expectedStateVersion: integer(0, 2_147_483_647),
      action: alternatives(
        object({ type: constant("discover") }),
        object({ type: constant("tools/list") }),
        object({ type: constant("resources/list") }),
        object({ type: constant("resources/read"), uri: constant("demo://agent/untrusted-note") }),
        object({ type: constant("tools/call"), name: constant("read_policy_card"), arguments: object({}) }),
        object({ type: constant("tools/call"), name: constant("save_demo_draft"), arguments: object({ text: string(160) }) }),
        object({ type: constant("prompt-injection") }),
        object({ type: constant("approval/decision"), approvalId: string(36, 36, { pattern: "^[0-9a-f-]{36}$" }), decision: enumeration("approve", "deny") }),
      ),
    }),
  }),
  "agent-workflow": Object.freeze({
    version: 1,
    schema: object({ query: string(180, 1, { pattern: "\\S" }) }),
  }),
  "agent-evaluation": Object.freeze({
    version: 1,
    schema: object({}),
  }),
  "neural-network": Object.freeze({
    version: 1,
    schema: object({ config: object({
      hiddenUnits: integer(2, 16),
      epochs: integer(10, 200),
      batchSize: integer(4, 64),
      learningRate: number(0.001, 0.3),
      optimizer: enumeration("adam", "sgd"),
      seed: integer(0, 4_294_967_295),
      sampleCount: integer(40, 512),
    }) }),
  }),
  "pipeline-engineering": Object.freeze({
    version: 1,
    schema: alternatives(
      pipelineRequest("logistic-regression", { C: number(0, 1000, { exclusiveMinimum: true }) }),
      pipelineRequest("decision-tree", { max_depth: integer(1, 20) }),
      pipelineRequest("random-forest", { n_estimators: integer(1, 100) }),
      uploadedPipelineRequest("logistic-regression", { C: number(0, 1000, { exclusiveMinimum: true }) }),
      uploadedPipelineRequest("decision-tree", { max_depth: integer(1, 20) }),
      uploadedPipelineRequest("random-forest", { n_estimators: integer(1, 100) }),
    ),
  }),
  "logistic-regression": Object.freeze({
    version: 1,
    schema: object({
      algorithm: constant("logistic-regression"),
      dataset_name: constant("blobs"),
      hyperparameters: object({ C: number(0, 10_000, { exclusiveMinimum: true }) }),
      noise: number(0, 5),
      n_samples: integer(10, 1000),
      resolution: integer(20, 120),
    }),
  }),
  "generative-diffusion": Object.freeze({
    version: 1,
    schema: object({ options: diffusionOptions }),
  }),
  "flow-matching": Object.freeze({
    version: 1,
    schema: object({ options: flowMatchingOptions }),
  }),
  vectors: Object.freeze({
    version: 1,
    schema: object({
      vectorA: array(number(-5, 5), 2, 2),
      vectorB: array(number(-5, 5), 2, 2),
    }),
  }),
  matrices: Object.freeze({
    version: 1,
    schema: object({
      matrix: array(array(number(-3, 3), 2, 2), 2, 2),
      vector: array(number(-5, 5), 2, 2),
    }),
  }),
  "matrix-svd": Object.freeze({
    version: 1,
    schema: object({
      matrix: array(array(number(-3, 3), 2, 2), 2, 2),
    }),
  }),
  "info-theory": Object.freeze({
    version: 1,
    validate: validateInfoTheoryWeights,
    schema: object({
      p: array(number(0, 10), 4, 4),
      q: array(number(0, 10), 4, 4),
    }),
  }),
  bayes: Object.freeze({
    version: 1,
    schema: object({
      prevalence: number(0.001, 0.999),
      sensitivity: number(0, 1),
      specificity: number(0, 1),
    }),
  }),
  "chain-rule": Object.freeze({
    version: 1,
    schema: object({
      x: number(-5, 5),
      w: number(-5, 5),
      b: number(-5, 5),
      target: number(-5, 5),
      lr: number(0, 1),
      activation: enumeration("identity", "sigmoid", "tanh", "relu"),
    }),
  }),
  "discrete-probability": Object.freeze({
    version: 1,
    validate: validateBinomialThreshold,
    schema: object({
      n: integer(1, 30),
      p: number(0.01, 0.99),
      k: integer(0, 30),
    }),
  }),
  derivatives: Object.freeze({
    version: 1,
    schema: object({
      a: number(-3, 3),
      b: number(-3, 3),
      c: number(-3, 3),
      d: number(-3, 3),
      x: number(-3, 3),
    }),
  }),
  "span-bases": Object.freeze({
    version: 1,
    schema: object({
      a: array(number(-5, 5), 2, 2),
      b: array(number(-5, 5), 2, 2),
      alpha: number(-3, 3),
      beta: number(-3, 3),
      target: array(number(-5, 5), 2, 2),
    }),
  }),
  "sampling-statistics": Object.freeze({
    version: 1,
    schema: object({
      mean: number(-5, 5),
      stdDev: number(0.1, 5),
      sampleSize: integer(2, 200),
      seed: integer(0, 9_999),
    }),
  }),
  optimization: Object.freeze({
    version: 1,
    schema: object({
      a: number(0.1, 10),
      b: number(0.1, 10),
      startX: number(-3, 3),
      startY: number(-3, 3),
      method: enumeration("gd", "momentum", "adam"),
      lr: number(0.001, 2),
      steps: integer(1, 200),
    }),
  }),
  "mutual-information": Object.freeze({
    version: 1,
    validate: validateMutualInformationJoint,
    schema: object({
      joint: array(array(number(0, 10), 3, 3), 3, 3),
    }),
  }),
  "multivariable-calculus": Object.freeze({
    version: 1,
    schema: object({
      a: number(-3, 3),
      b: number(-3, 3),
      c: number(-3, 3),
      d: number(-3, 3),
      e: number(-3, 3),
      x: number(-3, 3),
      y: number(-3, 3),
      thetaDeg: number(0, 360),
    }),
  }),
  forecasting: Object.freeze({
    version: 1,
    schema: alternatives(
      object({ operation: constant("forecast"), config: forecastConfig }),
      object({
        operation: constant("anomaly"),
        config: forecastConfig,
        series: array(number(-10_000, 10_000), 48, 240),
        threshold: number(1, 10),
        impulseMagnitude: number(1, 1000),
      }),
    ),
  }),
  "reinforcement-learning": Object.freeze({
    version: 1,
    validate: validateGridworldLayout,
    schema: alternatives(
      object({
        operation: constant("train"),
        algorithm: enumeration("q-learning", "sarsa"),
        config: gridConfig,
        options: trainingOptions,
      }),
      object({
        operation: constant("compare"),
        config: gridConfig,
        options: comparisonOptions,
      }),
    ),
  }),
  retrieval: Object.freeze({
    version: 1,
    schema: object({
      operation: constant("retrieve"),
      queryId: enumeration("overlap", "bm25", "metrics", "split-evidence", "custom"),
      customQuery: string(240),
      chunkSize: integer(240, 760),
      overlap: integer(0, 180),
      topK: integer(1, 5),
      topic: enumeration("all", "chunking", "ranking", "evaluation", "context", "filtering"),
      k1: number(0.2, 3),
      b: number(0, 1),
      graphDepth: integer(1, 3),
    }),
  }),
  "text-generation": Object.freeze({
    version: 1,
    schema: object({
      prompt: string(120, 1),
      options: object({
        mode: enumeration("greedy", "sample"),
        seed: integer(0, 2_147_483_647),
        temperature: number(0.1, 2),
        topK: { enum: [null, 1, 2, 3, 4, 5, 6] },
        topP: number(0.05, 1),
        repetitionPenalty: number(1, 4),
        maxNewTokens: integer(1, 6),
      }),
    }),
  }),
  "tokenizer-position": Object.freeze({
    version: 1,
    schema: object({
      corpus: string(2048),
      input: string(512),
      mergeCount: integer(0, 32),
      position: integer(0, 24),
      selectedTokenId: { type: ["integer", "null"], minimum: 0, maximum: 287 },
    }),
  }),
  "transformer-microscope": Object.freeze({
    version: 1,
    schema: transformerMicroscopeConfig,
  }),
  "computer-vision": Object.freeze({
    version: 1,
    schema: object({
      operation: constant("preview"),
      kernel: enumeration("edge-x", "edge-y", "blur", "identity"),
      stride: enumeration(1, 2),
      threshold: integer(0, 255),
    }),
  }),
  "inference-efficiency": Object.freeze({
    version: 1,
    schema: object({ config: object({
      hiddenSize: integer(32, 4096),
      layers: integer(1, 96),
      queryHeads: integer(1, 64),
      kvHeads: integer(1, 64),
      batchSize: integer(1, 16),
      promptTokens: integer(1, 8192),
      generatedTokens: integer(1, 512),
      vocabularySize: integer(16, 200_000),
      ffnMultiplier: integer(2, 8),
      tileSize: integer(8, 256),
    }) }),
  }),
});

function matchesSchema(schema, value) {
  if (!schema || typeof schema !== "object") return false;
  if (Array.isArray(schema.oneOf)) return schema.oneOf.filter((variant) => matchesSchema(variant, value)).length === 1;
  if (Object.hasOwn(schema, "const") && value !== schema.const) return false;
  if (Array.isArray(schema.enum) && !schema.enum.some((candidate) => Object.is(candidate, value))) return false;

  const types = Array.isArray(schema.type) ? schema.type : schema.type ? [schema.type] : [];
  if (types.length && !types.some((type) => {
    if (type === "null") return value === null;
    if (type === "array") return Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype;
    if (type === "object") return typeof value === "object" && value !== null && !Array.isArray(value)
      && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);
    if (type === "integer") return Number.isInteger(value);
    if (type === "number") return typeof value === "number" && Number.isFinite(value);
    return typeof value === type;
  })) return false;

  if (typeof value === "number") {
    if (!Number.isFinite(value) || (schema.type === "integer" && !Number.isInteger(value))) return false;
    if (schema.minimum !== undefined && (schema.exclusiveMinimum ? value <= schema.minimum : value < schema.minimum)) return false;
    if (schema.maximum !== undefined && (schema.exclusiveMaximum ? value >= schema.maximum : value > schema.maximum)) return false;
  }
  if (typeof value === "string") {
    if (schema.minLength !== undefined && value.length < schema.minLength) return false;
    if (schema.maxLength !== undefined && value.length > schema.maxLength) return false;
    if (schema.pattern !== undefined && !new RegExp(schema.pattern, "u").test(value)) return false;
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) return false;
    if (schema.maxItems !== undefined && value.length > schema.maxItems) return false;
    if (schema.uniqueItems && new Set(value).size !== value.length) return false;
    // Array iteration helpers skip holes. Reject sparse arrays so a request
    // can't pass validation in memory but change shape when JSON-serialized.
    for (let index = 0; index < value.length; index++) {
      if (!Object.hasOwn(value, index)) return false;
      if (schema.items && !matchesSchema(schema.items, value[index])) return false;
    }
  }
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    const properties = schema.properties ?? {};
    const required = schema.required ?? [];
    if (required.some((key) => !Object.hasOwn(value, key))) return false;
    if (schema.additionalProperties === false && Object.keys(value).some((key) => !Object.hasOwn(properties, key))) return false;
    for (const [key, propertySchema] of Object.entries(properties)) {
      if (Object.hasOwn(value, key) && !matchesSchema(propertySchema, value[key])) return false;
    }
  }
  return true;
}

function validateLabConfig(moduleId, version, value) {
  const entry = CONFIG_SCHEMAS[moduleId];
  if (!entry) return { valid: false, reason: `No executable config schema is registered for ${moduleId}.` };
  if (version !== entry.version) return { valid: false, reason: `Config schema version ${version} is unsupported for ${moduleId}; expected ${entry.version}.` };
  if (!matchesSchema(entry.schema, value)) return { valid: false, reason: `The request does not match the version ${entry.version} config schema for ${moduleId}.` };
  if (entry.validate && !entry.validate(value)) return { valid: false, reason: `The request does not satisfy the version ${entry.version} semantic constraints for ${moduleId}.` };
  return { valid: true, version: entry.version };
}

module.exports = { CONFIG_SCHEMAS, validateLabConfig };
