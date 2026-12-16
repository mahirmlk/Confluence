/**
 * Guided learning paths (LEARN-01): ordered steps over shipped lessons,
 * labs and paper pages, with local-only step completion. Paths never gate
 * content — every step is directly linkable regardless of progress.
 */

export const LEARNING_PATHS_VERSION = 1;
export const LEARNING_PATHS_PROGRESS_KEY = "confluence.learn.paths.v1";

export const LEARNING_PATHS = Object.freeze([
  Object.freeze({
    id: "ml-from-scratch",
    title: "ML from scratch",
    summary: "Score → probability → fitted classifier → held-out evidence, the order the product itself computes in.",
    steps: Object.freeze([
      { id: "ml-sigmoid", title: "From score to probability (guided lesson)", href: "/learn", kind: "lesson", blurb: "Sigmoid, threshold, graded challenge with local progress." },
      { id: "ml-vectors", title: "Vectors and similarity", href: "/labs/foundations/vectors", kind: "lab", blurb: "Dot product, cosine, projection — the geometry under linear scores." },
      { id: "ml-derivatives", title: "Derivatives and calculus", href: "/labs/foundations/derivatives", kind: "lab", blurb: "Tangents and critical points behind gradient-based fitting." },
      { id: "ml-chain-rule", title: "Chain rule and autodiff", href: "/labs/foundations/chain-rule", kind: "lab", blurb: "Forward values, backward local gradients, finite-difference checks." },
      { id: "ml-logistic-lab", title: "Logistic regression lab", href: "/labs/ml/logistic-regression", kind: "lab", blurb: "The lesson's formula fitted to data, with interpretation." },
      { id: "ml-app", title: "ML lab held-out runs", href: "/app", kind: "lab", blurb: "Train on train splits only; read held-out metrics and save runs." },
      { id: "ml-workspace", title: "Workspace and experiments", href: "/workspace", kind: "tool", blurb: "Lineage, baselines, and comparisons over your saved runs." },
    ]),
  }),
  Object.freeze({
    id: "neural-networks",
    title: "Neural networks",
    summary: "Transformations → optimization → building and training small networks, then residuals.",
    steps: Object.freeze([
      { id: "nn-matrices", title: "Matrices and transformations", href: "/labs/foundations/matrices", kind: "lab", blurb: "Grid deformation, determinant, eigensystems — linear layers made visible." },
      { id: "nn-multivariable", title: "Multivariable calculus", href: "/labs/foundations/multivariable-calculus", kind: "lab", blurb: "Partials, gradients, Hessians on a two-variable quadratic." },
      { id: "nn-optimization", title: "Optimization contours", href: "/labs/foundations/optimization", kind: "lab", blurb: "GD, momentum, Adam races with stability limits." },
      { id: "nn-lab", title: "Neural lab (builder, race, sequences)", href: "/labs/neural", kind: "lab", blurb: "Train XOR builders, race optimizers, unroll RNN/LSTM/GRU states." },
      { id: "nn-resnet-paper", title: "ResNet paper page", href: "/research/resnet", kind: "paper", blurb: "Degradation and residual gradients, computed live." },
    ]),
  }),
  Object.freeze({
    id: "modern-llms",
    title: "Modern LLMs",
    summary: "Tokens → attention → embeddings → adaptation → preference optimization, each with a runnable surface.",
    steps: Object.freeze([
      { id: "llm-tokenizer", title: "Tokenizer and positions", href: "/labs/tokenizer", kind: "lab", blurb: "Byte-BPE merges and position encodings on real tokenization." },
      { id: "llm-transformer", title: "Transformer microscope", href: "/labs/transformer", kind: "lab", blurb: "One causal block computed step by step; embeddings, SFT/DPO sections." },
      { id: "llm-attention-paper", title: "Attention paper page", href: "/research/attention", kind: "paper", blurb: "Masked attention computed from the teaching fixture." },
      { id: "llm-lora-paper", title: "LoRA paper page", href: "/research/lora", kind: "paper", blurb: "Low-rank updates with exact factorization and parameter accounting." },
      { id: "llm-sampling", title: "Token sampling lesson", href: "/labs/text-generation", kind: "lab", blurb: "Seeded sampling over the fixture's next-token distribution." },
      { id: "llm-efficiency", title: "Inference efficiency", href: "/labs/inference-efficiency", kind: "lab", blurb: "KV-cache and precision accounting (analytic, labeled)." },
      { id: "llm-dpo-paper", title: "DPO paper page", href: "/research/dpo", kind: "paper", blurb: "Preference objective arithmetic from log-ratios." },
    ]),
  }),
  Object.freeze({
    id: "rag-engineering",
    title: "RAG engineering",
    summary: "Chunk → retrieve → rerank → cite, with refusal when evidence is weak.",
    steps: Object.freeze([
      { id: "rag-retrieval", title: "Retrieval lab", href: "/labs/retrieval", kind: "lab", blurb: "Chunking with offsets, BM25, reranking, extractive cited answers." },
      { id: "rag-ingestion", title: "Your documents", href: "/labs/retrieval/ingestion", kind: "tool", blurb: "Ingest local documents with an explicit deletion lifecycle." },
      { id: "rag-evals", title: "Evaluation Studio", href: "/evals", kind: "tool", blurb: "Suite adaptation, failing cases, regression gates." },
      { id: "rag-workspace", title: "Workspace", href: "/workspace", kind: "tool", blurb: "Saved runs and experiments behind every retrieval claim." },
    ]),
  }),
  Object.freeze({
    id: "agent-reliability",
    title: "Agent reliability",
    summary: "Traces → guardrails → evaluation suites → grounded explanations.",
    steps: Object.freeze([
      { id: "agent-workflow", title: "Agent workflow lab", href: "/labs/agents", kind: "lab", blurb: "Bounded lookup workflow with trace, replay, cancel." },
      { id: "agent-guardrails", title: "MCP and guardrails lab", href: "/labs/agents/guardrails", kind: "lab", blurb: "Policy decisions on untrusted content (teaching sandbox, labeled)." },
      { id: "agent-eval", title: "Agent evaluation lab", href: "/labs/agent-evaluation", kind: "lab", blurb: "Fixed suite with regression gate over agent traces." },
      { id: "agent-copilot", title: "Grounded Copilot", href: "/labs/copilot", kind: "tool", blurb: "Provider-off explanations grounded in recorded fields only." },
    ]),
  }),
  Object.freeze({
    id: "model-evaluation",
    title: "Model evaluation",
    summary: "Suites → autopsy → comparison → gates: evidence discipline over leaderboards.",
    steps: Object.freeze([
      { id: "eval-studio", title: "Evaluation Studio", href: "/evals", kind: "tool", blurb: "Coverage, macro metrics, failing-case drilldown, regression gates." },
      { id: "eval-app", title: "ML lab + Model Autopsy", href: "/app", kind: "lab", blurb: "Held-out autopsy artifacts that feed the studio." },
      { id: "eval-workspace", title: "Workspace comparisons", href: "/workspace", kind: "tool", blurb: "Baseline vs candidate with changed-parameter tables." },
      { id: "eval-forecasting", title: "Forecasting lab", href: "/labs/forecasting", kind: "lab", blurb: "Walk-forward validation and measured interval coverage." },
    ]),
  }),
]);

const ALL_STEP_IDS = new Set(LEARNING_PATHS.flatMap((path) => path.steps.map((step) => step.id)));

export function validateLearningPaths(paths = LEARNING_PATHS) {
  if (!Array.isArray(paths) || paths.length === 0) throw new RangeError("Learning paths must be a non-empty array.");
  const pathIds = new Set();
  const stepIds = new Set();
  for (const path of paths) {
    if (!path || typeof path.id !== "string" || !path.id || pathIds.has(path.id)) {
      throw new RangeError("Each path needs a unique non-empty id.");
    }
    pathIds.add(path.id);
    if (!Array.isArray(path.steps) || path.steps.length === 0) {
      throw new RangeError(`Path ${path.id} needs at least one step.`);
    }
    for (const step of path.steps) {
      if (!step || typeof step.id !== "string" || !step.id || stepIds.has(step.id)) {
        throw new RangeError(`Path ${path.id} has a missing or duplicate step id.`);
      }
      stepIds.add(step.id);
      if (typeof step.href !== "string" || !step.href.startsWith("/")) {
        throw new RangeError(`Step ${step.id} href must be an in-app path starting with /.`);
      }
    }
  }
  return true;
}

export function emptyPathProgress() {
  return { version: LEARNING_PATHS_VERSION, completed: {} };
}

export function validatePathProgress(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  if (value.version !== LEARNING_PATHS_VERSION || !value.completed || typeof value.completed !== "object" || Array.isArray(value.completed)) {
    return null;
  }
  const completed = {};
  for (const [stepId, done] of Object.entries(value.completed)) {
    if (ALL_STEP_IDS.has(stepId) && done === true) completed[stepId] = true;
  }
  return { version: LEARNING_PATHS_VERSION, completed };
}

export function readPathProgress(storage) {
  try {
    const raw = storage?.getItem(LEARNING_PATHS_PROGRESS_KEY);
    if (!raw) return emptyPathProgress();
    return validatePathProgress(JSON.parse(raw)) ?? emptyPathProgress();
  } catch {
    return emptyPathProgress();
  }
}

export function writePathProgress(storage, progress) {
  const validated = validatePathProgress(progress);
  if (!validated) return false;
  try {
    storage.setItem(LEARNING_PATHS_PROGRESS_KEY, JSON.stringify(validated));
    return true;
  } catch {
    return false;
  }
}

export function togglePathStep(progress, stepId) {
  if (!ALL_STEP_IDS.has(stepId)) throw new RangeError(`Unknown learning-path step "${String(stepId)}".`);
  const current = validatePathProgress(progress) ?? emptyPathProgress();
  const completed = { ...current.completed };
  if (completed[stepId]) delete completed[stepId];
  else completed[stepId] = true;
  return { version: LEARNING_PATHS_VERSION, completed };
}

export function clearPathProgress(storage) {
  try {
    storage.removeItem(LEARNING_PATHS_PROGRESS_KEY);
    return true;
  } catch {
    return false;
  }
}

/** Completion summary for one path; nextStep is the first incomplete step (or null). */
export function pathProgress(path, progress) {
  const completed = validatePathProgress(progress)?.completed ?? {};
  const done = path.steps.filter((step) => completed[step.id]).length;
  const nextStep = path.steps.find((step) => !completed[step.id]) ?? null;
  return {
    done,
    total: path.steps.length,
    percent: path.steps.length === 0 ? 0 : Math.round((done / path.steps.length) * 100),
    complete: done === path.steps.length,
    nextStep,
  };
}
