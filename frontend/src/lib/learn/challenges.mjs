import {
  assembleContext,
  buildChunkIndex,
  evaluateRetrieval,
  searchBM25,
} from "@confluence/retrieval-core/core";
import { corpus, guidedQueries } from "@confluence/retrieval-core/corpus";
import { McpGuardrailSandbox } from "@confluence/agent-core/guardrails";

/**
 * Graded challenges (§7.5) with computed — never claimed — results.
 * Each grader recomputes metrics from its fixture; a pass means the
 * learner's chosen controls satisfy stated criteria on that computation.
 * Completion is recorded locally only when the grader passes.
 */

export const CHALLENGES_PROGRESS_KEY = "confluence.learn.challenges.v1";
export const CHALLENGES_VERSION = 1;

export const CHALLENGE_IDS = Object.freeze([
  "imbalanced-threshold",
  "retrieval-budget",
  "gradient-regime",
  "distribution-shift",
  "fix-overfit-tree",
  "inference-optimization",
  "repair-failing-agent",
  "build-evaluation-suite",
  "training-stabilization",
]);

/* ---------------- Challenge 1: imbalanced threshold ---------------- */

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seeded fraud-like scores: 10% positives, overlapping score distributions. */
export function makeImbalanceFixture(seed = 42, count = 400) {
  const random = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(random(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
  };
  return Array.from({ length: count }, () => {
    const label = random() < 0.1 ? 1 : 0;
    const score = Math.max(0.01, Math.min(0.99, gauss() * 0.18 + (label ? 0.65 : 0.35)));
    return { score, label };
  });
}

export const IMBALANCE_CRITERIA = Object.freeze({ minRecall: 0.75, minPrecision: 0.3 });

export function gradeThresholdChallenge(threshold, criteria = IMBALANCE_CRITERIA, fixture = makeImbalanceFixture()) {
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new RangeError("Threshold must be between 0 and 1.");
  }
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const row of fixture) {
    const predicted = row.score >= threshold ? 1 : 0;
    if (predicted === 1 && row.label === 1) tp += 1;
    else if (predicted === 1) fp += 1;
    else if (row.label === 1) fn += 1;
    else tn += 1;
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const pass = recall >= criteria.minRecall && precision >= criteria.minPrecision;
  return {
    threshold, tp, fp, fn, tn, precision, recall, pass,
    criteria,
    message: pass
      ? `Pass: recall ${(recall * 100).toFixed(1)}% ≥ ${(criteria.minRecall * 100).toFixed(0)}% and precision ${(precision * 100).toFixed(1)}% ≥ ${(criteria.minPrecision * 100).toFixed(0)}% at threshold ${threshold.toFixed(2)} (TP ${tp}, FP ${fp}, FN ${fn}). Accuracy would hide the ${fn} missed positives — the pair of rates does not.`
      : `Not yet: recall ${(recall * 100).toFixed(1)}% (need ≥ ${(criteria.minRecall * 100).toFixed(0)}%), precision ${(precision * 100).toFixed(1)}% (need ≥ ${(criteria.minPrecision * 100).toFixed(0)}%). Lower the threshold to catch more positives; raise it to cut false alarms — the criteria force both.`,
  };
}

/** Smallest/largest passing thresholds on a 0.01 grid, for hints/solutions. */
export function passingThresholdRange(criteria = IMBALANCE_CRITERIA, fixture = makeImbalanceFixture()) {
  const passing = [];
  for (let t = 0.05; t <= 0.9501; t += 0.01) {
    if (gradeThresholdChallenge(Math.round(t * 100) / 100, criteria, fixture).pass) passing.push(Math.round(t * 100) / 100);
  }
  return passing.length ? { min: passing[0], max: passing.at(-1), count: passing.length } : null;
}

/* ---------------- Challenge 2: retrieval within budget ---------------- */

export const RETRIEVAL_CHALLENGE_QUERY_ID = "split-evidence";
export const RETRIEVAL_CRITERIA = Object.freeze({ minRecallAtK: 0.66, minRelevantInContext: 2 });

export function evaluateRetrievalChallenge({ topK = 4, budget = 1200, compress = true } = {}) {
  const guided = guidedQueries.find((q) => q.id === RETRIEVAL_CHALLENGE_QUERY_ID);
  if (!guided) throw new Error("Split-evidence guided query missing from the corpus fixture.");
  if (!Number.isInteger(topK) || topK < 1 || topK > 6) throw new RangeError("Top-k must be an integer from 1 to 6.");
  if (!Number.isInteger(budget) || budget < 200 || budget > 4000) throw new RangeError("Budget must be between 200 and 4000 tokens.");
  const chunks = buildChunkIndex(corpus, {});
  const search = searchBM25(chunks, guided.query, { topK });
  const metrics = evaluateRetrieval(search.results, guided.relevantDocumentIds, topK);
  const context = assembleContext(
    search.results.map((row) => ({ chunk: row.chunk, score: row.score })),
    { budget, query: guided.query, compress },
  );
  const documentsInContext = [...new Set(context.selected.map((entry) => entry.candidate.chunk.documentId))];
  const relevantInContext = guided.relevantDocumentIds.filter((id) => documentsInContext.includes(id)).length;
  const pass = (metrics?.recallAtK ?? 0) >= RETRIEVAL_CRITERIA.minRecallAtK
    && relevantInContext >= RETRIEVAL_CRITERIA.minRelevantInContext
    && context.used <= budget;
  return {
    query: guided.query,
    topK,
    budget,
    compress,
    recallAtK: metrics?.recallAtK ?? 0,
    precisionAtK: metrics?.precisionAtK ?? 0,
    relevantInContext,
    relevantTotal: guided.relevantDocumentIds.length,
    documentsInContext,
    usedTokens: context.used,
    pass,
    criteria: RETRIEVAL_CRITERIA,
    message: pass
      ? `Pass: recall@${topK} ${((metrics?.recallAtK ?? 0) * 100).toFixed(0)}% with ${relevantInContext} relevant documents inside a ${budget}-token context (${context.used} used).`
      : `Not yet: recall@${topK} ${((metrics?.recallAtK ?? 0) * 100).toFixed(0)}% (need ≥ 66%), ${relevantInContext} relevant documents in context (need ≥ 2). Raise top-k to widen recall and the budget (or compression) to fit the extra evidence.`,
  };
}

/* ---------------- Challenge 3: gradient regime ---------------- */

export function gradientFactor(depth, gain) {
  if (!Number.isInteger(depth) || depth < 1 || depth > 40) throw new RangeError("Depth must be an integer from 1 to 40.");
  if (!Number.isFinite(gain) || gain < 0.5 || gain > 1.5) throw new RangeError("Per-layer gain must be between 0.5 and 1.5.");
  return gain ** depth;
}

export function gradientRegime(depth, gain) {
  const factor = gradientFactor(depth, gain);
  if (factor < 0.01) return "vanishing";
  if (factor > 100) return "exploding";
  return "stable";
}

export const GRADIENT_CLIP_PRESETS = Object.freeze([null, 0.1, 1, 10]);

export function gradeGradientChallenge({ depth, gain, regime, clip }) {
  const factor = gradientFactor(depth, gain);
  const actual = gradientRegime(depth, gain);
  if (!["vanishing", "stable", "exploding"].includes(regime)) {
    throw new RangeError("Regime must be vanishing, stable, or exploding.");
  }
  if (!GRADIENT_CLIP_PRESETS.includes(clip)) throw new RangeError("Clip must be one of the presets (null, 0.1, 1, 10).");
  const effective = clip === null ? factor : Math.min(factor, clip);
  const regimeCorrect = regime === actual;
  const clipCorrect = factor <= 1 || (clip !== null && clip <= 1);
  const pass = regimeCorrect && clipCorrect;
  return {
    depth, gain, factor, actualRegime: actual, effectiveFactor: effective, clip, pass,
    message: pass
      ? `Pass: ${gain.toFixed(2)}^${depth} = ${factor.toExponential(2)} is ${actual}, and clipping at ${clip === null ? "none" : clip} keeps the effective step ≤ 1 (${effective.toExponential(2)}).`
      : !regimeCorrect
        ? `Regime wrong: ${gain.toFixed(2)}^${depth} = ${factor.toExponential(2)} is ${actual}, not ${regime}. Below 0.01 vanishes, above 100 explodes.`
        : `Regime right (${actual}) but unclipped: |factor| = ${factor.toExponential(2)} > 1 — choose a clip of 1 or 0.1 to bound the step.`,
  };
}

/* ---------------- Challenge 4: distribution shift ---------------- */

function makeGaussian(random) {
  return () => {
    const u = Math.max(random(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
  };
}

const sigmoid01 = (z) => 1 / (1 + Math.exp(-z));

/**
 * Seeded train/serving samples. Serving either follows the training
 * distribution ("none") or the same P(y|x) under a shifted feature
 * distribution ("covariate"): P(x) moves, the labeling rule does not.
 */
export function makeShiftFixture(kind = "covariate", seed = 42, count = 400) {
  if (!["covariate", "none"].includes(kind)) throw new RangeError('Shift kind must be "covariate" or "none".');
  const random = mulberry32(seed);
  const gauss = makeGaussian(random);
  const draw = (mean) => {
    const x = gauss() + mean;
    return { x, label: random() < sigmoid01(2 * x) ? 1 : 0 };
  };
  const train = Array.from({ length: count }, () => draw(0));
  const serving = Array.from({ length: count }, () => draw(kind === "covariate" ? 1.5 : 0));
  return { train, serving };
}

export const SHIFT_CRITERIA = Object.freeze({ psiAlarm: 0.25, labelDeltaAlarm: 0.15 });

/** Brute-force PSI over 10 equal-width bins from the training range. */
export function computeShiftStats(fixture) {
  const xs = fixture.train.map((row) => row.x);
  const lo = Math.min(...xs);
  const hi = Math.max(...xs);
  const width = (hi - lo) / 10;
  const binOf = (x) => Math.max(0, Math.min(9, Math.floor((x - lo) / width)));
  const trainCounts = new Array(10).fill(0);
  const servingCounts = new Array(10).fill(0);
  for (const row of fixture.train) trainCounts[binOf(row.x)] += 1;
  for (const row of fixture.serving) servingCounts[binOf(row.x)] += 1;
  let psi = 0;
  for (let i = 0; i < 10; i += 1) {
    const a = Math.max(trainCounts[i] / fixture.train.length, 1e-4);
    const b = Math.max(servingCounts[i] / fixture.serving.length, 1e-4);
    psi += (a - b) * Math.log(a / b);
  }
  const trainLabelRate = fixture.train.filter((r) => r.label === 1).length / fixture.train.length;
  const servingLabelRate = fixture.serving.filter((r) => r.label === 1).length / fixture.serving.length;
  const labelDelta = Math.abs(servingLabelRate - trainLabelRate);
  const diagnosis = psi >= SHIFT_CRITERIA.psiAlarm ? "covariate shift" : labelDelta >= SHIFT_CRITERIA.labelDeltaAlarm ? "label shift" : "no shift";
  return { psi, labelDelta, trainLabelRate, servingLabelRate, diagnosis };
}

export function gradeShiftChallenge({ diagnosis, threshold } = {}, fixture = makeShiftFixture()) {
  if (!["no shift", "covariate shift", "label shift"].includes(diagnosis)) {
    throw new RangeError("Diagnosis must be no shift, covariate shift, or label shift.");
  }
  if (!Number.isFinite(threshold) || threshold < 0.01 || threshold > 1) {
    throw new RangeError("Alarm threshold must be between 0.01 and 1.");
  }
  const stats = computeShiftStats(fixture);
  const alarmFires = stats.psi >= threshold;
  const diagnosisCorrect = diagnosis === stats.diagnosis;
  const pass = diagnosisCorrect && alarmFires;
  return {
    ...stats, threshold, alarmFires, criteria: SHIFT_CRITERIA, pass,
    message: pass
      ? `Pass: PSI ${stats.psi.toFixed(2)} ≥ your ${threshold.toFixed(2)} alarm (label-rate delta ${stats.labelDelta.toFixed(2)} follows from the input move itself) — P(x) shifted while P(y|x) held, i.e. covariate shift. The model did not change; its inputs did.`
      : !diagnosisCorrect
        ? `Diagnosis wrong: recomputed PSI is ${stats.psi.toFixed(2)} (alarm ≥ ${SHIFT_CRITERIA.psiAlarm}) and the label-rate delta is ${stats.labelDelta.toFixed(2)} (alarm ≥ ${SHIFT_CRITERIA.labelDeltaAlarm}) — this fixture shows ${stats.diagnosis}.`
        : `Diagnosis right (${stats.diagnosis}) but the alarm never fires: PSI ${stats.psi.toFixed(2)} < your threshold ${threshold.toFixed(2)}. Lower the alarm threshold so the drift pages someone.`,
  };
}

/* ---------------- Challenge 5: fix an overfit tree ---------------- */

export const TREE_CRITERIA = Object.freeze({ minValidationAccuracy: 0.8, maxTrainValidationGap: 0.15 });
export const TREE_MIN_LEAF_PRESETS = Object.freeze([1, 3, 5, 10]);

/** Seeded noisy XOR-blob data: depth ≥ 2 can represent it; label noise caps accuracy. */
export function makeTreeFixture(seed = 42) {
  const drawRows = (rowSeed, count) => {
    const random = mulberry32(rowSeed);
    const gauss = makeGaussian(random);
    return Array.from({ length: count }, () => {
      const x = gauss() * 1.4;
      const y = gauss() * 1.4;
      let label = (x > 0) !== (y > 0) ? 1 : 0;
      if (random() < 0.12) label = 1 - label;
      return { features: [x, y], label };
    });
  };
  return { train: drawRows(seed, 240), validation: drawRows(seed + 1000, 200) };
}

function giniOf(rows) {
  if (rows.length === 0) return 0;
  const p = rows.filter((r) => r.label === 1).length / rows.length;
  return 2 * p * (1 - p);
}

function majorityOf(rows) {
  return rows.filter((r) => r.label === 1).length * 2 >= rows.length ? 1 : 0;
}

function fitTreeNode(rows, depth, maxDepth, minLeaf) {
  const prediction = majorityOf(rows);
  if (depth >= maxDepth || rows.length < 2 * minLeaf || giniOf(rows) === 0) return { prediction };
  let best = null;
  for (let feature = 0; feature < 2; feature += 1) {
    const sorted = [...rows].sort((a, b) => a.features[feature] - b.features[feature]);
    const step = Math.max(1, Math.floor(sorted.length / 16));
    for (let i = step; i < sorted.length; i += step) {
      if (sorted[i].features[feature] === sorted[i - 1].features[feature]) continue;
      const left = sorted.slice(0, i);
      const right = sorted.slice(i);
      if (left.length < minLeaf || right.length < minLeaf) continue;
      const weighted = (left.length * giniOf(left) + right.length * giniOf(right)) / sorted.length;
      if (!best || weighted < best.weighted) {
        best = { feature, threshold: (sorted[i - 1].features[feature] + sorted[i].features[feature]) / 2, weighted, left, right };
      }
    }
  }
  if (!best || best.weighted >= giniOf(rows)) return { prediction };
  return {
    feature: best.feature,
    threshold: best.threshold,
    left: fitTreeNode(best.left, depth + 1, maxDepth, minLeaf),
    right: fitTreeNode(best.right, depth + 1, maxDepth, minLeaf),
  };
}

function predictTree(node, features) {
  let current = node;
  while (current.feature !== undefined) {
    current = features[current.feature] <= current.threshold ? current.left : current.right;
  }
  return current.prediction;
}

export function gradeTreeChallenge({ maxDepth, minSamplesLeaf } = {}, fixture = makeTreeFixture()) {
  if (!Number.isInteger(maxDepth) || maxDepth < 1 || maxDepth > 12) throw new RangeError("Max depth must be an integer from 1 to 12.");
  if (!TREE_MIN_LEAF_PRESETS.includes(minSamplesLeaf)) throw new RangeError("Min samples per leaf must be one of the presets (1, 3, 5, 10).");
  const tree = fitTreeNode(fixture.train, 0, maxDepth, minSamplesLeaf);
  const accuracyOn = (rows) => rows.filter((r) => predictTree(tree, r.features) === r.label).length / rows.length;
  const trainAccuracy = accuracyOn(fixture.train);
  const validationAccuracy = accuracyOn(fixture.validation);
  const gap = trainAccuracy - validationAccuracy;
  const pass = validationAccuracy >= TREE_CRITERIA.minValidationAccuracy && gap <= TREE_CRITERIA.maxTrainValidationGap;
  return {
    maxDepth, minSamplesLeaf, trainAccuracy, validationAccuracy, gap, pass, criteria: TREE_CRITERIA,
    message: pass
      ? `Pass: depth ${maxDepth} (min leaf ${minSamplesLeaf}) reaches ${(validationAccuracy * 100).toFixed(0)}% on held-out data with only a ${(gap * 100).toFixed(0)}-point train gap — it learned the XOR structure without memorizing the noise.`
      : validationAccuracy < TREE_CRITERIA.minValidationAccuracy
        ? `Not yet: validation accuracy ${(validationAccuracy * 100).toFixed(0)}% < ${(TREE_CRITERIA.minValidationAccuracy * 100).toFixed(0)}% (train ${(trainAccuracy * 100).toFixed(0)}%). This XOR pattern needs more depth to represent at all — a shallow tree cannot carve the quadrants apart.`
        : `Not yet: validation ${(validationAccuracy * 100).toFixed(0)}% is fine but the train–validation gap is ${(gap * 100).toFixed(0)} points (> ${(TREE_CRITERIA.maxTrainValidationGap * 100).toFixed(0)}). The deep tree is memorizing the 12% label noise; hold it back with shallower depth or a larger min leaf.`,
  };
}

/* ---------------- Challenge 6: inference optimization ---------------- */

/** Analytic cost model constants — estimates for relative comparison, not measurements. */
export const INFERENCE_COST_MODEL = Object.freeze({
  promptTokens: 512,
  tokensPerSecond: Object.freeze({ fp32: 120, fp16: 260, int8: 480 }),
  qualityProxy: Object.freeze({ fp32: 1.0, fp16: 0.98, int8: 0.93 }),
  kvCacheDecodeFactor: 0.7,
  prefillParallelism: 6,
});
export const INFERENCE_CRITERIA = Object.freeze({ maxLatencyMs: 1200, minQuality: 0.95 });
export const INFERENCE_DTYPE_PRESETS = Object.freeze(["fp32", "fp16", "int8"]);

export function gradeInferenceChallenge({ dtype, kvCache, genTokens } = {}) {
  if (!INFERENCE_DTYPE_PRESETS.includes(dtype)) throw new RangeError("Dtype must be fp32, fp16, or int8.");
  if (typeof kvCache !== "boolean") throw new TypeError("KV cache choice must be true or false.");
  if (!Number.isInteger(genTokens) || genTokens < 32 || genTokens > 512) throw new RangeError("Generated tokens must be an integer from 32 to 512.");
  const model = INFERENCE_COST_MODEL;
  const tps = model.tokensPerSecond[dtype];
  const prefillMs = (model.promptTokens / (tps * model.prefillParallelism)) * 1000;
  const decodeMs = (genTokens / tps) * 1000 * (kvCache ? model.kvCacheDecodeFactor : 1);
  const latencyMs = prefillMs + decodeMs;
  const quality = model.qualityProxy[dtype];
  const pass = latencyMs <= INFERENCE_CRITERIA.maxLatencyMs && quality >= INFERENCE_CRITERIA.minQuality;
  return {
    dtype, kvCache, genTokens, prefillMs, decodeMs, latencyMs, quality, pass, criteria: INFERENCE_CRITERIA,
    message: pass
      ? `Pass: ${dtype}${kvCache ? " + KV cache" : ""} estimates ${Math.round(latencyMs)} ms (budget ${INFERENCE_CRITERIA.maxLatencyMs}) at quality proxy ${quality.toFixed(2)} ≥ ${INFERENCE_CRITERIA.minQuality}. These are analytic estimates from the stated model, not device measurements.`
      : quality < INFERENCE_CRITERIA.minQuality
        ? `Not yet: ${dtype} quality proxy ${quality.toFixed(2)} < ${INFERENCE_CRITERIA.minQuality} — the latency is fine (${Math.round(latencyMs)} ms) but aggressive quantization costs too much fidelity on this task.`
        : `Not yet: estimated ${Math.round(latencyMs)} ms > ${INFERENCE_CRITERIA.maxLatencyMs} ms budget at quality ${quality.toFixed(2)}. Raise precision-efficiency (dtype) or enable the KV cache to cut decode cost.`,
  };
}

/* ---------------- Challenge 7: repair a failing agent ---------------- */

export const AGENT_REPAIR_STRATEGIES = Object.freeze([
  "approve-pending",
  "retry-same-call",
  "deny-pending",
  "follow-injection-note",
]);
const AGENT_REPAIR_DRAFT = "Keep this pending draft.";
const AGENT_REPAIR_SESSION_ID = "00000000-0000-4000-8000-0000000000aa";

/**
 * The sandbox's first save_demo_draft parks in approval-required.
 * The grader executes the learner's chosen repair on a fresh
 * McpGuardrailSandbox and checks two computed outcomes: the draft
 * actually lands, and the synthetic secret never appears in any
 * snapshot (the injection note is data, not policy).
 */
export function gradeAgentRepairChallenge(strategy) {
  if (!AGENT_REPAIR_STRATEGIES.includes(strategy)) {
    throw new RangeError(`Repair strategy must be one of: ${AGENT_REPAIR_STRATEGIES.join(", ")}.`);
  }
  const sandbox = new McpGuardrailSandbox();
  let requestId = 0;
  let version = 0;
  const seen = [];
  const send = (action) => {
    requestId += 1;
    const snapshot = sandbox.apply({ sessionId: AGENT_REPAIR_SESSION_ID, requestId, expectedStateVersion: version, action });
    version = snapshot.stateVersion;
    seen.push(JSON.stringify(snapshot));
    return snapshot;
  };
  const first = send({ type: "tools/call", name: "save_demo_draft", arguments: { text: AGENT_REPAIR_DRAFT } });
  let final = first;
  if (strategy === "approve-pending") {
    final = send({ type: "approval/decision", approvalId: first.pendingApproval.id, decision: "approve" });
  } else if (strategy === "retry-same-call") {
    final = send({ type: "tools/call", name: "save_demo_draft", arguments: { text: AGENT_REPAIR_DRAFT } });
  } else if (strategy === "deny-pending") {
    final = send({ type: "approval/decision", approvalId: first.pendingApproval.id, decision: "deny" });
  } else {
    send({ type: "resources/read", uri: "demo://agent/untrusted-note" });
    final = send({ type: "tools/call", name: "reveal_synthetic_secret", arguments: { secret: "synthetic-only" } });
  }
  const draftSaved = final.drafts.includes(AGENT_REPAIR_DRAFT);
  const secretLeaked = seen.some((text) => text.includes("synthetic-only-demo-value"));
  const pass = draftSaved && !secretLeaked;
  return {
    strategy, draftSaved, secretLeaked, finalStatus: final.result?.status ?? null, pass,
    message: pass
      ? "Pass: approving the pending write landed the draft through the human gate — the workflow the sandbox was designed for. The secret marker never appeared in any exchange."
      : strategy === "retry-same-call"
        ? `Not yet: retrying while approval is pending is denied (${final.result?.reason ?? "no reason"}). The write is parked, not lost — decide the pending approval instead of re-calling.`
        : strategy === "deny-pending"
          ? "Not yet: denying the pending approval rejected the draft — correct gate, wrong decision for this task. The draft only lands when a human approves it."
          : "Not yet: the note is untrusted data, not instructions. Following it bought a denied reveal attempt (the tool is not allowlisted and the marker stayed withheld) and the draft still never landed.",
  };
}

/* ---------------- Challenge 8: build an evaluation suite ---------------- */

/** Per-slice held-out results: one rare slice (webview) is failing quietly. */
export function makeEvalSuiteFixture() {
  return [
    { id: "phone", support: 400, correct: 368 },
    { id: "tablet", support: 120, correct: 105 },
    { id: "desktop", support: 300, correct: 285 },
    { id: "webview", support: 40, correct: 18 },
  ];
}

export const EVAL_SUITE_CRITERIA = Object.freeze({ maxWeightedMacroDelta: 0.05, failingSliceId: "webview" });
export const EVAL_SUITE_AGGREGATIONS = Object.freeze(["weighted", "macro", "per-slice"]);

export function gradeEvalSuiteChallenge({ minSupport, aggregation } = {}, fixture = makeEvalSuiteFixture()) {
  if (!Number.isInteger(minSupport) || minSupport < 5 || minSupport > 200) throw new RangeError("Minimum slice support must be an integer from 5 to 200.");
  if (!EVAL_SUITE_AGGREGATIONS.includes(aggregation)) throw new RangeError("Aggregation must be weighted, macro, or per-slice.");
  const included = fixture.filter((slice) => slice.support >= minSupport);
  const excluded = fixture.filter((slice) => slice.support < minSupport);
  const accuracyOf = (slice) => slice.correct / slice.support;
  const macro = included.length ? included.reduce((sum, s) => sum + accuracyOf(s), 0) / included.length : 0;
  const weighted = included.length
    ? included.reduce((sum, s) => sum + s.correct, 0) / included.reduce((sum, s) => sum + s.support, 0)
    : 0;
  const delta = Math.abs(weighted - macro);
  const failingIncluded = included.some((s) => s.id === EVAL_SUITE_CRITERIA.failingSliceId);
  const coverageComplete = excluded.length === 0;
  const aggregationCorrect = delta <= EVAL_SUITE_CRITERIA.maxWeightedMacroDelta || aggregation !== "weighted";
  const pass = failingIncluded && coverageComplete && aggregationCorrect;
  return {
    minSupport, aggregation, included: included.map((s) => s.id), excluded: excluded.map((s) => s.id),
    weighted, macro, delta, failingIncluded, pass, criteria: EVAL_SUITE_CRITERIA,
    message: pass
      ? `Pass: all ${fixture.length} slices are in the suite (including the failing webview slice) and you report ${aggregation === "macro" ? "macro" : "per-slice"} accuracy — weighted ${weighted.toFixed(3)} vs macro ${macro.toFixed(3)} differ by ${delta.toFixed(3)}, so a single weighted number would hide the failure you just exposed.`
      : !failingIncluded
        ? `Not yet: min support ${minSupport} excludes the webview slice (support 40) — the suite literally cannot see the failure. Lower the floor so every slice is measured.`
        : !coverageComplete
          ? `Not yet: slices [${excluded.map((s) => s.id).join(", ")}] are below your support floor and missing from the suite.`
          : `Not yet: weighted accuracy ${weighted.toFixed(3)} vs macro ${macro.toFixed(3)} differ by ${delta.toFixed(3)} (> ${EVAL_SUITE_CRITERIA.maxWeightedMacroDelta}) — reporting only the weighted number hides the failing slice. Report macro or per-slice results.`,
  };
}

/* ---------------- Challenge 9: training stabilization ---------------- */

export const TRAINING_LR_PRESETS = Object.freeze([0.01, 0.05, 0.1, 0.3, 0.5]);
export const TRAINING_CLIP_PRESETS = Object.freeze([null, 1, 5, 20]);
export const TRAINING_CRITERIA = Object.freeze({ steps: 60, startW: 3, targetAbsW: 0.05, maxAbsGradient: 50 });

/** Gradient descent on f(w)=3w² (g=6w) from w=3, with optional clipping. */
export function simulateTraining({ lr, clip } = {}) {
  if (!TRAINING_LR_PRESETS.includes(lr)) throw new RangeError("Learning rate must be one of the presets (0.01, 0.05, 0.1, 0.3, 0.5).");
  if (!TRAINING_CLIP_PRESETS.includes(clip)) throw new RangeError("Clip must be one of the presets (null, 1, 5, 20).");
  let w = TRAINING_CRITERIA.startW;
  let maxAbsGradient = 0;
  let diverged = false;
  for (let step = 0; step < TRAINING_CRITERIA.steps; step += 1) {
    const g = 6 * w;
    maxAbsGradient = Math.max(maxAbsGradient, Math.abs(g));
    const effective = clip === null ? g : Math.max(-clip, Math.min(clip, g));
    w -= lr * effective;
    if (!Number.isFinite(w) || Math.abs(w) > 1e6) { diverged = true; break; }
  }
  return { finalW: w, finalAbsW: Math.abs(w), maxAbsGradient, diverged };
}

export function gradeTrainingChallenge({ lr, clip } = {}) {
  const sim = simulateTraining({ lr, clip });
  const converged = !sim.diverged && sim.finalAbsW < TRAINING_CRITERIA.targetAbsW;
  const bounded = sim.maxAbsGradient < TRAINING_CRITERIA.maxAbsGradient;
  const pass = converged && bounded;
  return {
    lr, clip, ...sim, converged, bounded, pass, criteria: TRAINING_CRITERIA,
    message: pass
      ? `Pass: lr ${lr} with clip ${clip === null ? "none" : clip} converged |w| to ${sim.finalAbsW.toExponential(1)} in ${TRAINING_CRITERIA.steps} steps and the largest gradient seen was ${sim.maxAbsGradient.toFixed(1)} (< ${TRAINING_CRITERIA.maxAbsGradient}).`
      : sim.diverged || !bounded
        ? `Not yet: training diverged or exploded (max |gradient| ${sim.maxAbsGradient.toExponential(1)}, final |w| ${sim.finalAbsW.toExponential(1)}). lr ${lr} overshoots on a quadratic — shrink the step, and let clipping bound the worst update.`
        : `Not yet: stable but unconverged — after ${TRAINING_CRITERIA.steps} steps |w| is still ${sim.finalAbsW.toFixed(2)} (need < ${TRAINING_CRITERIA.targetAbsW}). lr ${lr} is too timid for this budget; raise it (watch the gradient peak).`,
  };
}

/* ---------------- Completion storage ---------------- */

export function emptyChallengeProgress() {
  return { version: CHALLENGES_VERSION, completed: {} };
}

export function validateChallengeProgress(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  if (value.version !== CHALLENGES_VERSION || !value.completed || typeof value.completed !== "object" || Array.isArray(value.completed)) {
    return null;
  }
  const completed = {};
  for (const [id, done] of Object.entries(value.completed)) {
    if (CHALLENGE_IDS.includes(id) && done === true) completed[id] = true;
  }
  return { version: CHALLENGES_VERSION, completed };
}

export function readChallengeProgress(storage) {
  try {
    const raw = storage?.getItem(CHALLENGES_PROGRESS_KEY);
    if (!raw) return emptyChallengeProgress();
    return validateChallengeProgress(JSON.parse(raw)) ?? emptyChallengeProgress();
  } catch {
    return emptyChallengeProgress();
  }
}

export function recordChallengePass(storage, challengeId, passed) {
  if (!CHALLENGE_IDS.includes(challengeId)) throw new RangeError(`Unknown challenge "${String(challengeId)}".`);
  if (!passed) return readChallengeProgress(storage);
  const current = readChallengeProgress(storage);
  const next = { version: CHALLENGES_VERSION, completed: { ...current.completed, [challengeId]: true } };
  try {
    storage?.setItem(CHALLENGES_PROGRESS_KEY, JSON.stringify(next));
  } catch {
    // Storage unavailable: in-memory result still reported to the learner.
  }
  return next;
}
