import {
  assembleContext,
  buildChunkIndex,
  evaluateRetrieval,
  searchBM25,
} from "../retrieval/core.mjs";
import { corpus, guidedQueries } from "../retrieval/corpus.mjs";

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
