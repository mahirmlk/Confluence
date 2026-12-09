import type { RunArtifactEnvelope } from "./run-artifact-envelope.ts";
import type { GuestLabArtifactComparison } from "./lab-artifact-contract.ts";
import { INFERENCE_EFFICIENCY_CONTENT_VERSION } from "../llm/inference-efficiency.mjs";
import { RETRIEVAL_EXPERIMENT_VERSION } from "../retrieval/experiment.mjs";
import { TRANSFORMER_EXPERIMENT_CONTENT_VERSION } from "../transformer/experiment";
import { VISION_EXPERIMENT_CONTENT_VERSION } from "../vision/image-ops";

type JsonRecord = Record<string, unknown>;
type MetricRow = { name: string; baseline: number | null; candidate: number | null; delta: number | null; unit: string };

const isRecord = (value: unknown): value is JsonRecord => typeof value === "object" && value !== null && !Array.isArray(value)
  && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);
const isFiniteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

function result(compatible: boolean, reason: string, rows: Array<[string, number | null, number | null, string]> = []): GuestLabArtifactComparison {
  return {
    compatible,
    reason,
    metrics: rows.map(([name, baseline, candidate, unit]) => ({
      name,
      baseline,
      candidate,
      delta: baseline === null || candidate === null ? null : candidate - baseline,
      unit,
    })),
  };
}

function readNumber(value: unknown): number | null {
  return isFiniteNumber(value) ? value : null;
}

function compareRetrieval(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): GuestLabArtifactComparison {
  const beforeConfig = baseline.payload.config;
  const afterConfig = candidate.payload.config;
  const before = baseline.payload.result;
  const after = candidate.payload.result;
  if (!isRecord(beforeConfig) || !isRecord(afterConfig) || !isRecord(before) || !isRecord(after)
    || beforeConfig.contentVersion !== RETRIEVAL_EXPERIMENT_VERSION
    || afterConfig.contentVersion !== RETRIEVAL_EXPERIMENT_VERSION
    || beforeConfig.queryId === "custom" || afterConfig.queryId === "custom"
    || beforeConfig.queryId !== afterConfig.queryId
    || beforeConfig.topK !== afterConfig.topK) {
    return result(false, "Retrieval metrics require the same versioned guided query and the same top-k evaluator; custom queries have no relevance labels.");
  }
  const beforeEvaluation = before.evaluation;
  const afterEvaluation = after.evaluation;
  if (!isRecord(beforeEvaluation) || !isRecord(afterEvaluation)) {
    return result(false, "Retrieval evaluation metrics are unavailable for one or both saved runs.");
  }
  const metrics: Array<[string, number | null, number | null, string]> = [
    ["Precision at k", readNumber(beforeEvaluation.precisionAtK), readNumber(afterEvaluation.precisionAtK), "fraction"],
    ["Recall at k", readNumber(beforeEvaluation.recallAtK), readNumber(afterEvaluation.recallAtK), "fraction"],
    ["Reciprocal rank", readNumber(beforeEvaluation.reciprocalRank), readNumber(afterEvaluation.reciprocalRank), "fraction"],
    ["nDCG at k", readNumber(beforeEvaluation.ndcgAtK), readNumber(afterEvaluation.ndcgAtK), "fraction"],
    ["Relevant retrieved", readNumber(beforeEvaluation.relevantRetrieved), readNumber(afterEvaluation.relevantRetrieved), "documents"],
    ["Relevant total", readNumber(beforeEvaluation.relevantTotal), readNumber(afterEvaluation.relevantTotal), "documents"],
  ];
  if (metrics.some(([, left, right]) => left === null || right === null)) {
    return result(false, "A saved retrieval evaluator result is incomplete or non-finite.");
  }
  return result(true, "Same fixed corpus version, guided relevance labels, and top-k evaluator. Metrics come from the recorded ranked results; context assembly settings may differ.", metrics);
}

function compareVision(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): GuestLabArtifactComparison {
  const beforeConfig = baseline.payload.config;
  const afterConfig = candidate.payload.config;
  const before = baseline.payload.result;
  const after = candidate.payload.result;
  if (!isRecord(beforeConfig) || !isRecord(afterConfig) || !isRecord(before) || !isRecord(after)
    || beforeConfig.contentVersion !== VISION_EXPERIMENT_CONTENT_VERSION
    || afterConfig.contentVersion !== VISION_EXPERIMENT_CONTENT_VERSION
    || !isRecord(before.metrics) || !isRecord(after.metrics)) {
    return result(false, "Vision comparison requires results from the same fixed, versioned synthetic-image fixture.");
  }
  const beforeMetrics = before.metrics as JsonRecord;
  const afterMetrics = after.metrics as JsonRecord;
  const counts = ["truePositive", "falsePositive", "falseNegative", "trueNegative"] as const;
  const countRows = counts.map((key): [string, number | null, number | null, string] => [
    key === "truePositive" ? "True-positive pixels" : key === "falsePositive" ? "False-positive pixels" : key === "falseNegative" ? "False-negative pixels" : "True-negative pixels",
    readNumber(beforeMetrics[key]),
    readNumber(afterMetrics[key]),
    "pixels",
  ]);
  const tpBefore = readNumber(beforeMetrics.truePositive);
  const fpBefore = readNumber(beforeMetrics.falsePositive);
  const fnBefore = readNumber(beforeMetrics.falseNegative);
  const tpAfter = readNumber(afterMetrics.truePositive);
  const fpAfter = readNumber(afterMetrics.falsePositive);
  const fnAfter = readNumber(afterMetrics.falseNegative);
  if ([...countRows, ["", tpBefore, tpAfter, ""], ["", fpBefore, fpAfter, ""], ["", fnBefore, fnAfter, ""]]
    .some(([, left, right]) => left === null || right === null || !Number.isInteger(left) || !Number.isInteger(right))) {
    return result(false, "A saved vision confusion count is incomplete or invalid.");
  }
  const precision = (tp: number, fp: number) => tp + fp === 0 ? null : tp / (tp + fp);
  const recall = (tp: number, fn: number) => tp + fn === 0 ? null : tp / (tp + fn);
  const rows: Array<[string, number | null, number | null, string]> = [
    ["Pixel accuracy", readNumber(beforeMetrics.pixelAccuracy), readNumber(afterMetrics.pixelAccuracy), "fraction"],
    ["Intersection over union", readNumber(beforeMetrics.iou), readNumber(afterMetrics.iou), "fraction"],
    ["Dice coefficient", readNumber(beforeMetrics.dice), readNumber(afterMetrics.dice), "fraction"],
    ["Precision", precision(tpBefore!, fpBefore!), precision(tpAfter!, fpAfter!), "fraction"],
    ["Recall", recall(tpBefore!, fnBefore!), recall(tpAfter!, fnAfter!), "fraction"],
    ...countRows,
  ];
  return result(true, "Same versioned 9×9 fixture and ground-truth mask. Precision and recall are derived from the recorded pixel confusion counts; undefined zero-denominator values stay unavailable.", rows);
}

function compareTransformer(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): GuestLabArtifactComparison {
  const beforeConfig = baseline.payload.config;
  const afterConfig = candidate.payload.config;
  const before = baseline.payload.result;
  const after = candidate.payload.result;
  if (!isRecord(beforeConfig) || !isRecord(afterConfig) || !isRecord(before) || !isRecord(after)
    || beforeConfig.contentVersion !== TRANSFORMER_EXPERIMENT_CONTENT_VERSION
    || afterConfig.contentVersion !== TRANSFORMER_EXPERIMENT_CONTENT_VERSION
    || beforeConfig.prompt !== afterConfig.prompt
    || !isRecord(before.comparison) || !isRecord(after.comparison)
    || !isFiniteNumber(before.comparison.maxAbsDifference) || !isFiniteNumber(after.comparison.maxAbsDifference)) {
    return result(false, "Transformer adapter comparison requires the same fixed-weight content version and exact prompt.");
  }
  return result(true, "Both runs use the same prompt and fixed base transformer. The metric is the computed maximum absolute next-token probability difference between each adapter output and that base.", [
    ["Adapter maximum probability deviation from base", before.comparison.maxAbsDifference, after.comparison.maxAbsDifference, "probability"],
  ]);
}

function parseDecimalBigInt(value: unknown): bigint | null {
  if (typeof value !== "string" || !/^(0|[1-9]\d*)$/u.test(value)) return null;
  try { return BigInt(value); } catch { return null; }
}

function scaledBigInt(value: unknown, divisor: bigint): number | null {
  const integer = parseDecimalBigInt(value);
  if (integer === null || divisor <= 0n) return null;
  const whole = integer / divisor;
  const remainder = integer % divisor;
  if (whole > BigInt(Number.MAX_SAFE_INTEGER)) return null;
  const output = Number(whole) + Number(remainder) / Number(divisor);
  return Number.isFinite(output) ? output : null;
}

function findPrecision(resultValue: JsonRecord, precisionId: string): JsonRecord | null {
  if (!Array.isArray(resultValue.precisions)) return null;
  const precision = resultValue.precisions.find((item) => isRecord(item) && item.precision === precisionId);
  return isRecord(precision) ? precision : null;
}

function compareInferenceEfficiency(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): GuestLabArtifactComparison {
  const beforeConfig = baseline.payload.config;
  const afterConfig = candidate.payload.config;
  const before = baseline.payload.result;
  const after = candidate.payload.result;
  if (!isRecord(beforeConfig) || !isRecord(afterConfig) || !isRecord(before) || !isRecord(after)
    || beforeConfig.contentVersion !== INFERENCE_EFFICIENCY_CONTENT_VERSION
    || afterConfig.contentVersion !== INFERENCE_EFFICIENCY_CONTENT_VERSION) {
    return result(false, "Inference-efficiency comparisons require matching analytic formula versions.");
  }
  const beforeFp16 = findPrecision(before, "fp16");
  const afterFp16 = findPrecision(after, "fp16");
  if (!beforeFp16 || !afterFp16) return result(false, "FP16 analytic storage estimates are missing from one or both runs.");
  const million = 1_000_000n;
  const mebibyte = 1_048_576n;
  const tera = 1_000_000_000_000n;
  const rows: Array<[string, number | null, number | null, string]> = [
    ["Model parameters", scaledBigInt(before.parameterCount, million), scaledBigInt(after.parameterCount, million), "million parameters"],
    ["FP16 weight payload", scaledBigInt(beforeFp16.weightBytes, mebibyte), scaledBigInt(afterFp16.weightBytes, mebibyte), "MiB"],
    ["FP16 KV-cache payload", scaledBigInt(beforeFp16.kvCacheBytes, mebibyte), scaledBigInt(afterFp16.kvCacheBytes, mebibyte), "MiB"],
    ["FP16 naive attention scratch", scaledBigInt(beforeFp16.naiveAttentionScratchBytes, mebibyte), scaledBigInt(afterFp16.naiveAttentionScratchBytes, mebibyte), "MiB"],
    ["Cache-on total operations", scaledBigInt(before.cacheOnTotalFlops, tera), scaledBigInt(after.cacheOnTotalFlops, tera), "TFLOPs"],
    ["Uncached total operations", scaledBigInt(before.uncachedTotalFlops, tera), scaledBigInt(after.uncachedTotalFlops, tera), "TFLOPs"],
  ];
  if (rows.some(([, left, right]) => left === null || right === null)) {
    return result(false, "A saved decimal integer estimate is malformed or exceeds the comparison display range.");
  }
  return result(true, "Same versioned closed-form decoder assumptions. These are analytic parameter, raw tensor-payload and FLOP estimates; they are not measured runtime, latency or peak device memory.", rows);
}

/** Compare only domains with a reviewed metric and enough shared evaluator context. */
export function compareSpecializedLabArtifacts(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): GuestLabArtifactComparison | null {
  if (baseline.module_id !== candidate.module_id) return null;
  if (baseline.module_id === "retrieval") return compareRetrieval(baseline, candidate);
  if (baseline.module_id === "computer-vision") return compareVision(baseline, candidate);
  if (baseline.module_id === "transformer-microscope") return compareTransformer(baseline, candidate);
  if (baseline.module_id === "inference-efficiency") return compareInferenceEfficiency(baseline, candidate);
  return null;
}
