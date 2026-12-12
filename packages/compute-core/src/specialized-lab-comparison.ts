import type { RunArtifactEnvelope } from "../../schemas/src/run-artifact-envelope.ts";
import type { GuestLabArtifactComparison } from "./lab-artifact-contract.ts";
import { INFERENCE_EFFICIENCY_CONTENT_VERSION } from "../../llm-core/src/inference-efficiency.mjs";
import { RETRIEVAL_EXPERIMENT_VERSION } from "../../retrieval-core/src/experiment.mjs";
import { TRANSFORMER_EXPERIMENT_CONTENT_VERSION } from "../../transformer-core/src/experiment.ts";
import { VISION_EXPERIMENT_CONTENT_VERSION } from "../../vision-core/src/image-ops.ts";

type JsonRecord = Record<string, unknown>;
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
    || afterConfig.contentVersion !== VISION_EXPERIMENT_CONTENT_VERSION) {
    return result(false, "Vision comparison requires results from the same fixed, versioned synthetic-image fixture.");
  }
  const beforeMetrics = before.metrics;
  const afterMetrics = after.metrics;
  if (!isRecord(beforeMetrics) || !isRecord(afterMetrics)) {
    return result(false, "Vision comparison requires valid recorded segmentation metrics.");
  }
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

function scaledDecimalInteger(value: unknown, divisor: number): number | null {
  if (typeof value !== "string" || value.length > 128 || !/^(0|[1-9]\d*)$/u.test(value)
    || !Number.isSafeInteger(divisor) || divisor <= 0) return null;
  let remainder = 0;
  let quotient = "";
  for (const character of value) {
    const partial = remainder * 10 + Number(character);
    const digit = Math.floor(partial / divisor);
    remainder = partial - digit * divisor;
    quotient += String(digit);
  }
  const whole = Number(quotient.replace(/^0+(?=\d)/u, ""));
  if (!Number.isSafeInteger(whole)) return null;
  const output = whole + remainder / divisor;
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
  const million = 1_000_000;
  const mebibyte = 1_048_576;
  const tera = 1_000_000_000_000;
  const rows: Array<[string, number | null, number | null, string]> = [
    ["Model parameters", scaledDecimalInteger(before.parameterCount, million), scaledDecimalInteger(after.parameterCount, million), "million parameters"],
    ["FP16 weight payload", scaledDecimalInteger(beforeFp16.weightBytes, mebibyte), scaledDecimalInteger(afterFp16.weightBytes, mebibyte), "MiB"],
    ["FP16 KV-cache payload", scaledDecimalInteger(beforeFp16.kvCacheBytes, mebibyte), scaledDecimalInteger(afterFp16.kvCacheBytes, mebibyte), "MiB"],
    ["FP16 naive attention scratch", scaledDecimalInteger(beforeFp16.naiveAttentionScratchBytes, mebibyte), scaledDecimalInteger(afterFp16.naiveAttentionScratchBytes, mebibyte), "MiB"],
    ["Cache-on total operations", scaledDecimalInteger(before.cacheOnTotalFlops, tera), scaledDecimalInteger(after.cacheOnTotalFlops, tera), "TFLOPs"],
    ["Uncached total operations", scaledDecimalInteger(before.uncachedTotalFlops, tera), scaledDecimalInteger(after.uncachedTotalFlops, tera), "TFLOPs"],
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
