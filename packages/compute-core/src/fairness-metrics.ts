export interface FairnessHoldoutScore {
  probability: number;
  is_positive: boolean;
  group_code: 0 | 1;
}

export interface ProportionWithWilsonInterval {
  value: number | null;
  interval: { lower: number; upper: number } | null;
}

export interface FairnessGroupSummary {
  group_code: 0 | 1;
  count: number;
  actual_positive: number;
  actual_negative: number;
  predicted_positive: number;
  true_positive: number;
  false_positive: number;
  false_negative: number;
  true_negative: number;
  selection_rate: ProportionWithWilsonInterval;
  true_positive_rate: ProportionWithWilsonInterval;
  false_positive_rate: ProportionWithWilsonInterval;
  precision: ProportionWithWilsonInterval;
  accuracy: ProportionWithWilsonInterval;
}

export interface FairnessHoldoutSummary {
  threshold: number;
  groups: [FairnessGroupSummary, FairnessGroupSummary];
  selection_rate_difference: number | null;
}

/** 95% Wilson score interval; returns unavailable if the rate denominator is empty. */
export function wilson95(successes: number, trials: number): { lower: number; upper: number } | null {
  if (!Number.isInteger(successes) || !Number.isInteger(trials)
    || trials <= 0 || successes < 0 || successes > trials) return null;
  const z = 1.959963984540054;
  const proportion = successes / trials;
  const denominator = 1 + z * z / trials;
  const center = (proportion + z * z / (2 * trials)) / denominator;
  const radius = z * Math.sqrt((proportion * (1 - proportion) / trials)
    + (z * z / (4 * trials * trials))) / denominator;
  return { lower: Math.max(0, center - radius), upper: Math.min(1, center + radius) };
}

function rate(successes: number, trials: number): ProportionWithWilsonInterval {
  return {
    value: trials > 0 ? successes / trials : null,
    interval: wilson95(successes, trials),
  };
}

/** Recompute descriptive group rates from measured holdout scores at a chosen threshold. */
export function summarizeFairnessHoldout(
  rows: FairnessHoldoutScore[],
  threshold: number,
): FairnessHoldoutSummary {
  const groups = ([0, 1] as const).map((groupCode) => {
    const selected = rows.filter((row) => row.group_code === groupCode);
    const actual_positive = selected.filter((row) => row.is_positive).length;
    const actual_negative = selected.length - actual_positive;
    const predictedPositiveRows = selected.filter((row) => row.probability >= threshold);
    const predicted_positive = predictedPositiveRows.length;
    const true_positive = predictedPositiveRows.filter((row) => row.is_positive).length;
    const false_positive = predicted_positive - true_positive;
    const false_negative = actual_positive - true_positive;
    const true_negative = actual_negative - false_positive;
    const correct = true_positive + true_negative;
    return {
      group_code: groupCode,
      count: selected.length,
      actual_positive,
      actual_negative,
      predicted_positive,
      true_positive,
      false_positive,
      false_negative,
      true_negative,
      selection_rate: rate(predicted_positive, selected.length),
      true_positive_rate: rate(true_positive, actual_positive),
      false_positive_rate: rate(false_positive, actual_negative),
      precision: rate(true_positive, predicted_positive),
      accuracy: rate(correct, selected.length),
    } satisfies FairnessGroupSummary;
  }) as [FairnessGroupSummary, FairnessGroupSummary];
  const left = groups[0].selection_rate.value;
  const right = groups[1].selection_rate.value;
  return {
    threshold,
    groups,
    selection_rate_difference: left === null || right === null ? null : right - left,
  };
}

export interface FairnessSweepPoint {
  threshold: number;
  /** Per-group TPR (group 0, group 1); null when a group has no actual positives. */
  true_positive_rates: [number | null, number | null];
  equal_opportunity_gap: number | null;
  selection_gap: number | null;
  overall_accuracy: number;
}

/**
 * Sweep the decision threshold over measured holdout scores. Each
 * point recomputes group rates with summarizeFairnessHoldout, so the
 * frontier is exactly consistent with the per-threshold table.
 */
export function sweepFairnessThresholds(
  rows: FairnessHoldoutScore[],
  thresholds: readonly number[] = Array.from({ length: 21 }, (_, i) => i / 20),
): FairnessSweepPoint[] {
  return thresholds.map((threshold) => {
    const summary = summarizeFairnessHoldout(rows, threshold);
    const tpr0 = summary.groups[0].true_positive_rate.value;
    const tpr1 = summary.groups[1].true_positive_rate.value;
    const correct = summary.groups[0].true_positive + summary.groups[0].true_negative
      + summary.groups[1].true_positive + summary.groups[1].true_negative;
    return {
      threshold,
      true_positive_rates: [tpr0, tpr1],
      equal_opportunity_gap: tpr0 === null || tpr1 === null ? null : tpr1 - tpr0,
      selection_gap: summary.selection_rate_difference,
      overall_accuracy: rows.length === 0 ? 0 : correct / rows.length,
    };
  });
}

/**
 * Mann-Whitney AUC for one group from its holdout scores, with average
 * ranks for tied scores. Null when the group lacks either class.
 */
export function groupedAuc(rows: FairnessHoldoutScore[], groupCode: 0 | 1): number | null {
  const selected = rows.filter((row) => row.group_code === groupCode);
  const positives = selected.filter((row) => row.is_positive).length;
  const negatives = selected.length - positives;
  if (positives === 0 || negatives === 0) return null;
  const sorted = [...selected].sort((a, b) => a.probability - b.probability);
  let rankSumPositives = 0;
  for (let i = 0; i < sorted.length;) {
    let j = i;
    while (j < sorted.length && sorted[j].probability === sorted[i].probability) j += 1;
    const averageRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k += 1) {
      if (sorted[k].is_positive) rankSumPositives += averageRank;
    }
    i = j;
  }
  return (rankSumPositives - (positives * (positives + 1)) / 2) / (positives * negatives);
}

export interface FairnessFrontierSummary {
  auc_by_group: [number | null, number | null];
  at_default: FairnessSweepPoint;
  /** Smallest |EO gap| threshold whose accuracy stays within tolerance of the sweep maximum. */
  best_equal_opportunity: FairnessSweepPoint | null;
  accuracy_tolerance: number;
}

/**
 * Exploratory frontier summary over the default 0.05 threshold grid.
 * "Best" means smallest absolute equal-opportunity gap among points
 * whose overall accuracy is within `accuracyTolerance` of the sweep's
 * maximum accuracy — a descriptive tradeoff readout on this holdout,
 * not a recommended operating point (selecting on the holdout itself
 * is optimistic; the UI labels it as such).
 */
export function summarizeFairnessFrontier(
  rows: FairnessHoldoutScore[],
  accuracyTolerance = 0.05,
): FairnessFrontierSummary {
  const sweep = sweepFairnessThresholds(rows);
  const atDefault = sweep.find((point) => point.threshold === 0.5)
    ?? sweep[sweep.length - 1] as FairnessSweepPoint;
  const maxAccuracy = Math.max(...sweep.map((point) => point.overall_accuracy), 0);
  let best: FairnessSweepPoint | null = null;
  for (const point of sweep) {
    const gap = point.equal_opportunity_gap;
    if (gap === null) continue;
    if (point.overall_accuracy < maxAccuracy - accuracyTolerance) continue;
    if (best === null || Math.abs(gap) < Math.abs(best.equal_opportunity_gap as number)) {
      best = point;
    }
  }
  return {
    auc_by_group: [groupedAuc(rows, 0), groupedAuc(rows, 1)],
    at_default: atDefault,
    best_equal_opportunity: best,
    accuracy_tolerance: accuracyTolerance,
  };
}
