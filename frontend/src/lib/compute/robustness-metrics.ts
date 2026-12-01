import { wilson95, type ProportionWithWilsonInterval } from "@/lib/compute/fairness-metrics";

export interface ShiftHoldoutScore {
  probability: number;
  is_positive: boolean;
}

export interface BinaryHoldoutMetrics {
  count: number;
  actual_positive: number;
  actual_negative: number;
  predicted_positive: number;
  true_positive: number;
  false_positive: number;
  false_negative: number;
  true_negative: number;
  selection_rate: ProportionWithWilsonInterval;
  accuracy: ProportionWithWilsonInterval;
  balanced_accuracy: ProportionWithWilsonInterval;
  true_positive_rate: ProportionWithWilsonInterval;
  false_positive_rate: ProportionWithWilsonInterval;
  precision: ProportionWithWilsonInterval;
}

export interface ShiftComparison {
  threshold: number;
  baseline: BinaryHoldoutMetrics;
  shifted: BinaryHoldoutMetrics;
  accuracy_delta: number | null;
  selection_rate_delta: number | null;
}

function rate(successes: number, trials: number, intervalApplicable = true): ProportionWithWilsonInterval {
  return { value: trials ? successes / trials : null, interval: intervalApplicable ? wilson95(successes, trials) : null };
}

function summarize(rows: ShiftHoldoutScore[], threshold: number, intervalsApplicable: boolean): BinaryHoldoutMetrics {
  const actual_positive = rows.filter((row) => row.is_positive).length;
  const actual_negative = rows.length - actual_positive;
  const predicted = rows.filter((row) => row.probability >= threshold);
  const predicted_positive = predicted.length;
  const true_positive = predicted.filter((row) => row.is_positive).length;
  const false_positive = predicted_positive - true_positive;
  const false_negative = actual_positive - true_positive;
  const true_negative = actual_negative - false_positive;
  const correct = true_positive + true_negative;
  const tpr = rate(true_positive, actual_positive, intervalsApplicable);
  const tnr = rate(true_negative, actual_negative, intervalsApplicable);
  const balanced = tpr.value === null || tnr.value === null
    ? { value: null, interval: null }
    : { value: (tpr.value + tnr.value) / 2, interval: null };
  return {
    count: rows.length,
    actual_positive,
    actual_negative,
    predicted_positive,
    true_positive,
    false_positive,
    false_negative,
    true_negative,
    selection_rate: rate(predicted_positive, rows.length, intervalsApplicable),
    accuracy: rate(correct, rows.length, intervalsApplicable),
    balanced_accuracy: balanced,
    true_positive_rate: tpr,
    false_positive_rate: rate(false_positive, actual_negative, intervalsApplicable),
    precision: rate(true_positive, predicted_positive, intervalsApplicable),
  };
}

/** Recompute both observed score sets against the same user-selected threshold. */
export function compareShiftHoldouts(
  baseline: ShiftHoldoutScore[],
  shifted: ShiftHoldoutScore[],
  threshold: number,
  options: { shiftedIntervalsApplicable?: boolean } = {},
): ShiftComparison {
  const baselineMetrics = summarize(baseline, threshold, true);
  const shiftedMetrics = summarize(shifted, threshold, options.shiftedIntervalsApplicable ?? true);
  const accuracy = baselineMetrics.accuracy.value;
  const shiftedAccuracy = shiftedMetrics.accuracy.value;
  const selection = baselineMetrics.selection_rate.value;
  const shiftedSelection = shiftedMetrics.selection_rate.value;
  return {
    threshold,
    baseline: baselineMetrics,
    shifted: shiftedMetrics,
    accuracy_delta: accuracy === null || shiftedAccuracy === null ? null : shiftedAccuracy - accuracy,
    selection_rate_delta: selection === null || shiftedSelection === null ? null : shiftedSelection - selection,
  };
}
