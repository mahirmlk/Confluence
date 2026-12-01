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
