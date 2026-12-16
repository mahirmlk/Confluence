export interface WalkForwardFold {
  index: number;
  actual: number;
  predictions: Record<string, number>;
  intervals: Record<string, [number, number] | null>;
}

export interface WalkForwardMethodMetrics {
  mae: number;
  rmse: number;
  coverage: number | null;
  coverageCount: number;
  meanIntervalWidth: number | null;
}

export interface WalkForwardResult {
  evaluation: string;
  methods: string[];
  initialTrain: number;
  period: number;
  intervalQuantile: number;
  folds: WalkForwardFold[];
  metrics: Record<string, WalkForwardMethodMetrics>;
}

export declare function runWalkForwardEvaluation(
  series: number[],
  options?: { period?: number; initialTrain?: number; intervalQuantile?: number },
): WalkForwardResult;

export declare const WALK_FORWARD_LIMITS: Readonly<{
  minSeriesLength: number;
  maxSeriesLength: number;
  minIntervalResiduals: number;
}>;
