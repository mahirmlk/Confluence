export declare const CHALLENGES_PROGRESS_KEY: string;
export declare const CHALLENGES_VERSION: 1;
export declare const CHALLENGE_IDS: readonly string[];

export interface ImbalanceRow { score: number; label: number }
export declare function makeImbalanceFixture(seed?: number, count?: number): ImbalanceRow[];
export declare const IMBALANCE_CRITERIA: Readonly<{ minRecall: number; minPrecision: number }>;
export declare function gradeThresholdChallenge(
  threshold: number,
  criteria?: { minRecall: number; minPrecision: number },
  fixture?: ImbalanceRow[],
): {
  threshold: number; tp: number; fp: number; fn: number; tn: number;
  precision: number; recall: number; pass: boolean;
  criteria: { minRecall: number; minPrecision: number }; message: string;
};
export declare function passingThresholdRange(
  criteria?: { minRecall: number; minPrecision: number },
  fixture?: ImbalanceRow[],
): { min: number; max: number; count: number } | null;

export declare const RETRIEVAL_CHALLENGE_QUERY_ID: string;
export declare const RETRIEVAL_CRITERIA: Readonly<{ minRecallAtK: number; minRelevantInContext: number }>;
export declare function evaluateRetrievalChallenge(options?: { topK?: number; budget?: number; compress?: boolean }): {
  query: string; topK: number; budget: number; compress: boolean;
  recallAtK: number; precisionAtK: number;
  relevantInContext: number; relevantTotal: number;
  documentsInContext: string[]; usedTokens: number;
  pass: boolean; criteria: { minRecallAtK: number; minRelevantInContext: number }; message: string;
};

export declare function gradientFactor(depth: number, gain: number): number;
export declare function gradientRegime(depth: number, gain: number): "vanishing" | "stable" | "exploding";
export declare const GRADIENT_CLIP_PRESETS: readonly (number | null)[];
export declare function gradeGradientChallenge(input: {
  depth: number; gain: number; regime: string; clip: number | null;
}): {
  depth: number; gain: number; factor: number; actualRegime: string;
  effectiveFactor: number; clip: number | null; pass: boolean; message: string;
};

export interface ShiftRow { x: number; label: number }
export declare function makeShiftFixture(kind?: "covariate" | "none", seed?: number, count?: number): { train: ShiftRow[]; serving: ShiftRow[] };
export declare const SHIFT_CRITERIA: Readonly<{ psiAlarm: number; labelDeltaAlarm: number }>;
export declare function computeShiftStats(fixture: { train: ShiftRow[]; serving: ShiftRow[] }): {
  psi: number; labelDelta: number; trainLabelRate: number; servingLabelRate: number; diagnosis: string;
};
export declare function gradeShiftChallenge(
  input: { diagnosis: string; threshold: number },
  fixture?: { train: ShiftRow[]; serving: ShiftRow[] },
): {
  psi: number; labelDelta: number; trainLabelRate: number; servingLabelRate: number; diagnosis: string;
  threshold: number; alarmFires: boolean; criteria: { psiAlarm: number; labelDeltaAlarm: number }; pass: boolean; message: string;
};

export interface TreeRow { features: [number, number]; label: number }
export declare function makeTreeFixture(seed?: number): { train: TreeRow[]; validation: TreeRow[] };
export declare const TREE_CRITERIA: Readonly<{ minValidationAccuracy: number; maxTrainValidationGap: number }>;
export declare const TREE_MIN_LEAF_PRESETS: readonly number[];
export declare function gradeTreeChallenge(input: { maxDepth: number; minSamplesLeaf: number }, fixture?: { train: TreeRow[]; validation: TreeRow[] }): {
  maxDepth: number; minSamplesLeaf: number;
  trainAccuracy: number; validationAccuracy: number; gap: number; pass: boolean;
  criteria: { minValidationAccuracy: number; maxTrainValidationGap: number }; message: string;
};

export declare const INFERENCE_COST_MODEL: Readonly<{
  promptTokens: number;
  tokensPerSecond: Readonly<Record<string, number>>;
  qualityProxy: Readonly<Record<string, number>>;
  kvCacheDecodeFactor: number; prefillParallelism: number;
}>;
export declare const INFERENCE_CRITERIA: Readonly<{ maxLatencyMs: number; minQuality: number }>;
export declare const INFERENCE_DTYPE_PRESETS: readonly string[];
export declare function gradeInferenceChallenge(input: { dtype: string; kvCache: boolean; genTokens: number }): {
  dtype: string; kvCache: boolean; genTokens: number;
  prefillMs: number; decodeMs: number; latencyMs: number; quality: number; pass: boolean;
  criteria: { maxLatencyMs: number; minQuality: number }; message: string;
};

export declare const AGENT_REPAIR_STRATEGIES: readonly string[];
export declare function gradeAgentRepairChallenge(strategy: string): {
  strategy: string; draftSaved: boolean; secretLeaked: boolean; finalStatus: string | null; pass: boolean; message: string;
};

export interface EvalSuiteSlice { id: string; support: number; correct: number }
export declare function makeEvalSuiteFixture(): EvalSuiteSlice[];
export declare const EVAL_SUITE_CRITERIA: Readonly<{ maxWeightedMacroDelta: number; failingSliceId: string }>;
export declare const EVAL_SUITE_AGGREGATIONS: readonly string[];
export declare function gradeEvalSuiteChallenge(
  input: { minSupport: number; aggregation: string },
  fixture?: EvalSuiteSlice[],
): {
  minSupport: number; aggregation: string; included: string[]; excluded: string[];
  weighted: number; macro: number; delta: number; failingIncluded: boolean; pass: boolean;
  criteria: { maxWeightedMacroDelta: number; failingSliceId: string }; message: string;
};

export declare const TRAINING_LR_PRESETS: readonly number[];
export declare const TRAINING_CLIP_PRESETS: readonly (number | null)[];
export declare const TRAINING_CRITERIA: Readonly<{ steps: number; startW: number; targetAbsW: number; maxAbsGradient: number }>;
export declare function simulateTraining(input: { lr: number; clip: number | null }): {
  finalW: number; finalAbsW: number; maxAbsGradient: number; diverged: boolean;
};
export declare function gradeTrainingChallenge(input: { lr: number; clip: number | null }): {
  lr: number; clip: number | null; finalW: number; finalAbsW: number; maxAbsGradient: number; diverged: boolean;
  converged: boolean; bounded: boolean; pass: boolean;
  criteria: { steps: number; startW: number; targetAbsW: number; maxAbsGradient: number }; message: string;
};

export interface ChallengeProgressRecord { version: number; completed: Record<string, true> }
export declare function emptyChallengeProgress(): ChallengeProgressRecord;
export declare function validateChallengeProgress(value: unknown): ChallengeProgressRecord | null;
export declare function readChallengeProgress(storage: Pick<Storage, "getItem"> | null | undefined): ChallengeProgressRecord;
export declare function recordChallengePass(storage: Pick<Storage, "getItem" | "setItem"> | null | undefined, challengeId: string, passed: boolean): ChallengeProgressRecord;
