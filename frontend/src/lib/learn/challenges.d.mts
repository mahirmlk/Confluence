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

export interface ChallengeProgressRecord { version: number; completed: Record<string, true> }
export declare function emptyChallengeProgress(): ChallengeProgressRecord;
export declare function validateChallengeProgress(value: unknown): ChallengeProgressRecord | null;
export declare function readChallengeProgress(storage: Pick<Storage, "getItem"> | null | undefined): ChallengeProgressRecord;
export declare function recordChallengePass(storage: Pick<Storage, "getItem" | "setItem"> | null | undefined, challengeId: string, passed: boolean): ChallengeProgressRecord;
