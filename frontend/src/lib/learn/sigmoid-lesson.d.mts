export const LESSON_PROGRESS_KEY: string;
export const LESSON_PROGRESS_VERSION: 1;
export const LOGISTIC_LESSON_ID: "logistic-probability-01";
export const MAX_SCORE_MAGNITUDE: 12;
export const MAX_PROGRESS_ATTEMPTS: 1000;
export const SIGMOID_CHALLENGE: Readonly<{ id: "sigmoid-at-one"; score: 1; tolerance: 0.002 }>;

export interface LessonProgress {
  version: 1;
  completedModules: string[];
  attemptsByModule: Record<string, number>;
  updatedAt: string | null;
}
export interface LessonStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}
export type SigmoidCurvePoint = { score: number; probability: number };

export function sigmoid(score: number): number;
export function classifyAtThreshold(score: number, threshold: number): { score: number; probability: number; threshold: number; predictedClass: 0 | 1 };
export function createSigmoidArtifact(score: number, threshold: number): {
  schema: "confluence.learn.sigmoid.v1";
  contentVersion: "1.0.0";
  experiment: string;
  mode: "live computation";
  formula: string;
  inputs: { score: number; threshold: number };
  outputs: { score: number; probability: number; threshold: number; predictedClass: 0 | 1 };
  limitations: string[];
};
export function makeSigmoidCurve(pointCount?: number): SigmoidCurvePoint[];
export function gradeSigmoidAnswer(answer: unknown): { valid: boolean; correct: boolean; expected: number; difference: number | null };
export function emptyLessonProgress(): LessonProgress;
export function validateLessonProgress(value: unknown): value is LessonProgress;
export function readLessonProgress(storage: LessonStorage): { progress: LessonProgress; status: "empty" | "loaded" | "corrupt" | "unavailable" };
export function recordLessonAttempt(progress: LessonProgress, correct: boolean, timestamp?: string): LessonProgress;
export function writeLessonProgress(storage: LessonStorage, progress: LessonProgress): boolean;
export function clearLessonProgress(storage: LessonStorage): boolean;
