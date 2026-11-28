import type { GuestRunSnapshot } from "./guest-runs";

export const MAX_QUESTION_CHARS: number;
export const COPILOT_PROVENANCE: string;

export type SnapshotValidation =
  | { valid: true; snapshot: GuestRunSnapshot }
  | { valid: false; reason: string };

export interface GroundedFact { label: string; value: string; meaning: string; }
export interface GroundedAnswer {
  status: "answered" | "unavailable" | "invalid-question" | "unsupported-topic";
  answer: string;
  facts: GroundedFact[];
  references?: Array<{ label: string; href: string }>;
  provenance: string;
}

export function validateGuestRunSnapshot(value: unknown): SnapshotValidation;
export function answerGroundedQuestion(snapshot: unknown, question: unknown): GroundedAnswer;
export function compareGroundedRuns(left: unknown, right: unknown): {
  compatible: boolean;
  reason?: string;
  changed?: { C: { from: number; to: number } | null; noise: { from: number; to: number } | null };
  meanAbsoluteGridChange: number | null;
  interpretation?: string;
};
