export declare const LEARNING_PATHS_VERSION: 1;
export declare const LEARNING_PATHS_PROGRESS_KEY: string;

export interface LearningPathStep {
  id: string;
  title: string;
  href: string;
  kind: string;
  blurb: string;
}

export interface LearningPath {
  id: string;
  title: string;
  summary: string;
  steps: readonly LearningPathStep[];
}

export declare const LEARNING_PATHS: readonly LearningPath[];

export interface PathProgressRecord {
  version: number;
  completed: Record<string, true>;
}

export declare function validateLearningPaths(paths?: readonly LearningPath[]): true;
export declare function emptyPathProgress(): PathProgressRecord;
export declare function validatePathProgress(value: unknown): PathProgressRecord | null;
export declare function readPathProgress(storage: Pick<Storage, "getItem"> | null | undefined): PathProgressRecord;
export declare function writePathProgress(storage: Pick<Storage, "setItem">, progress: unknown): boolean;
export declare function togglePathStep(progress: unknown, stepId: string): PathProgressRecord;
export declare function clearPathProgress(storage: Pick<Storage, "removeItem">): boolean;
export declare function pathProgress(path: LearningPath, progress: unknown): {
  done: number;
  total: number;
  percent: number;
  complete: boolean;
  nextStep: LearningPathStep | null;
};
