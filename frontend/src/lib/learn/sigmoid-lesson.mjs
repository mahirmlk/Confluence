export const LESSON_PROGRESS_KEY = "confluence.learn.progress.v1";
export const LESSON_PROGRESS_VERSION = 1;
export const LOGISTIC_LESSON_ID = "logistic-probability-01";
export const MAX_SCORE_MAGNITUDE = 12;
export const MAX_PROGRESS_ATTEMPTS = 1_000;

export const SIGMOID_CHALLENGE = Object.freeze({ id: "sigmoid-at-one", score: 1, tolerance: 0.002 });

const ALLOWED_MODULE_IDS = new Set([LOGISTIC_LESSON_ID]);

export function sigmoid(score) {
  if (!Number.isFinite(score) || Math.abs(score) > MAX_SCORE_MAGNITUDE) {
    throw new RangeError(`Score must be finite and between -${MAX_SCORE_MAGNITUDE} and ${MAX_SCORE_MAGNITUDE}.`);
  }
  if (score >= 0) return 1 / (1 + Math.exp(-score));
  const exponential = Math.exp(score);
  return exponential / (1 + exponential);
}

export function classifyAtThreshold(score, threshold) {
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new RangeError("Decision threshold must be between 0 and 1.");
  }
  const probability = sigmoid(score);
  return { score, probability, threshold, predictedClass: probability >= threshold ? 1 : 0 };
}

export function createSigmoidArtifact(score, threshold) {
  const outputs = classifyAtThreshold(score, threshold);
  return {
    schema: "confluence.learn.sigmoid.v1",
    contentVersion: "1.0.0",
    experiment: "formula-only logistic probability and threshold",
    mode: "live computation",
    formula: "p = 1 / (1 + exp(-z)); class = 1 when p >= threshold",
    inputs: { score, threshold },
    outputs,
    limitations: ["No fitted model or dataset is used.", "Probability is not a calibration or accuracy claim."],
  };
}

export function makeSigmoidCurve(pointCount = 65) {
  if (!Number.isInteger(pointCount) || pointCount < 3 || pointCount > 201) {
    throw new RangeError("Curve point count must be an integer from 3 to 201.");
  }
  return Array.from({ length: pointCount }, (_, index) => {
    const score = -8 + (16 * index) / (pointCount - 1);
    return { score, probability: sigmoid(score) };
  });
}

export function gradeSigmoidAnswer(answer) {
  if (typeof answer !== "string" || !answer.trim()) {
    return { valid: false, correct: false, expected: sigmoid(SIGMOID_CHALLENGE.score), difference: null };
  }
  const value = Number(answer.trim());
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    return { valid: false, correct: false, expected: sigmoid(SIGMOID_CHALLENGE.score), difference: null };
  }
  const expected = sigmoid(SIGMOID_CHALLENGE.score);
  const difference = Math.abs(value - expected);
  return { valid: true, correct: difference <= SIGMOID_CHALLENGE.tolerance, expected, difference };
}

export function emptyLessonProgress() {
  return {
    version: LESSON_PROGRESS_VERSION,
    completedModules: [],
    attemptsByModule: {},
    updatedAt: null,
  };
}

export function validateLessonProgress(value) {
  const allowedKeys = new Set(["version", "completedModules", "attemptsByModule", "updatedAt"]);
  if (!value || typeof value !== "object" || Array.isArray(value)
    || Object.keys(value).some((key) => !allowedKeys.has(key))
    || Object.keys(value).length !== allowedKeys.size
    || value.version !== LESSON_PROGRESS_VERSION
    || !Array.isArray(value.completedModules)
    || !value.completedModules.every((moduleId) => typeof moduleId === "string" && ALLOWED_MODULE_IDS.has(moduleId))
    || new Set(value.completedModules).size !== value.completedModules.length
    || !value.attemptsByModule || typeof value.attemptsByModule !== "object" || Array.isArray(value.attemptsByModule)
    || Object.keys(value.attemptsByModule).some((moduleId) => !ALLOWED_MODULE_IDS.has(moduleId))) {
    return false;
  }
  if (!Object.values(value.attemptsByModule).every((count) => Number.isInteger(count) && count >= 0 && count <= MAX_PROGRESS_ATTEMPTS)) return false;
  if (value.updatedAt !== null && (typeof value.updatedAt !== "string" || !Number.isFinite(Date.parse(value.updatedAt)))) return false;
  const attempts = value.attemptsByModule[LOGISTIC_LESSON_ID] ?? 0;
  if ((value.completedModules.includes(LOGISTIC_LESSON_ID) && attempts < 1)
    || (attempts > 0 && value.updatedAt === null)
    || (attempts === 0 && value.updatedAt !== null)) return false;
  return true;
}

export function readLessonProgress(storage) {
  try {
    const raw = storage.getItem(LESSON_PROGRESS_KEY);
    if (raw === null) return { progress: emptyLessonProgress(), status: "empty" };
    const value = JSON.parse(raw);
    return validateLessonProgress(value)
      ? { progress: value, status: "loaded" }
      : { progress: emptyLessonProgress(), status: "corrupt" };
  } catch {
    return { progress: emptyLessonProgress(), status: "unavailable" };
  }
}

export function recordLessonAttempt(progress, correct, timestamp = new Date().toISOString()) {
  if (!validateLessonProgress(progress)) throw new TypeError("Cannot update invalid lesson progress.");
  if (typeof correct !== "boolean" || typeof timestamp !== "string" || !Number.isFinite(Date.parse(timestamp))) {
    throw new TypeError("Attempt outcome and timestamp are invalid.");
  }
  const attempts = progress.attemptsByModule[LOGISTIC_LESSON_ID] ?? 0;
  return {
    version: LESSON_PROGRESS_VERSION,
    completedModules: correct && !progress.completedModules.includes(LOGISTIC_LESSON_ID)
      ? [...progress.completedModules, LOGISTIC_LESSON_ID]
      : [...progress.completedModules],
    attemptsByModule: { ...progress.attemptsByModule, [LOGISTIC_LESSON_ID]: Math.min(MAX_PROGRESS_ATTEMPTS, attempts + 1) },
    updatedAt: timestamp,
  };
}

export function writeLessonProgress(storage, progress) {
  if (!validateLessonProgress(progress)) return false;
  try {
    storage.setItem(LESSON_PROGRESS_KEY, JSON.stringify(progress));
    return true;
  } catch {
    return false;
  }
}

export function clearLessonProgress(storage) {
  try {
    storage.removeItem(LESSON_PROGRESS_KEY);
    return true;
  } catch {
    return false;
  }
}
