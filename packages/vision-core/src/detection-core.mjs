/**
 * Bounding-box geometry and greedy NMS for the CV detection lesson.
 * Boxes are {x, y, width, height} in image coordinates (top-left origin);
 * detections add {score, label}. All pure deterministic arithmetic.
 */

function assertBox(box, name = "Box") {
  if (!box || typeof box !== "object"
    || ![box.x, box.y, box.width, box.height].every((v) => Number.isFinite(v))
    || box.width <= 0 || box.height <= 0) {
    throw new RangeError(`${name} needs finite x/y and positive width/height.`);
  }
  return box;
}

/** Intersection-over-union in [0, 1]; disjoint or merely touching boxes give 0. */
export function intersectionOverUnion(a, b) {
  assertBox(a, "First box");
  assertBox(b, "Second box");
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union <= 0 ? 0 : intersection / union;
}

/**
 * Greedy non-maximum suppression: sort by descending score, keep a box
 * unless it overlaps an already-kept box of the same label above the
 * IoU threshold. Boxes below `scoreThreshold` are dropped first.
 */
export function nonMaximumSuppression(detections, { iouThreshold = 0.5, scoreThreshold = 0 } = {}) {
  if (!Array.isArray(detections)) throw new RangeError("Detections must be an array.");
  if (!Number.isFinite(iouThreshold) || iouThreshold < 0 || iouThreshold > 1) {
    throw new RangeError("IoU threshold must be between 0 and 1.");
  }
  if (!Number.isFinite(scoreThreshold) || scoreThreshold < 0 || scoreThreshold > 1) {
    throw new RangeError("Score threshold must be between 0 and 1.");
  }
  const pool = detections
    .map((detection, index) => {
      assertBox(detection, `Detection ${index}`);
      if (!Number.isFinite(detection.score) || detection.score < 0 || detection.score > 1) {
        throw new RangeError(`Detection ${index} score must be between 0 and 1.`);
      }
      return { ...detection, label: detection.label ?? "object", order: index };
    })
    .filter((detection) => detection.score >= scoreThreshold)
    .sort((a, b) => b.score - a.score || a.order - b.order);

  const kept = [];
  for (const candidate of pool) {
    const suppressed = kept.some(
      (other) => other.label === candidate.label && intersectionOverUnion(other, candidate) > iouThreshold,
    );
    if (!suppressed) kept.push(candidate);
  }
  return kept.map(({ order, ...detection }) => detection);
}

/**
 * Greedy matching evaluation: each prediction (in given order) claims the
 * highest-IoU unmatched ground-truth box of the same label at ≥ threshold.
 * `predictions` should already be NMS-filtered/thresholded by the caller.
 * Missing (null) precision/recall are reported as null, never 0-by-default
 * division tricks: precision is null when there are no predictions.
 */
export function evaluateDetections(groundTruth, predictions, { iouThreshold = 0.5 } = {}) {
  if (!Array.isArray(groundTruth) || !Array.isArray(predictions)) {
    throw new RangeError("Ground truth and predictions must be arrays.");
  }
  if (!Number.isFinite(iouThreshold) || iouThreshold < 0 || iouThreshold > 1) {
    throw new RangeError("IoU threshold must be between 0 and 1.");
  }
  const claimed = new Set();
  let truePositives = 0;
  for (const prediction of predictions) {
    assertBox(prediction, "Prediction");
    let bestIndex = -1;
    let bestIou = iouThreshold;
    groundTruth.forEach((truth, index) => {
      assertBox(truth, "Ground-truth box");
      if (claimed.has(index)) return;
      if ((truth.label ?? "object") !== (prediction.label ?? "object")) return;
      const iou = intersectionOverUnion(truth, prediction);
      if (iou >= bestIou) { bestIou = iou; bestIndex = index; }
    });
    if (bestIndex >= 0) {
      claimed.add(bestIndex);
      truePositives += 1;
    }
  }
  const falsePositives = predictions.length - truePositives;
  const falseNegatives = groundTruth.length - truePositives;
  return {
    truePositives,
    falsePositives,
    falseNegatives,
    precision: predictions.length === 0 ? null : truePositives / predictions.length,
    recall: groundTruth.length === 0 ? null : truePositives / groundTruth.length,
    iouThreshold,
  };
}
