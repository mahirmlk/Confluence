const DIMENSION = 2;
const MAX_COMPONENT_MAGNITUDE = 5;
const TOLERANCE = 1e-12;

function validateVector(name, value) {
  if (!Array.isArray(value) || value.length !== DIMENSION) {
    throw new TypeError(`${name} must contain exactly ${DIMENSION} components.`);
  }
  for (const component of value) {
    if (typeof component !== "number" || !Number.isFinite(component)) {
      throw new TypeError(`${name} components must be finite numbers.`);
    }
    if (Math.abs(component) > MAX_COMPONENT_MAGNITUDE) {
      throw new RangeError(`${name} components must be between -${MAX_COMPONENT_MAGNITUDE} and ${MAX_COMPONENT_MAGNITUDE}.`);
    }
  }
}

function canonicalZero(value) {
  return value === 0 ? 0 : value;
}

export function inspectVectors(vectorA, vectorB) {
  validateVector("vectorA", vectorA);
  validateVector("vectorB", vectorB);

  const dot = vectorA[0] * vectorB[0] + vectorA[1] * vectorB[1];
  const normA = Math.hypot(...vectorA);
  const normB = Math.hypot(...vectorB);
  const rawCosine = normA <= TOLERANCE || normB <= TOLERANCE ? null : dot / (normA * normB);
  const cosineSimilarity = rawCosine === null ? null : Math.max(-1, Math.min(1, rawCosine));
  const angleRadians = cosineSimilarity === null
    ? null
    : Math.acos(Math.max(-1, Math.min(1, cosineSimilarity)));
  const distance = Math.hypot(vectorA[0] - vectorB[0], vectorA[1] - vectorB[1]);
  const projectionScale = normB <= TOLERANCE ? null : dot / (normB * normB);
  const projectionOnB = projectionScale === null
    ? null
    : [canonicalZero(projectionScale * vectorB[0]), canonicalZero(projectionScale * vectorB[1])];
  const rejectionFromB = projectionOnB === null
    ? null
    : [canonicalZero(vectorA[0] - projectionOnB[0]), canonicalZero(vectorA[1] - projectionOnB[1])];

  return {
    vectorA: [...vectorA],
    vectorB: [...vectorB],
    dot,
    normA,
    normB,
    cosineSimilarity,
    angleRadians,
    angleDegrees: angleRadians === null ? null : angleRadians * 180 / Math.PI,
    distance,
    projectionScale,
    projectionOnB,
    rejectionFromB,
  };
}

export function formatVector(vector) {
  return `(${vector.map((value) => Number(value.toFixed(4))).join(", ")})`;
}

export const VECTOR_LIMITS = Object.freeze({ dimension: DIMENSION, componentMagnitude: MAX_COMPONENT_MAGNITUDE });
