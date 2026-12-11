const BOUND = 5;
const MAX_LEARNING_RATE = 1;
const FINITE_DIFFERENCE_EPSILON = 1e-6;

export const CHAIN_RULE_ACTIVATIONS = Object.freeze(["identity", "sigmoid", "tanh", "relu"]);

function validateScalar(name, value, bound = BOUND) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number.`);
  }
  if (Math.abs(value) > bound) {
    throw new RangeError(`${name} must be between -${bound} and ${bound}.`);
  }
}

function activate(pre, activation) {
  switch (activation) {
    case "identity": return pre;
    case "sigmoid": return 1 / (1 + Math.exp(-pre));
    case "tanh": return Math.tanh(pre);
    case "relu": return Math.max(0, pre);
    default: throw new RangeError(`Unknown activation "${String(activation)}".`);
  }
}

function activationDerivative(pre, activation) {
  switch (activation) {
    case "identity": return 1;
    case "sigmoid": {
      const value = activate(pre, activation);
      return value * (1 - value);
    }
    case "tanh": {
      const value = Math.tanh(pre);
      return 1 - value * value;
    }
    case "relu": return pre > 0 ? 1 : 0;
    default: throw new RangeError(`Unknown activation "${String(activation)}".`);
  }
}

function lossFor(x, w, b, target, activation) {
  const z = activate(w * x + b, activation);
  const error = z - target;
  return 0.5 * error * error;
}

/**
 * One-node chain z = act(w*x + b), L = 0.5*(z - target)^2.
 * Forward values, local derivatives, the backward chain-rule products,
 * a central finite-difference check for dL/dw, and one gradient step.
 */
export function inspectChainRule(request) {
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new TypeError("Chain-rule request must be an object.");
  }
  const { x, w, b, target, lr, activation } = request;
  validateScalar("x", x);
  validateScalar("w", w);
  validateScalar("b", b);
  validateScalar("target", target);
  validateScalar("lr", lr, MAX_LEARNING_RATE);
  if (lr < 0) throw new RangeError(`lr must be between 0 and ${MAX_LEARNING_RATE}.`);
  if (!CHAIN_RULE_ACTIVATIONS.includes(activation)) {
    throw new RangeError(`Unknown activation "${String(activation)}". Expected one of: ${CHAIN_RULE_ACTIVATIONS.join(", ")}.`);
  }

  const preActivation = w * x + b;
  const z = activate(preActivation, activation);
  const error = z - target;
  const loss = 0.5 * error * error;
  const derivative = activationDerivative(preActivation, activation);

  const gradZ = error;
  const gradPreActivation = gradZ * derivative;
  const gradW = gradPreActivation * x;
  const gradB = gradPreActivation;
  const gradX = gradPreActivation * w;

  const fdGradW = (
    lossFor(x, w + FINITE_DIFFERENCE_EPSILON, b, target, activation)
    - lossFor(x, w - FINITE_DIFFERENCE_EPSILON, b, target, activation)
  ) / (2 * FINITE_DIFFERENCE_EPSILON);

  const nextW = w - lr * gradW;
  const nextB = b - lr * gradB;
  const nextLoss = lossFor(x, nextW, nextB, target, activation);

  return {
    x, w, b, target, lr, activation,
    preActivation,
    z,
    error,
    loss,
    localDerivatives: {
      dLossDZ: gradZ,
      dActivationDPre: derivative,
      dPreDW: x,
      dPreDB: 1,
      dPreDX: w,
    },
    gradients: { dLdW: gradW, dLdB: gradB, dLdX: gradX },
    finiteDifferenceGradW: fdGradW,
    finiteDifferenceDeviation: Math.abs(fdGradW - gradW),
    gradientStep: { nextW, nextB, nextLoss, lossDelta: nextLoss - loss },
    isDeadRelu: activation === "relu" && preActivation <= 0,
  };
}

export const CHAIN_RULE_LIMITS = Object.freeze({
  bound: BOUND,
  maxLearningRate: MAX_LEARNING_RATE,
});
