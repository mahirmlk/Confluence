/**
 * Direct Preference Optimization arithmetic for the DPO paper page.
 *
 * DPO maximizes log σ(β·[(logπ(y_w|x) − logπ_ref(y_w|x)) − (logπ(y_l|x) − logπ_ref(y_l|x))])
 * over chosen/rejected response pairs. The bracketed term times β is the
 * implicit reward margin; σ of it is the model's implied win probability
 * for the chosen response. Exact formulas only — no policy is trained here.
 */

export function sigmoid(value: number): number {
  if (!Number.isFinite(value)) throw new Error("Sigmoid input must be finite.");
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const e = Math.exp(value);
  return e / (1 + e);
}

function assertLogProbs(values: Array<[string, number]>): void {
  for (const [name, value] of values) {
    if (!Number.isFinite(value) || value > 0) {
      throw new Error(`${name} log-probability must be finite and ≤ 0 (it is a log of a probability).`);
    }
  }
}

function assertBeta(beta: number): void {
  if (!Number.isFinite(beta) || beta <= 0 || beta > 10) {
    throw new Error("β must be between 0 (exclusive) and 10.");
  }
}

/** Log-ratio advantage of a response under the policy vs the reference model. */
export function logRatioAdvantage(policyLogProb: number, referenceLogProb: number): number {
  assertLogProbs([["Policy", policyLogProb], ["Reference", referenceLogProb]]);
  return policyLogProb - referenceLogProb;
}

/** Implicit reward r̂(x, y) = β·(logπ(y|x) − logπ_ref(y|x)) up to the partition term. */
export function implicitReward(policyLogProb: number, referenceLogProb: number, beta: number): number {
  assertBeta(beta);
  return beta * logRatioAdvantage(policyLogProb, referenceLogProb);
}

/** DPO loss −log σ(β·(advantage_w − advantage_l)) for one preference pair. */
export function dpoLoss(chosenLogProb: number, chosenRefLogProb: number, rejectedLogProb: number, rejectedRefLogProb: number, beta: number): number {
  assertBeta(beta);
  const margin = implicitReward(chosenLogProb, chosenRefLogProb, beta)
    - implicitReward(rejectedLogProb, rejectedRefLogProb, beta);
  const p = sigmoid(margin);
  return -Math.log(Math.max(p, 1e-300));
}

/** Model-implied probability that the chosen response beats the rejected one: σ(β·Δ). */
export function winProbability(chosenLogProb: number, chosenRefLogProb: number, rejectedLogProb: number, rejectedRefLogProb: number, beta: number): number {
  assertBeta(beta);
  const margin = implicitReward(chosenLogProb, chosenRefLogProb, beta)
    - implicitReward(rejectedLogProb, rejectedRefLogProb, beta);
  return sigmoid(margin);
}
