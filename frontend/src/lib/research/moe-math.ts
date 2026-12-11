/**
 * Router arithmetic for the MoE (Switch Transformer) paper page.
 *
 * A router computes softmax probabilities over E experts per token and
 * (in Switch) dispatches each token to its single top-1 expert. Training
 * adds an auxiliary load-balancing loss E·Σᵢ fᵢ·Pᵢ, where fᵢ is the
 * fraction of tokens dispatched to expert i and Pᵢ the mean router
 * probability assigned to it. Exact small computations; no experts run here.
 */

function assertLogits(logits: number[]): void {
  if (!Array.isArray(logits) || logits.length < 2 || logits.length > 64
    || !logits.every((value) => Number.isFinite(value))) {
    throw new Error("Router logits must be 2–64 finite numbers.");
  }
}

export function softmax(logits: number[]): number[] {
  assertLogits(logits);
  const max = Math.max(...logits);
  const exps = logits.map((value) => Math.exp(value - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map((value) => value / total);
}

export interface Top1Routing {
  probabilities: number[];
  expert: number;
  probability: number;
}

/** Switch-style top-1 dispatch for one token. */
export function top1Routing(logits: number[]): Top1Routing {
  const probabilities = softmax(logits);
  let expert = 0;
  for (let i = 1; i < probabilities.length; i += 1) {
    if (probabilities[i] > probabilities[expert]) expert = i;
  }
  return { probabilities, expert, probability: probabilities[expert] };
}

/**
 * Load-balancing loss E·Σᵢ fᵢ·Pᵢ over a batch of token logit rows.
 * fᵢ: fraction of tokens whose top-1 expert is i; Pᵢ: mean router
 * probability for expert i. Minimum is 1 at perfect balance.
 */
export function loadBalancingLoss(batchLogits: number[][]): number {
  if (!Array.isArray(batchLogits) || batchLogits.length === 0 || batchLogits.length > 4096) {
    throw new Error("Batch must contain 1–4096 token logit rows.");
  }
  const experts = batchLogits[0].length;
  assertLogits(batchLogits[0]);
  const dispatchCounts = new Array<number>(experts).fill(0);
  const probSums = new Array<number>(experts).fill(0);
  for (const logits of batchLogits) {
    if (!Array.isArray(logits) || logits.length !== experts) {
      throw new Error("Every token row must have the same number of expert logits.");
    }
    const routing = top1Routing(logits);
    dispatchCounts[routing.expert] += 1;
    routing.probabilities.forEach((p, i) => { probSums[i] += p; });
  }
  let loss = 0;
  for (let i = 0; i < experts; i += 1) {
    const f = dispatchCounts[i] / batchLogits.length;
    const p = probSums[i] / batchLogits.length;
    loss += f * p;
  }
  return experts * loss;
}

/** Per-expert token capacity: ceil(capacityFactor · tokens / experts). */
export function expertCapacity(tokenCount: number, expertCount: number, capacityFactor: number): number {
  if (!Number.isInteger(tokenCount) || tokenCount < 1 || tokenCount > 1_000_000) {
    throw new Error("Token count must be an integer between 1 and 1000000.");
  }
  if (!Number.isInteger(expertCount) || expertCount < 1 || expertCount > 1024) {
    throw new Error("Expert count must be an integer between 1 and 1024.");
  }
  if (!Number.isFinite(capacityFactor) || capacityFactor <= 0 || capacityFactor > 4) {
    throw new Error("Capacity factor must be between 0 (exclusive) and 4.");
  }
  return Math.ceil((capacityFactor * tokenCount) / expertCount);
}
