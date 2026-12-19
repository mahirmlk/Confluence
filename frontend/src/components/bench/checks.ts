export const checks: Record<string, [string, number, string]> = {
  vectors: [
    "At 60°, double both lengths from 2 and 3 to 4 and 6. What is the new dot product?",
    12,
    "The cosine is still 0.5. The product of lengths quadruples to 24, so the dot product quadruples from 3 to 12.",
  ],
  matrices: [
    "A scanner stretches a page by 3 horizontally and −2 vertically. What area does an original 4 cm² stamp occupy in cm²?",
    24,
    "The signed determinant is −6. Multiply the original area by its magnitude, 6. The reflection changes orientation.",
  ],
  "span-bases": [
    "Use (1,0) and (1,0.25) to reach (2,1). What coefficient goes on the first arrow?",
    -2,
    "You need four copies of the second arrow to get height one. That lands at (4,1). Subtract two copies of the first arrow.",
  ],
  "matrix-svd": [
    "A different matrix has singular values 6 and 2. What percentage of squared energy survives a rank-one approximation?",
    90,
    "The larger direction accounts for 36 of 40 squared units. The discarded direction can still be decisive for a particular input.",
  ],
  "discrete-probability": [
    "Two independent attempts now each succeed 20% of the time. What percentage of rounds have exactly one hit?",
    32,
    "Hit then miss and miss then hit each have probability 0.16. Two hits account for another 4% of rounds.",
  ],
  bayes: [
    "In a batch of 1,000, 100 parts are defective. The test catches 90% of defects and flags 10% of good parts. What percentage of alerts are true?",
    50,
    "There are 90 real alerts and 90 false ones. The relevant denominator is 180 alerts, even though the test saw 1,000 parts.",
  ],
  "sampling-statistics": [
    "You collect 36 independent observations with population standard deviation 18 seconds. What is the standard error of their mean in seconds?",
    3,
    "Divide 18 by √36. Repeating a single reading 36 times would violate independence.",
  ],
  "info-theory": [
    "You forecast a fair coin for every toss. How many bits per toss does that cost on a coin that always lands heads?",
    1,
    "Each observed head costs −log₂(0.5) = 1 bit. A perfectly informed forecast would cost zero here.",
  ],
  "mutual-information": [
    "The input is always zero. A noiseless channel copies it. How many bits of mutual information does each observation provide?",
    0,
    "The output is predictable before the reading. The source entropy was zero, so perfect copying cannot remove any uncertainty.",
  ],
  derivatives: [
    "Switch to f(x) = x². At x = 3 use h = 0.5. What is the centred slope?",
    6,
    "Subtract 2.5² from 3.5² and divide by 1. The equal quadratic terms cancel exactly.",
  ],
  "multivariable-calculus": [
    "Keep gradient (2,4). What is the slope along the unit direction (−0.8,0.6)?",
    0.8,
    "Multiply corresponding components and add. The horizontal loss of 1.6 offsets part of the vertical gain of 2.4.",
  ],
  "chain-rule": [
    "Keep input 2 and target 1. At weight zero the sigmoid gives 0.5. What is the gradient of the half-squared loss with respect to the weight?",
    -0.25,
    "Multiply the error −0.5 by the sigmoid slope 0.25 and the input 2. A descent step increases the weight.",
  ],
  optimization: [
    "Start at x = 3 with the same quadratic and a learning rate of 0.375. Where are you after two steps?",
    0.75,
    "The multiplier is −0.5. The path is 3 → −1.5 → 0.75. Alternating signs can coexist with convergence.",
  ],
  "classical-ml-workspace": [
    "At k = 5, relabel the closest blue point red. What percentage of the five votes are now blue?",
    40,
    "Only positions four and five remain blue. A single annotation changed the winning class without changing distances.",
  ],
  "logistic-regression": [
    "A false alarm costs 1 and a missed positive costs 5. Using the six cases above, what is the total cost at a 35% threshold?",
    2,
    "The positive at 35% qualifies. Only the negatives at 44% and 55% are errors. Eliminating all false alarms would cost more.",
  ],
  "pipeline-engineering": [
    "Fit a mean on 2, 4 and 9, then centre a new value of 20. What is its transformed value?",
    15,
    "The fitted mean is 5. Apply the stored mean to the new row. Recomputing it would change the coordinate system.",
  ],
  forecasting: [
    "Suppose the next three actuals are 11, 9 and 14. What is the MAE of always predicting 10?",
    2,
    "The absolute errors are 1, 1 and 4. Average them after taking magnitudes so opposite errors cannot cancel.",
  ],
  "neural-network": [
    "Set the hidden bias to 2. Change the readout to the first activation minus twice the second. What is the output?",
    1,
    "The activations are 3 and 1. Changing a readout weight changes the output without changing which hidden units fire.",
  ],
  "computer-vision": [
    "The centre is 64. One direct neighbour rises from 64 to 80. What is the new signed filter response?",
    -16,
    "Only one term changes. Its coefficient is −1, so the response falls by 16. A corner change would have no effect on this filter.",
  ],
  "reinforcement-learning": [
    "At discount 0.8 the reward of 10 arrives after two steps instead of three. What is its present value?",
    6.4,
    "Two discounts give 10 × 0.8². Moving the reward earlier increases its present value even with the same payout.",
  ],
  "generative-diffusion": [
    "Start at −4 and retain 25% signal power. What is the conditional mean with zero-mean noise?",
    -2,
    "The signal amplitude is √0.25 = 0.5. Multiply by −4. Individual samples vary around that mean.",
  ],
  "flow-matching": [
    "Start at 2 with velocity equal to position. Take two Euler steps of length 0.5. Where do you finish?",
    4.5,
    "Step one adds 1. The next velocity is 3, so step two adds 1.5. Reusing the initial velocity would give 4.",
  ],
  "tokenizer-position": [
    "Tokenise ababa using only the ab rule. How many tokens remain?",
    3,
    "The result is [ab, ab, a]. The last byte is still present even though it has no partner.",
  ],
  "transformer-microscope": [
    "Three scores are equal. The third position is masked. The values are 3, 9 and 90. What is the mixed value?",
    6,
    "Only the first two positions enter the normalisation. Each has weight 0.5, so even a very large masked value contributes zero.",
  ],
  "text-generation": [
    "Two logits are 4 and 4. At temperature 0.2, what percentage goes to the first token?",
    50,
    "Both scaled logits remain equal. Lowering the temperature cannot break this tie.",
  ],
  "inference-efficiency": [
    "At 2,048 tokens, four independent sequences use the same model with no sharing. How many MiB of KV cache are needed in total?",
    1024,
    "One sequence uses 256 MiB. Four require 1,024 MiB before allocation overhead, model weights or activations.",
  ],
  retrieval: [
    "There are still three relevant passages. A reranker puts them at positions 1, 2 and 3. What is precision at five as a percentage?",
    60,
    "Three of the five returned passages are useful. Recall is already 100% at rank three, so the final two passages only add context.",
  ],
  "agent-workflow": [
    "A valid request scores 60 and an unsupported one scores 70. How many single minimum thresholds can accept the valid one and reject the unsupported one?",
    0,
    "Accepting the 60 forces acceptance of 70. The ranking itself needs work, or the system needs a second signal.",
  ],
  "agent-guardrails": [
    "Three approved writes arrive. One is unlisted, one has invalid arguments and the third passes both checks. How many execute under this policy?",
    1,
    "Consent satisfies only one condition. It cannot repair missing permission or invalid input.",
  ],
  "agent-evaluation": [
    "A new suite schedules 10 cases. Six pass, two fail and two never finish. What is the pass rate among completed cases as a percentage?",
    75,
    "Eight finished, so the rate is 6/8. Coverage is 8/10. Reporting both distinguishes poor results from missing observations.",
  ],
};
