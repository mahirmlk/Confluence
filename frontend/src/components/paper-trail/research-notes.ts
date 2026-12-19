import type { PaperSlug } from "./papers";

type ResearchNote = { title: string; paragraphs: [string, string] };

export const RESEARCH_NOTES: Record<PaperSlug, ResearchNote> = {
  attention: {
    title: "What the matrix hides",
    paragraphs: [
      "The compact equation covers several choices that matter in an implementation. A decoder applies its causal mask to scores before softmax. An encoder usually allows every source position to read every other source position. Cross-attention instead forms queries from the decoder state and keys and values from the encoder output. Their query and key sequence lengths can differ, so the score matrix need not be square. In all three cases, each query row is normalized over the keys that row may read. The page displays only the causal case; keep that restriction in mind when comparing it with the translation model in the paper.",
      "Multiple heads apply separate projections before this operation. Head outputs are concatenated and projected again, so two heads can mix different information even when they see the same tokens. A head's high weight should be read alongside its value vectors: a weight says how strongly a value enters this particular sum, not what that value represents after later layers. Compare a score with its normalized weight and then inspect the other scores in the row. The same raw score can yield a different weight when competing keys change. That dependency explains why adding a token may redistribute attention without changing an existing query-key dot product."
    ]
  },
  resnet: {
    title: "From a scalar path to a network",
    paragraphs: [
      "For a vector block, the branch Jacobian is a matrix, and different input directions can be amplified or suppressed by different amounts. The scalar slider compresses this behavior into one local derivative a. That makes the identity term easy to see, but it cannot predict the singular values of a trained network's full Jacobian. In a chain of residual blocks, each factor is I+J_F. Expanding the product reveals paths that skip one or more branch Jacobians; this is the algebraic reason the shortcut offers a direct route. It does not guarantee a stable route after arbitrary normalization, activation and optimizer updates.",
      "A shortcut addition also imposes an engineering constraint: its operands must have matching shape. When a stage changes spatial resolution or channel count, a projection shortcut can map the input to the new shape. That projection is learned, so it no longer contributes a literal identity Jacobian. Trace the height, width and channel dimensions through one block before reasoning about its gradient. The plotted plain and residual factors answer a narrow optimization question. Whether a deeper architecture improves held-out image classification requires data, training choices and evaluation beyond the page's scalar calculation."
    ]
  },
  lora: {
    title: "Where the savings come from",
    paragraphs: [
      "The parameter ratio is a property of one adapted matrix. A full transformer contains many matrices, embeddings and normalization parameters, and an application may attach adapters to only selected projections. To estimate the trainable budget of a real model, add r(d_in+d_out) for each adapted matrix, then include any separately trained biases or heads. The frozen base still has to be stored and used in a forward pass. During training, however, the optimizer tracks states for the small adapter rather than a dense update to every base weight. Memory savings therefore depend on which weights are frozen, optimizer choice, activation storage and numerical precision, as well as rank.",
      "Rank controls expressiveness. Because rank(BA)≤r, an adapter of rank one can express only an outer-product direction in the weight change. Increasing r expands the set of possible changes but raises parameters and the two small matrix products in the unmerged path. The page's planted example demonstrates exact recovery for an update deliberately constructed at low rank. It cannot show that the best update for an unfamiliar task is low rank. In deployment, one can keep adapters separate to switch tasks or merge one into the base for a single linear inference map; the equality check tests arithmetic, not task accuracy."
    ]
  },
  "flash-attention": {
    title: "Why moving bytes matters",
    paragraphs: [
      "Dense attention first forms scores for every query-key pair. A straightforward implementation may write that n by n matrix to high-bandwidth memory, read it for softmax, write probabilities, and read them again for multiplication by values. For n=1024 and four bytes per element, one such matrix occupies 4,194,304 bytes per head. Keeping both score and probability matrices would require roughly twice that amount, before queries, keys, values, outputs and training intermediates. These figures are storage estimates for a simple materialized path, not a measured memory trace. The page lets you change n and element width to see their quadratic contribution.",
      "FlashAttention reorganizes the same dense calculation into tiles that fit in faster on-chip storage. A query tile meets successive key-value tiles; online softmax statistics let the partial output be updated without preserving a full probability matrix in external memory. This changes memory traffic and temporary storage, not the mathematical set of keys each query attends to. Causal masking and numerical precision still have to be handled inside the tile calculation. A larger SRAM budget can allow larger tiles, but the best tile size also depends on hardware utilization and kernel details. The local IO counters illustrate the mechanism; actual speed needs a timed implementation on a named device and workload."
    ]
  },
  ddpm: {
    title: "Forward corruption and reverse learning",
    paragraphs: [
      "The forward process is specified before training. Its noise schedule sets βₛ at each step and therefore determines how quickly information about x₀ fades. The signal coefficient √ᾱₜ shrinks as retained fractions are multiplied, while the standard deviation √(1−ᾱₜ) grows. Signal-to-noise ratio is ᾱₜ/(1−ᾱₜ) under a unit-variance clean-signal convention. It is a property of the schedule at time t, not an accuracy measure. At an early step, the clean component can dominate; near the end of a sufficiently long schedule, the corrupted variable approaches noise. Watch both components in the local plot instead of assuming every visible fluctuation is caused by the chosen ε draw alone.",
      "Reversing the path poses the learning problem. The exact forward posterior for a known clean example uses x₀, which a generator does not know when starting from noise. DDPM fits a parameterized reverse transition, commonly through a network that predicts noise from xₜ and t. Predicting the noise gives an estimate of the clean component and hence a reverse mean under the chosen parameterization. A single local slider value has no trained network, no sampling chain and no image-quality score. It can still answer a useful prerequisite question: given x₀, ε and a schedule, can you predict where the forward sample should lie before asking a model to undo it?"
    ]
  },
  dpo: {
    title: "What a preference pair can tell us",
    paragraphs: [
      "The four log probabilities must refer to the same prompt and two specific responses under a consistent sequence-scoring convention. The subtraction from a frozen reference removes some effects of how likely a response was before preference fitting. DPO then asks whether the policy has moved relative probability toward the preferred response more than toward the rejected response. This is a pairwise statement. Adding the same amount to both policy log probabilities leaves the advantage difference unchanged, so the page's loss cannot tell whether either absolute response probability is well calibrated. That invariance is a useful check when moving the sliders.",
      "During training, gradients pass through policy scores; reference scores are fixed. A lower loss on one labeled pair may conflict with another pair, and a model can overfit noisy or narrow preference data. The sigmoid probability is the model's implied probability for this binary comparison, not a measured fraction of people who would choose the response. β changes the scale of the pairwise margin at fixed scores, while its broader regularization role arises from the policy objective used in the derivation. The page has no text generator or preference dataset, so treat its numerical output as a local algebra exercise. Evaluation would need held-out preference comparisons and task-specific checks, including cases where both candidate answers are poor."
    ]
  },
  moe: {
    title: "Capacity turns probabilities into systems behavior",
    paragraphs: [
      "Softmax gives a smooth probability vector, but top-1 dispatch is a discrete choice. A tiny change in two nearly tied logits can switch the expert entirely while barely changing either probability. This matters when interpreting the local bars: their smooth motion does not imply that the chosen expert changes smoothly. Across a batch, an expert can receive many more tokens than its nominal share. A capacity factor c typically gives a per-expert allowance based on c times average tokens per expert, rounded up. Raising c reduces the chance of overflow but may reserve more memory and waste padded compute. The page calculates an allowance; it does not simulate a distributed training system or measure dropped-token frequency.",
      "The auxiliary term encourages use of the expert pool, yet it is only one part of a routing objective. In the page's formula, fᵢ records hard assignment fractions and Pᵢ records average soft probabilities. These are different summaries and can disagree, especially near ties. A uniform probability vector for every token is therefore insufficient evidence of uniform hard dispatch. In a real Switch layer, selected tokens are gathered, processed by their assigned feed-forward experts and scattered back to their original positions. Expert parameters increase total model capacity, while each admitted token activates one expert. Communication, imbalance and padding can dominate the benefit, so compare throughput and quality on a real workload before calling a sparse model more efficient."
    ]
  },
  "flow-matching": {
    title: "A conditional path is one training view",
    paragraphs: [
      "A source distribution is easy to sample, while the target distribution represents the data we want to model. A coupling specifies which source point is paired with which target point for a conditional training example. Once a pair and a path are chosen, its intermediate position and velocity are known. The straight path in this file is especially transparent: equal time increments produce equal displacement. Other probability paths and couplings can produce different velocity targets even if their endpoint distributions agree. This is why a plotted line should be read as one conditional construction, not as a unique physical trajectory between two datasets.",
      "The learned field vθ(t,x) must give one velocity for each time and position after fitting across many paired examples. Different conditional paths may pass near the same x at the same t with different velocities; training combines information from them under its regression objective. At generation time, an ODE solver follows that learned field from a fresh source sample. Solver error depends on step size and how rapidly the field changes, while model error comes from the fitted field itself. The local field is constant for each displayed pair, so midpoint integration is exact in ideal arithmetic. If one and 64 steps agree, that is evidence about this simple conditional example, not evidence that a trained generator never needs careful numerical integration."
    ]
  }
};
