/** Authored content for the current bounded 2→tanh→sigmoid XOR experiment. */
module.exports = {
  id: "neural-xor-representation",
  title: "Why a hidden layer can learn XOR",
  version: "1.1.0",
  reviewedOn: "2026-12-13",
  context: {
    problem: "XOR assigns class 1 when exactly one of two binary-valued inputs is high. A single straight decision boundary cannot separate its alternating labels.",
    whyItMatters: "This small task makes the role of a learned intermediate representation visible: hidden units transform inputs before the output layer separates them.",
    whenUsed: "Use a hidden layer when interactions or nonlinear structure cannot be captured by the current linear decision rule. XOR is a teaching fixture, not evidence that a network will generalize on a real application.",
    example: "A rule that flags either of two independent warning signals, but not both together, has the same XOR truth table; real warning systems need domain validation beyond this toy example.",
  },
  intuition: {
    story: "The hidden units bend the input representation into coordinates that can be separated by the final output. The views show the same generated samples before and after that transformation.",
    inputs: [{ label: "x₁, x₂", description: "Two seeded synthetic input features, generated around the four XOR corners." }],
    outputs: [{ label: "ŷ", description: "The network's computed probability for class 1 at the current selected checkpoint." }],
    visualEncoding: [
      { label: "Blue circle", meaning: "Generated sample with target class 0." },
      { label: "Amber diamond", meaning: "Generated sample with target class 1." },
      { label: "Boundary tint", meaning: "Actual model probability for class 1 on the bounded 32 × 32 input grid; stronger tint means farther from probability 0.5." },
    ],
  },
  experiment: {
    presetLabel: "Default · Adam, seed 42",
    predictionPrompt: "Before running, predict: will the hidden activations form groups that the output can separate? What would a widening gap between train and validation loss suggest?",
    presetDescription: "The default is a four-unit tanh hidden layer, sigmoid output, binary cross-entropy, seeded XOR data, Adam optimizer, and disjoint stratified train/validation samples.",
    preset: { id: "xor-default-adam", target: "experiment-controls", values: { hiddenUnits: 4, epochs: 120, batchSize: 16, learningRate: 0.08, optimizer: "adam", seed: 42, sampleCount: 160 } },
  },
  steps: {
    kind: "temporal",
    description: "Training streams actual epoch checkpoints. Select a checkpoint to inspect its measured boundary, weights, sample forward pass, and hidden representation; no interpolated training states are shown.",
    items: [
      { title: "Generate and split", evidence: "A seeded XOR sample set is divided into disjoint, class-stratified training and validation IDs before optimization.", view: "learned-boundary" },
      { title: "Transform", evidence: "At each checkpoint, hidden activations are computed from the recorded weights as tanh(xW₁ + b₁).", view: "representation-debugger" },
      { title: "Predict and measure", evidence: "The sigmoid output produces class-one probabilities; binary cross-entropy and accuracy are measured separately for train and validation samples.", view: "loss-over-epochs" },
      { title: "Inspect one sample", evidence: "The selected point exposes actual forward values and analytic sample gradients for that checkpoint.", view: "sample-inspector" },
    ],
  },
  math: {
    equation: "h = tanh(xW₁ + b₁),  z = hW₂ + b₂,  ŷ = σ(z),  L = −[y log(ŷ) + (1−y) log(1−ŷ)]",
    equationTex: "h=\\tanh(xW_1+b_1),\\qquad z=hW_2+b_2,\\qquad \\hat{y}=\\sigma(z),\\qquad L=-\\left[y\\ln\\hat{y}+(1-y)\\ln(1-\\hat{y})\\right]",
    symbols: [
      { name: "x", description: "A row vector containing the two input features." },
      { name: "W₁, b₁", description: "Trainable input-to-hidden weights and hidden bias." },
      { name: "h", description: "Hidden representation after the tanh nonlinearity." },
      { name: "W₂, b₂", description: "Trainable hidden-to-output weights and output bias." },
      { name: "σ, ŷ", description: "Sigmoid function and predicted probability of class 1." },
      { name: "y, L", description: "Binary target (0 or 1) and its binary cross-entropy loss." },
    ],
    numericExample: "For x = [0, 1] and a recorded checkpoint, the sample inspector displays the actual z₁ vector, h = tanh(z₁), output logit, sigmoid probability, target, and loss. Values depend on the run and are not prefilled as if measured.",
    derivation: "For sigmoid output with binary cross-entropy, dL/dz = ŷ − y. For hidden unit j, dL/dz₁ⱼ = (ŷ − y)W₂ⱼ(1 − hⱼ²), since the derivative of tanh(z) is 1 − tanh²(z). The inspector reports the resulting per-layer gradient norms and the reference test compares them with TensorFlow.js autodiff.",
  },
  evidence: {
    observation: "Compare the measured train and held-out validation loss curves, then select a checkpoint and inspect hidden activations and the actual class probabilities. The sample inspector follows the same selected sample across these views.",
    limitations: "This fixed 2-input, tanh-hidden, sigmoid-output XOR experiment uses synthetic seeded data and one 80/20 stratified split. The two-unit view uses selected hidden neurons, not PCA, and can omit other units. Fit indicators are heuristics, not tests of causality or real-world generalization.",
    provenance: "Live local TensorFlow.js CPU worker; each run records runtime version, backend, seed, start time, and actual weights/metrics in tab memory. The lab does not upload data. Selecting a saved epoch inspects a checkpoint from this run.",
    metrics: [
      { label: "Train loss / accuracy", description: "Measured on the optimizer's training samples after each epoch." },
      { label: "Validation loss / accuracy", description: "Measured separately on held-out samples; validation data is not used for weight updates." },
      { label: "Representation values", description: "Computed from the selected checkpoint weights for the generated samples." },
    ],
  },
  inspection: { description: "Inspect checkpoint weights and shapes, sample-level forward values and gradients, activation histograms, class-separation summaries, finite-value checks, and assumption-labeled parameter/operation estimates. Export creates a Python reference script with the actual checkpoint and split IDs." },
  challenge: {
    prompt: "First note the current run's seed, train/validation losses, and boundary. Then load the SGD contrast and run again. The page clears old traces when a new preset is loaded, so compare your notes with the newly measured curve and hidden-space view. Explain what changed from evidence; no optimizer outcome is promised.",
    contrastingPresetLabel: "Contrast · SGD, same seed",
    contrastingPresetDescription: "This changes only the optimizer to SGD while keeping the default architecture, data size, seed, epoch count, batch size, and learning rate. Run it to measure the result.",
    contrastingPreset: { id: "xor-contrast-sgd", target: "experiment-controls", values: { hiddenUnits: 4, epochs: 120, batchSize: 16, learningRate: 0.08, optimizer: "sgd", seed: 42, sampleCount: 160 } },
    resetLabel: "Reset experiment",
    actions: [
      { label: "Compare loss", description: "Use the plotted training and validation BCE after both runs.", view: "loss-over-epochs" },
      { label: "Inspect representation", description: "Select a sample to track its transformed coordinates in the hidden units.", view: "representation-debugger" },
    ],
  },
  references: {
    methodology: "The page uses a deterministic generated XOR fixture, a class-stratified disjoint 80/20 split, training-only optimizer updates, and separate epoch metrics. The CPU reference tests validate deterministic splits, held-out learning, finite nonzero gradients, analytic/autodiff agreement, and cancellation.",
    reviewNote: "Authored for the current XOR implementation only. Review again when model architecture, split methodology, runtime, or training metrics change.",
    sources: [
      { label: "TensorFlow.js guide", description: "Primary library guide for models, training, and browser execution.", url: "https://www.tensorflow.org/js/guide" },
      { label: "TensorFlow.js API", description: "API reference used by this local training implementation.", url: "https://js.tensorflow.org/api/4.22.0/" },
      { label: "Goodfellow, Bengio & Courville, Deep Learning, §6.5", description: "Reference for back-propagation and computational graphs.", url: "https://www.deeplearningbook.org/contents/mlp.html" },
    ],
  },
  links: [
    { label: "Run the experiment", description: "Configure and start the local TensorFlow.js worker.", view: "experiment-controls" },
    { label: "Inspect the learned boundary", description: "See actual probabilities from the selected checkpoint.", view: "learned-boundary" },
    { label: "Read the loss evidence", description: "Compare measured train and validation curves.", view: "loss-over-epochs" },
    { label: "Inspect one sample", description: "Follow a point through the recorded forward pass and gradients.", view: "sample-inspector" },
    { label: "Inspect hidden representation", description: "View actual checkpoint activations and limitations.", view: "representation-debugger" },
  ],
  nextConcept: {
    label: "Next: attention and the transformer",
    description: "The hidden layer here builds one bent representation; attention instead lets each position choose what to mix with, which the transformer microscope makes measurable on a real bounded forward pass.",
    href: "/labs/transformer",
  },
};
