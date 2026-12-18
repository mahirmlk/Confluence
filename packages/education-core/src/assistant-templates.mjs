// Deterministic built-in assistant templates, ported verbatim from the
// backend local responder (backend/app/routers/tools.py
// `_generate_local_response`) so the default assistant path needs no
// network call. The explicit provider opt-in still uses the server route.

export function generateLocalAssistantResponse(message, context = {}) {
  const msg = String(message).toLowerCase();
  const algo = context.algorithm ?? "";
  const dataset = context.dataset ?? "";

  if (msg.includes("overfit")) {
    return (
      "Overfitting occurs when a model learns the training data too well, including noise, "
      + "and performs poorly on unseen data. Signs: high train accuracy but low test accuracy. "
      + "Solutions: use regularization, reduce model complexity, get more data, or use cross-validation."
    );
  }
  if (msg.includes("underfit")) {
    return (
      "Underfitting occurs when a model is too simple to capture the underlying patterns. "
      + "Signs: low accuracy on both training and test data. "
      + "Solutions: increase model complexity, add more features, or reduce regularization."
    );
  }
  if (msg.includes("why") && (msg.includes("better") || msg.includes("outperform") || msg.includes("worse"))) {
    return (
      "Algorithm performance depends on the dataset characteristics. "
      + `For '${dataset}', the data's structure (linearity, noise, dimensionality) determines which algorithm works best. `
      + "Try comparing with the Algorithm Race to see side-by-side boundaries."
    );
  }
  if (msg.includes("boundary") || msg.includes("decision")) {
    return (
      "The decision boundary is the surface that separates classes. "
      + "Linear models create straight boundaries; tree-based models create axis-aligned steps; "
      + "kernel SVMs create smooth curves. Use Learning Mode to hover and understand each boundary region."
    );
  }
  if (msg.includes("metric") || msg.includes("accuracy")) {
    return (
      "Accuracy = correct predictions / total predictions. But it can be misleading with imbalanced classes. "
      + "Also check precision (of predicted positives, how many are correct) and recall (of actual positives, how many were found)."
    );
  }
  if (msg.includes("hyperparameter") || msg.includes("param")) {
    return (
      "Hyperparameters are settings chosen before training (not learned from data). "
      + "Use Hyperparameter Comparison to see how different values affect the boundary. "
      + "Common ones: max_depth (tree complexity), n_neighbors (KNN locality), C (SVM regularization)."
    );
  }
  return (
    `I can help explain ML concepts for your current exploration (${algo} on ${dataset}). `
    + "Try asking about: overfitting, decision boundaries, metrics, hyperparameters, "
    + "or why one algorithm outperforms another."
  );
}
