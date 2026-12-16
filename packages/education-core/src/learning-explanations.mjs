const BOUNDARY_TIPS = {
  "logistic-regression": "Logistic Regression places the binary decision boundary where P(y=1) = 0.5, at w·x + b = 0. Its probability surface shows how confidence changes on either side.",
  knn: "KNN classifies each location by a majority vote among its k nearest training points. Small k can follow local detail and noise; larger k smooths the regions.",
  "decision-tree": "A decision tree makes axis-aligned feature splits. Each split creates rectangular regions; deeper trees can represent finer patterns and may also fit noise.",
  "random-forest": "A random forest averages votes from trees fitted on sampled data and features. The displayed surface shows the ensemble prediction, which can be smoother than an individual tree.",
  "gradient-boosting": "Gradient boosting adds trees in sequence, each trained to improve the current ensemble. More estimators can refine the boundary, but do not guarantee better held-out performance.",
  "rbf-svm": "An RBF support vector machine uses a kernel to form a nonlinear boundary. Support vectors constrain the margin; gamma controls how locally each training point influences the surface.",
  "linear-svm": "A linear support vector machine chooses a separating hyperplane with a wide margin. The boundary is linear in the displayed features.",
  "gaussian-nb": "Gaussian Naive Bayes estimates a Gaussian distribution for each feature within each class and combines those likelihoods with class priors.",
  mlp: "A multilayer perceptron composes learned affine transformations and nonlinear activations. Its boundary depends on fitted weights and architecture, not just the number of hidden units.",
};

const METRIC_EXPLANATIONS = {
  accuracy: {
    formula: "number of correct predictions / number of predictions",
    explanation: "Accuracy is the fraction of evaluated predictions that match their target labels. It can hide weak performance on a rare class.",
  },
  precision: {
    formula: "support-weighted mean of per-class precision; precision_c = TP_c / (TP_c + FP_c)",
    explanation: "The displayed classifier metric is weighted by each class's support. It summarizes how often predictions for each class are correct; it is not a single positive-class score.",
  },
  recall: {
    formula: "support-weighted mean of per-class recall; recall_c = TP_c / (TP_c + FN_c)",
    explanation: "The displayed classifier metric is weighted by each class's support. It summarizes how much of each class is recovered; for complete single-label classification, weighted recall equals accuracy.",
  },
  f1: {
    formula: "support-weighted mean of per-class F1; F1_c = 2 · precision_c · recall_c / (precision_c + recall_c)",
    explanation: "The displayed classifier metric averages each class's F1 using class support. It is not generally the harmonic mean of the already averaged precision and recall.",
  },
  r2: {
    formula: "1 − sum((y − ŷ)²) / sum((y − mean(y))²)",
    explanation: "R² compares squared prediction error with the error from predicting the target mean. It may be negative when predictions are worse than that baseline.",
  },
  mse: {
    formula: "mean((y − ŷ)²)",
    explanation: "Mean squared error averages squared residuals, so large errors contribute more and the result uses squared target units. Lower is better on the same target and evaluation data.",
  },
  rmse: {
    formula: "sqrt(mean((y − ŷ)²))",
    explanation: "Root mean squared error is the square root of mean squared error and uses the target's units. Lower is better on the same target and evaluation data.",
  },
  mae: {
    formula: "mean(|y − ŷ|)",
    explanation: "Mean absolute error averages the absolute residual size in target units. Lower is better on the same target and evaluation data.",
  },
  log_loss: {
    formula: "−mean(log(p_true_class))",
    explanation: "Log loss penalizes probability assigned away from the observed class, with stronger penalties for confident wrong predictions. Lower is better for the same labels.",
  },
  confusion_matrix: {
    formula: "rows = true class; columns = predicted class",
    explanation: "Each cell counts observations with that true and predicted class. The diagonal contains correct predictions; off-diagonal cells show which classes are confused.",
  },
};

export function getLearningBoundaryTip(algorithm, element) {
  if (element === "boundary") return BOUNDARY_TIPS[algorithm] ?? "A decision boundary divides the feature space into regions. Read it together with the plotted data, class legend, and evaluation split.";
  return `Inspect how ${algorithm} turns the selected inputs into this measured visualization.`;
}

export function explainDisplayedMetric(metric, value) {
  const explanation = METRIC_EXPLANATIONS[String(metric).toLowerCase()];
  if (!explanation) return null;
  return {
    formula: explanation.formula,
    explanation: `${explanation.explanation} This panel explains the value already shown in the workspace; it does not refit a model or recompute the evaluation.`,
    ...(Number.isFinite(value) ? { value } : {}),
  };
}
