// "Algorithms from scratch" guides. Each guide walks one algorithm in
// ordered steps: idea -> update rule -> runnable core -> failure modes.
// The runnable cores live in algorithms-core.ts and are unit-tested.
export type AlgoStep = {
  title: string;
  explain: string;
  code?: string;
  check?: string;
};

export type AlgorithmGuide = {
  id: string;
  title: string;
  family: string;
  goal: string;
  data: string;
  steps: AlgoStep[];
  complexity: string;
  failureModes: string[];
  tryNext: string;
};

export const algorithmGuides: AlgorithmGuide[] = [
  {
    id: "linear-regression-gd",
    title: "Linear regression by gradient descent",
    family: "Regression",
    goal: "Fit y = w*x + b to points by repeatedly stepping downhill on mean squared error.",
    data: "One feature x, one target y. The bench core fits xs=[0..5], ys=[1,3,4,6,8,10] (true line y = 2x + 1 plus rounding).",
    steps: [
      {
        title: "Write the loss before any code",
        explain:
          "Loss = mean((w*x + b - y)^2). Everything follows from this: errors first, then gradients dL/dw = (2/n)*sum(err*x) and dL/db = (2/n)*sum(err). If you cannot state the loss, you cannot debug the fit.",
        check: "With w=0, b=0 on one point (x=1, y=1): err=-1, so dL/dw=-2, dL/db=-2. One step with eta=0.1 gives w=b=0.2.",
      },
      {
        title: "Accumulate with frozen parameters",
        explain:
          "Compute every prediction with the same (w, b), accumulate both gradients, and update only afterwards. Updating w inside the loop silently changes later errors and corrupts the b gradient.",
        code: "for (let s = 0; s < steps; s++) {\n  let gw = 0, gb = 0;\n  for (let i = 0; i < n; i++) {\n    const err = w * xs[i] + b - ys[i];\n    gw += err * xs[i]; gb += err;\n  }\n  w -= eta * (2 / n) * gw;\n  b -= eta * (2 / n) * gb;\n}",
        check: "Record the loss each step. It should fall (almost) monotonically for a sane eta.",
      },
      {
        title: "Choose eta like it matters (it does)",
        explain:
          "Too small: hundreds of steps barely move. Too large: the loss explodes and overshoots forever. For this one-feature core, eta=0.05 converges; eta=10 diverges. Feature scale sets the safe eta — standardize first or expect to retune.",
        code: "losses.push(mean squared error each step)\n// healthy: losses fall most steps; eta=10: losses explode to Infinity",
        check: "If the loss rises two steps in a row, halve eta before changing anything else.",
      },
      {
        title: "Verify against the truth you planted",
        explain:
          "Fit synthetic data from a known line (y=2x+1). The core recovers w≈2, b≈1. If your implementation recovers something else, the bug is in gradients or update order — not in the data.",
        check: "Hand-check one step first: on (x=1, y=1) with w=b=0 and eta=0.1, the inner loop above must land on w=b=0.2.",
      },
    ],
    complexity: "O(steps * n) time, O(1) extra space. Closed-form normal equations are O(n + d^3) but hide the geometry.",
    failureModes: [
      "Diverging loss: eta too large for the feature scale.",
      "Loss plateaus high: eta too small or steps too few.",
      "Perfect train fit, poor test fit: one feature cannot fix a curved truth — add features or accept bias.",
    ],
    tryNext: "Closed-form cousin: ridge regression below. Theory: the learning-rate cliff.",
  },
  {
    id: "logistic-regression-gd",
    title: "Logistic regression by gradient descent",
    family: "Classification",
    goal: "Turn a linear score into a probability with the sigmoid, then fit by minimizing log loss.",
    data: "Two features, labels 0/1. The bench core separates two small clusters; predictions are probabilities in (0, 1).",
    steps: [
      {
        title: "Probability, not hard label",
        explain:
          "p = sigmoid(w.x + b) = 1/(1+exp(-z)). The model outputs a probability; a threshold (usually 0.5) converts it to a decision later — and that threshold is a separate policy choice, not part of fitting.",
        code: "const p = 1 / (1 + Math.exp(-(w.x + b)));\nconst label = p >= 0.5 ? 1 : 0; // threshold applied AFTER fitting",
        check: "p must lie in (0, 1): z=0 gives 0.5, z=2 gives ≈0.88, z=-2 gives ≈0.12.",
      },
      {
        title: "The gradient has a clean form",
        explain:
          "For log loss, dL/dw = mean((p - y) * x) and dL/db = mean(p - y). The error term is simply (p - y): probability minus truth. No chain-rule surprises remain once you see this.",
        code: "const p = 1 / (1 + Math.exp(-z));\nconst err = p - y[i];\nfor (let j = 0; j < d; j++) gw[j] += err * X[i][j];\ngb += err;",
        check: "Confident wrong predictions (p=0.99, y=0) produce err≈0.99 — large gradients, exactly as they should.",
      },
      {
        title: "Clip before logging",
        explain:
          "log(0) is -Infinity. Clip p into [1e-15, 1-1e-15] before computing log loss so one confident mistake costs ~34.5 nats, not Infinity.",
        code: "const pc = Math.min(1 - 1e-15, Math.max(1e-15, p));\nloss += -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));",
        check: "y=1, p=0 must give a large finite loss (≈34.5), never NaN or Infinity.",
      },
      {
        title: "Read the decision boundary",
        explain:
          "Predictions flip label where w.x + b = 0: a straight line (in 2D). If your clusters are not linearly separable, no (w, b) fixes that — the model class is wrong, not the optimizer.",
        check: "On separable bench data the core reaches near-zero loss and classifies every training point correctly.",
      },
    ],
    complexity: "O(steps * n * d) time, O(d) space.",
    failureModes: [
      "Loss = Infinity/NaN: unclipped log or exp overflow for large |z|.",
      "Probability stuck at 0.5: eta=0, or gradients averaged incorrectly.",
      "Great probabilities, bad hard labels: threshold 0.5 is wrong for the costs — tune the threshold separately.",
    ],
    tryNext: "Multiclass version: softmax regression below. Guided lab: logistic regression.",
  },
  {
    id: "kmeans-lloyd",
    title: "k-means (Lloyd's algorithm)",
    family: "Clustering",
    goal: "Partition points into k clusters by alternating assignment and centroid updates until stable.",
    data: "2D points; the bench core starts from two stated centroids so runs are deterministic and reproducible.",
    steps: [
      {
        title: "Assignment step",
        explain:
          "Give every point the label of its nearest centroid (squared Euclidean distance suffices — ranking is unchanged without sqrt).",
        code: "for each point: label = argmin_c dist2(point, centroid[c])",
      },
      {
        title: "Update step",
        explain:
          "Replace each centroid by the mean of its assigned points. An empty cluster keeps its old centroid (the bench core does this) instead of dividing by zero.",
        check: "Total within-cluster squared distance (inertia) never increases across a full assign+update round.",
      },
      {
        title: "Stop when assignments stop changing",
        explain:
          "Lloyd's algorithm always terminates because there are finitely many assignments and inertia strictly drops until a fixed point. Cap iterations anyway as a safety net.",
        code: "changed = assignments changed this round?\nif (!changed && iteration > 0) break;",
        check: "Inertia (total squared distance to assigned centroids) must never increase between rounds.",
      },
      {
        title: "Initialization is a modelling choice",
        explain:
          "Different seeds give different local optima. The bench core takes explicit starting centroids so you can see cause and effect; production code uses k-means++ seeding plus restarts and keeps the best inertia.",
        check: "Start both centroids inside one true cluster: the other cluster gets absorbed and inertia ends high. That is a local optimum, not a bug.",
      },
    ],
    complexity: "O(iterations * n * k * d) time.",
    failureModes: [
      "Empty clusters: degenerate initialization or duplicate points.",
      "One giant cluster + singletons: outliers dragging centroids (k-means uses means, so it is outlier-sensitive).",
      "Comparing inertia across different k: inertia always falls as k grows — use elbow/silhouette/gap logic, not raw inertia.",
    ],
    tryNext: "Guided lab: classical ML workspace clustering. Theory: bias-variance (k is a capacity dial).",
  },
  {
    id: "gaussian-naive-bayes",
    title: "Gaussian naive Bayes",
    family: "Classification",
    goal: "Classify by multiplying per-class, per-feature Gaussian likelihoods with class priors.",
    data: "Numeric features with labels. The bench core fits two well-separated classes and predicts a held point between them.",
    steps: [
      {
        title: "Estimate one Gaussian per class per feature",
        explain:
          "For class c and feature j: mean and variance over that class's rows. Variance uses the population divisor (rows.length) here; add a small floor (1e-9) so a constant feature cannot produce zero variance.",
        code: "variance[j] = max(1e-9, mean((x - mean_cj)^2))",
      },
      {
        title: "Score in log space",
        explain:
          "log P(c|x) = log prior(c) + sum_j log N(x_j; mean_cj, var_cj). Adding logs prevents underflow that multiplying raw probabilities would suffer, and turns products into sums you can inspect term by term.",
        code: "logp += -0.5*log(2*pi*var) - (x-mean)^2/(2*var)",
        check: "Each feature votes independently — that independence assumption is the 'naive' part and all of the model's bias.",
      },
      {
        title: "Predict the argmax class",
        explain:
          "Return the class with the largest log score. Priors matter: with 99:1 class imbalance, a borderline point needs strong feature evidence to overcome the prior — Bayes base rates in action.",
        code: "for each class: logp = log(prior) + sum_j logNormal(x_j; mean_cj, var_cj)\npredict argmax_c logp",
        check: "Flip the priors to 99:1 the other way: borderline predictions must flip with them.",
      },
      {
        title: "Sanity-check priors and variances before trusting scores",
        explain:
          "Print the fitted table (priors, means, variances per class) and eyeball it: priors should match class frequencies, and no variance should sit on the 1e-9 floor unless the feature is truly constant within the class. A floored variance makes that feature dominate every score.",
        code: "for each class: print prior, mean[], variance[] // flag any variance <= 1e-9",
        check: "Inject a constant feature for one class: predictions must not collapse to that class for every input — if they do, smooth or drop the feature.",
      },
    ],
    complexity: "Fit O(n*d); predict O(classes*d). Extremely cheap — its appeal and its limitation.",
    failureModes: [
      "Correlated features double-count evidence (naive independence violated): probabilities become overconfident even when labels are right.",
      "Zero variance in a class: floored by 1e-9, but a near-constant feature then dominates — smooth or drop it.",
      "Skewed features: Gaussians fit poorly; consider transforms first.",
    ],
    tryNext: "Theory: Bayes base rates. Guided lab: Bayes & base rates.",
  },
  {
    id: "perceptron",
    title: "Perceptron",
    family: "Classification",
    goal: "Learn a separating line by correcting only the mistakes, one point at a time.",
    data: "Linearly separable 2D points with labels 0/1. The bench core uses eta=1 and reports mistakes per epoch.",
    steps: [
      {
        title: "Predict with a sign",
        explain:
          "Score z = w.x + b; predict 1 when z >= 0 else 0. There is no probability here — the perceptron only commits to a side of the line.",
        code: "let z = b; for (let j = 0; j < d; j++) z += w[j] * x[j];\nconst pred = z >= 0 ? 1 : 0;",
        check: "With w=0, b=0 every point predicts 1 (z>=0 branch) — first epoch must correct the zeros.",
      },
      {
        title: "Update only on mistakes",
        explain:
          "Correct predictions change nothing. On a mistake, move w by eta * sign(y) * x and b by eta * sign(y), pulling the line toward the misclassified point.",
        code: "if (pred !== y) {\n  const delta = eta * (y === 1 ? 1 : -1);\n  w[j] += delta * x[j]; b += delta;\n}",
        check: "Mistakes per epoch must reach 0 on separable data — the perceptron convergence theorem guarantees it in finitely many steps.",
      },
      {
        title: "Non-separable data cycles forever",
        explain:
          "If no line separates the classes, mistakes never reach zero and weights keep churning. The bench core caps epochs; production systems use averaged perceptrons or switch to logistic regression with a proper loss.",
      },
      {
        title: "Budget epochs and watch the mistake curve",
        explain:
          "Track mistakes per epoch: on separable data it must hit 0 (the bench core records the curve and stops early). A plateau above 0 means either non-separable data or a bug — diagnose that before raising epochs; eta only rescales step sizes, it cannot create separability.",
        code: "mistakesPerEpoch.push(mistakesThisEpoch);\nif (mistakes === 0) break; // converged: separator found",
        check: "Shuffle the training order and retrain: a different valid separator may result, but mistakes must still reach 0.",
      },
    ],
    complexity: "O(epochs * n * d) worst case; no convergence guarantee off separable data.",
    failureModes: [
      "Endless training loop: data not separable — detect via mistakes plateau, do not just raise epochs.",
      "Scale sensitivity: large features dominate updates; standardize inputs.",
      "Order sensitivity: different shuffles give different final lines (all valid separators, different margins).",
    ],
    tryNext: "Compare with logistic regression: same boundary family, but a probabilistic loss that always has a minimum.",
  },
  {
    id: "pca-first-component",
    title: "First principal component by power iteration",
    family: "Dimensionality reduction",
    goal: "Find the direction of maximum variance in 2D without any library linear algebra.",
    data: "2D points stretched along a diagonal (y ≈ 2x plus noise). The bench core returns the dominant direction and its explained-variance share.",
    steps: [
      {
        title: "Center first",
        explain:
          "Subtract the component-wise mean. PCA describes spread around the center; skipping centering finds the direction toward the mean, not the direction of variation.",
        code: "mean[j] = average of column j over all points;\ndx = p[0] - mean[0]; dy = p[1] - mean[1];",
        check: "Centered points sum to 0 on each axis (up to rounding).",
      },
      {
        title: "Build the 2x2 covariance",
        explain:
          "C = (1/n) * sum((x-mean)(x-mean)^T). Its eigenvectors are the principal axes; eigenvalues are variances along them. In 2D you can write C explicitly: [[c00, c01], [c01, c11]].",
        code: "c00 += dx*dx; c01 += dx*dy; c11 += dy*dy; // then divide by n",
      },
      {
        title: "Power iteration finds the top eigenvector",
        explain:
          "Repeatedly apply v <- C*v / |C*v|. The component along the largest eigenvector survives; after enough iterations v aligns with PC1 (sign is arbitrary — flip freely). Start from [1, 0.001], never exactly [1, 0] if x/y symmetry could stall you... here any non-orthogonal start works.",
        check: "Explained ratio = lambda1 / (c00 + c11) (trace = total variance). For diagonal-stretched data it exceeds 0.8.",
      },
      {
        title: "Project to score points",
        explain:
          "Each point's PC1 score is (x - mean) . v. Reconstruction keeps mean + score*v; the dropped component is exactly the second eigenvalue's worth of variance.",
        code: "score = (p[0]-mean[0])*v[0] + (p[1]-mean[1])*v[1];\nrebuilt = [mean[0] + score*v[0], mean[1] + score*v[1]];",
        check: "On perfectly collinear points (y=2x), rebuilt points equal the originals (100% explained).",
      },
    ],
    complexity: "Covariance O(n); iteration O(1) per step in 2D (O(d^2) in general).",
    failureModes: [
      "Forgot to center: results describe position, not spread.",
      "Equal top eigenvalues (isotropic data): every direction explains the same variance; PC1 is unstable/arbitrary.",
      "Unstandardized features with wildly different units: the largest-unit feature wins by construction — standardize when units are incomparable.",
    ],
    tryNext: "Theory: eigen-directions. Guided lab: low-rank approximation (SVD).",
  },
  {
    id: "decision-tree",
    title: "Decision tree (greedy Gini splits)",
    family: "Classification",
    goal: "Recursively split the data at midpoint thresholds until leaves are pure or limits stop the growth.",
    data: "Numeric features with labels. The bench core fits a depth-3 tree on small separable sets — follow the steps to grow the same tree yourself.",
    steps: [
      {
        title: "Score impurity with Gini",
        explain:
          "For a set with class proportions p1..pk, Gini = 1 - sum(pi^2). Pure sets score 0; a 50/50 set scores 0.5. A good split lowers the weighted average Gini of its two children.",
        code: "function gini(labels) {\n  const counts = {};\n  for (const l of labels) counts[l] = (counts[l] ?? 0) + 1;\n  let g = 1;\n  for (const c of Object.values(counts)) g -= (c / labels.length) ** 2;\n  return g;\n}",
        check: "gini([0,0,1,1]) = 0.5 and gini([0,0,0]) = 0.",
      },
      {
        title: "Search every candidate split",
        explain:
          "For each feature, sort its unique values and try thresholds at midpoints between consecutive values. Score each by weighted child Gini and keep the minimum. Midpoints are enough: any threshold between the same two observed values splits identically.",
        code: "score = (left.length * gini(leftLabels)\n       + right.length * gini(rightLabels)) / n",
        check: "On [[0],[1],[2],[3]] with labels [0,0,1,1], threshold 1.5 scores 0 — the winner.",
      },
      {
        title: "Stop splitting when the rules say so",
        explain:
          "Stop when the node is pure, depth hits maxDepth, samples fall below minSamplesSplit, or the best split does not improve on the parent Gini. Without the improvement rule, XOR-style data grows a useless tree forever.",
        check: "If best score >= parent Gini, return a leaf predicting the majority label (ties: smallest label).",
      },
      {
        title: "Recurse on each side",
        explain:
          "Split indices by the winning threshold and build left (<= threshold) and right (>) subtrees independently, passing depth+1. Prediction walks from the root, choosing a side at each internal node.",
        code: "predict(node, x): while leaf not reached:\n  node = x[node.feature] <= node.threshold ? node.left : node.right",
      },
      {
        title: "Control depth like a capacity dial",
        explain:
          "Depth 1 is a stump (one question). Unbounded depth memorizes training data including its noise. Tune maxDepth (and minSamplesSplit) on held-out data, never on the training score.",
        check: "Train accuracy 100% with poor held-out accuracy means the tree is too deep, not too shallow.",
      },
    ],
    complexity: "Fit roughly O(depth * n * d * candidates); prediction O(depth).",
    failureModes: [
      "Greedy myopia: XOR needs both features together; no single split improves Gini, so the tree stops (by design — see the checkpoint in step 3).",
      "Overfitting noise: deep trees memorize; prune via depth/sample limits or ensembles (the AdaBoost guide).",
      "Axis-aligned bias: diagonal boundaries need many staircase splits; scaling features does not change splits, but rotations/binning do.",
    ],
    tryNext: "Next: AdaBoost (many stumps, weighted votes). Guided lab: classical ML with trees.",
  },
  {
    id: "knn-classifier",
    title: "k-nearest neighbours",
    family: "Classification",
    goal: "Predict by majority vote among the k closest stored examples. No training phase at all — the dataset is the model.",
    data: "Stored points with labels plus a query point. The bench core implements the exact ranking you will code here.",
    steps: [
      {
        title: "Store everything, fit nothing",
        explain:
          "kNN is lazy: prediction-time work dominates. Keep all training points and labels; there are no learned weights to update between queries.",
      },
      {
        title: "Rank by squared distance",
        explain:
          "Compute squared Euclidean distance to the query (skip sqrt — ranking is identical) and sort ascending. Squared distances also avoid needless cost in high dimensions.",
        code: "const ranked = points\n  .map((p, i) => ({ i, d2: sum((p[j] - query[j]) ** 2) }))\n  .sort((a, b) => a.d2 - b.d2)\n  .slice(0, k);",
        check: "The nearest neighbour must come first even if it is last in the array — test with shuffled input order.",
      },
      {
        title: "Vote, with a stated tie rule",
        explain:
          "Count labels among the first k and return the majority. Ties must be broken deterministically or results will differ between runs and machines. The bench core breaks ties toward the smallest label — state your rule before coding.",
        code: "best = argmax(counts) // ties: smallest label",
        check: "Labels [7, 3] with k=2 is a 1-1 tie: bench core returns 3.",
      },
      {
        title: "Choose k as a smoothing dial",
        explain:
          "k=1 draws wiggly boundaries that chase noise; large k smooths toward the majority class and can erase small clusters. Odd k avoids two-class vote ties but multi-class ties remain possible.",
        check: "On two interleaved crescents, k=1 and k=15 give visibly different boundaries — sweep k on held-out data.",
      },
      {
        title: "Standardize features first",
        explain:
          "Distance mixes units: a feature ranging 0..1000 swamps one ranging 0..1 regardless of relevance. Standardize (mean 0, sd 1) before ranking — this is where preprocessing stops being optional.",
      },
    ],
    complexity: "Predict O(n*d + n log n); memory O(n*d). Fast to query only with indexes (not covered here).",
    failureModes: [
      "Unscaled features silently decide every vote.",
      "k=1 memorizes noise and mislabeled points (each outlier owns its neighbourhood).",
      "High dimensions: distances concentrate and 'nearest' stops meaning much (curse of dimensionality).",
    ],
    tryNext: "Theory: averaging-variance (k is variance control without fitting). Guided lab: classical ML, neighbours k.",
  },
  {
    id: "dbscan",
    title: "DBSCAN density clustering",
    family: "Clustering",
    goal: "Find dense clusters of any shape and label sparse points as noise (-1), using only reachability: eps neighbourhoods and a minimum-points rule.",
    data: "2D points. The bench core labels two tight groups plus one far outlier as cluster 0, cluster 1, noise.",
    steps: [
      {
        title: "Define neighbourhoods",
        explain:
          "For each point, its eps-neighbourhood is every point within Euclidean distance eps (including itself). Precomputing neighbourhood lists makes the rest simple; squared distances avoid sqrt.",
        code: "neighborsOf(i) = points j where dist2(i, j) <= eps * eps",
        check: "A point's neighbourhood always contains itself, so minSamples=1 makes every point a core point.",
      },
      {
        title: "Mark core points",
        explain:
          "A point is core when its neighbourhood has at least minSamples points. Clusters grow only through core points; border points join when a core point reaches them.",
        check: "With minSamples=3, an isolated pair still cannot form a cluster — both stay noise unless a core point absorbs them.",
      },
      {
        title: "Expand clusters breadth-first",
        explain:
          "Visit unlabelled points: if not core, tentatively mark noise (-1). If core, start a new cluster id and flood-fill through core neighbours' neighbourhoods, relabelling tentative noise reached along the way.",
        code: "stack = neighbors(corePoint)\nwhile stack: j = pop; label[j] = cluster;\n  if core(j): push neighbors(j)",
        check: "Labels must be stable regardless of visit order for core-connected points (border points can differ — that is expected).",
      },
      {
        title: "Tune eps to a density knee",
        explain:
          "Too small: clusters shatter into noise. Too large: distinct clusters merge through bridges. A common heuristic plots sorted k-distance values and picks eps at the knee; always report noise fraction alongside clusters.",
      },
    ],
    complexity: "O(n^2 * d) naive neighbourhood search; output is O(n) labels.",
    failureModes: [
      "Varying densities: one global eps cannot hold a tight cluster and a diffuse one simultaneously.",
      "High dimensions: distances concentrate, eps becomes meaningless.",
      "minSamples=2 chains everything through single-link bridges — noise stops being detected.",
    ],
    tryNext: "Compare with k-means: DBSCAN finds shapes and noise; k-means always partitions everything.",
  },
  {
    id: "softmax-regression",
    title: "Softmax (multiclass logistic) regression",
    family: "Classification",
    goal: "Extend logistic regression to C classes: one score per class, probabilities by softmax, trained by cross-entropy gradients.",
    data: "Points from three separated 2D clusters, labels 0/1/2. The bench core fits exactly this and reaches perfect training accuracy.",
    steps: [
      {
        title: "Keep one weight vector per class",
        explain:
          "Scores z_c = w_c.x + b_c for c = 0..C-1 form a d x C matrix W plus bias vector b. Binary logistic regression is the C=2 special case in disguise.",
        code: "scores[c] = b[c] + sum_j x[j] * W[j][c]",
      },
      {
        title: "Normalize with a stable softmax",
        explain:
          "Subtract the max score before exp(z) so large scores cannot overflow: p_c = exp(z_c - max) / sum(exp(z - max)). The probabilities sum to 1 by construction.",
        code: "const mx = Math.max(...scores);\nconst exps = scores.map(z => Math.exp(z - mx));\nconst probs = exps.map(v => v / sum(exps));",
        check: "Scores [1000, 1000] must still give [0.5, 0.5], not NaN.",
      },
      {
        title: "Gradient is still (p - onehot)",
        explain:
          "Cross-entropy loss -log(p_true) gives dL/dW[j][c] = mean((p_c - 1[c=y]) * x_j) and dL/db_c = mean(p_c - 1[c=y]). Same clean error term as binary logistic, one component per class.",
        code: "err_c = probs[c] - (y === c ? 1 : 0)\ngW[j][c] += err_c * x[j]",
        check: "Averaging over the full batch before updating keeps all classes in sync — update only after the loop.",
      },
      {
        title: "Predict by argmax score",
        explain:
          "The predicted class is argmax of scores (equivalently of probabilities — softmax is monotonic). Report the probability too when confidence matters for abstention or cost-sensitive thresholds.",
      },
      {
        title: "Initialize at zero — safely here",
        explain:
          "Unlike MLPs, softmax regression is convex: zero initialization cannot strand you in a bad local minimum, and symmetry breaks naturally because errors differ per class. Convexity is why this model is so dependable.",
      },
    ],
    complexity: "O(steps * n * d * C) time, O(d*C) parameters.",
    failureModes: [
      "Unstable softmax (no max subtraction): overflow to Infinity/NaN probabilities.",
      "Linear limits: curved class boundaries need features or hidden layers — more steps cannot fix the model class.",
      "Perfect accuracy, poor probabilities: overconfidence grows with training; consider regularization/calibration (see its own labs).",
    ],
    tryNext: "Binary case: logistic regression guide. Curved case: tiny MLP backprop below.",
  },
  {
    id: "ridge-closed-form",
    title: "Ridge regression (closed form)",
    family: "Regression",
    goal: "Solve linear regression exactly in one shot, with an L2 penalty lambda that shrinks weights toward zero.",
    data: "Features X, targets y generated from y = 2*x1 + 3*x2 + 1. With lambda=0 the bench core recovers (2, 3, b=1); raising lambda visibly shrinks the weights.",
    steps: [
      {
        title: "Write the penalized objective",
        explain:
          "Minimize ||y - Xw - b||^2 + lambda*||w||^2 over weights w and intercept b. The intercept stays unpenalized: shrinking it would bias every prediction toward zero regardless of the target mean.",
        code: "loss = sum((y_i - (w.x_i + b))^2) + lambda * sum(w_j^2)",
      },
      {
        title: "Set derivatives to zero (normal equations)",
        explain:
          "Differentiating and setting to zero gives a linear system (X^T X + lambda*I') * theta = X^T y, where I' is the identity with a 0 in the intercept slot. Augment each row with a trailing 1 for the intercept.",
        code: "row = [...x_i, 1]  // intercept column\nA[r][c] += row[r] * row[c]; rhs[r] += row[r] * y_i;\nA[j][j] += lambda  // weights only, j < d",
        check: "With lambda=0 on noiseless y=2x1+3x2+1 data, solving must return w=(2,3), b=1 to numerical precision.",
      },
      {
        title: "Solve the small linear system",
        explain:
          "Gaussian elimination with partial pivoting solves A*theta=rhs for any small d. Pivoting (swapping in the largest available pivot) keeps the elimination stable when columns have very different scales.",
        code: "for col: swap largest |M[r][col]| into pivot row;\n  eliminate other rows using the pivot row",
        check: "Residual check: A*theta - rhs should be ~0 (below 1e-8) after solving.",
      },
      {
        title: "Read lambda as a shrinkage dial",
        explain:
          "lambda=0 is ordinary least squares. As lambda grows, weights shrink toward 0 and predictions toward the target mean — trading a little bias for much lower variance, especially with correlated features.",
        check: "Doubling lambda must not increase ||w||; if it does, the penalty landed on the wrong diagonal entries.",
      },
    ],
    complexity: "O(n*d^2 + d^3) — exact and instant for small d; gradient descent wins for very large d.",
    failureModes: [
      "Penalizing the intercept: predictions biased toward 0 even for constant targets.",
      "Unscaled features: penalty punishes large-unit features differently; standardize first, then solve.",
      "lambda by gut feel: choose it on held-out data; training loss always prefers lambda=0.",
    ],
    tryNext: "Iterative cousin: linear regression by gradient descent. Theory: regularization geometry (why L2 shrinks but never zeroes).",
  },
  {
    id: "tiny-mlp-backprop",
    title: "Tiny MLP by backpropagation",
    family: "Neural networks",
    goal: "Train a 2-input, 3-hidden-unit, 1-output sigmoid network with exact chain-rule gradients (backprop), verified by finite differences.",
    data: "The AND dataset [[0,0],[0,1],[1,0],[1,1]] -> [0,0,0,1]. A single line cannot separate AND's corners happily with margin; the hidden layer bends the boundary.",
    steps: [
      {
        title: "Fix the architecture and a seeded init",
        explain:
          "Shapes: W1 is d x h, b1 length h, W2 length h, b2 scalar. Initialize with small fixed numbers (never all-equal: equal hidden units stay identical forever — symmetry never breaks).",
        code: "W1 = [[0.5,-0.3,0.8],[-0.6,0.4,0.2]]  // 2 inputs x 3 hidden\nb1 = [0, 0.1, -0.1]; W2 = [0.7,-0.5,0.3]; b2 = 0",
        check: "Hidden units must start different from each other in at least one weight.",
      },
      {
        title: "Forward pass, caching activations",
        explain:
          "Hidden activations a1_k = sigmoid(sum_j x_j*W1[j][k] + b1[k]); output p = sigmoid(sum_k a1_k*W2[k] + b2). Cache a1 — backprop reuses it for every gradient.",
        code: "for k: z1 = b1[k] + sum_j x[j]*W1[j][k]; a1[k] = sigmoid(z1)\np = sigmoid(b2 + sum_k a1[k]*W2[k])",
      },
      {
        title: "Output delta is (p - y)",
        explain:
          "With binary cross-entropy loss and a sigmoid output, dL/dz2 collapses to (p - y). Gradients: dL/dW2[k] = delta2*a1[k], dL/db2 = delta2. This simplification is exact, not an approximation.",
        code: "delta2 = p - y\ngW2[k] += delta2 * a1[k]; gb2 += delta2;",
        check: "Confident wrong (p=0.99, y=0) gives delta2=0.99 — large correction, as required.",
      },
      {
        title: "Propagate deltas to the hidden layer",
        explain:
          "Each hidden unit gets delta1_k = delta2 * W2[k] * a1[k]*(1-a1[k]) — the output error routed back through W2, gated by the sigmoid derivative a(1-a). Then dL/dW1[j][k] = delta1_k*x_j and dL/db1[k] = delta1_k.",
        code: "delta1 = delta2 * W2[k] * a1[k] * (1 - a1[k])\ngW1[j][k] += delta1 * x[j]; gb1[k] += delta1;",
        check: "Saturated hidden units (a1 near 0 or 1) get delta1 near 0 — they stop learning. That vanishing is real, not a bug.",
      },
      {
        title: "Verify gradients by finite differences",
        explain:
          "Before trusting training, perturb one parameter by +/-eps, recompute the loss, and compare (L+ - L-)/(2*eps) against your analytic gradient. Agreement to ~1e-6 proves the chain rule implementation.",
        code: "numeric = (loss(theta+eps) - loss(theta-eps)) / (2*eps)\nassert |numeric - analytic| < 1e-5",
        check: "The bench test suite performs exactly this check on the core's gradients.",
      },
      {
        title: "Update all parameters, then repeat",
        explain:
          "Average gradients over the batch, step every parameter with the same learning rate, and repeat. Watch the loss fall; on AND the bench core drives BCE loss from ~0.7 toward 0 and classifies all four corners correctly.",
      },
    ],
    complexity: "O(steps * n * (d*h + h)) time; parameters O(d*h + h).",
    failureModes: [
      "Symmetric init (all hidden weights equal): units never differentiate — loss plateaus immediately.",
      "Saturated sigmoids: huge inputs pin activations at 0/1, gradients vanish, learning stalls (scale inputs).",
      "Sign/order slips in delta1: finite-difference check (step 5) catches these before training wastes time.",
    ],
    tryNext: "Theory: chain rule as organized bookkeeping. Guided lab: neural networks (hidden bias activity).",
  },
  {
    id: "pagerank",
    title: "PageRank by power iteration",
    family: "Graphs",
    goal: "Rank nodes by importance: a node is important if important nodes point to it. Iterate ranks to a fixed point.",
    data: "A directed graph as out-neighbour lists, e.g. [[1,2],[2],[0]] (cycle 0->1->2->0 with a chord). The bench core returns ranks summing to 1.",
    steps: [
      {
        title: "Model a random surfer",
        explain:
          "Rank r_i is the long-run probability a random walker following out-links uniformly (with teleport probability 1-d) sits at node i. Equations: r = (1-d)/n + d * sum over in-neighbours(base rank / their out-degree).",
        code: "next[i] = (1 - d) / n\nfor each edge j -> i: next[i] += d * r[j] / outDegree(j)",
        check: "Ranks always sum to 1; if yours do not, a share is being lost or double-counted.",
      },
      {
        title: "Handle dangling nodes",
        explain:
          "Nodes with no out-links would leak rank mass out of the system. Redistribute their total mass uniformly to all nodes each iteration — the standard fix.",
        code: "danglingMass = sum of r[j] for outDegree(j) = 0\nnext[i] += d * danglingMass / n",
        check: "Two-node graph [[1],[]]: node 1 must end with more rank than node 0 (it collects the dangling redistribution too).",
      },
      {
        title: "Iterate to a fixed point",
        explain:
          "Repeatedly apply the update until ranks stop changing (max absolute change below tolerance). Power iteration converges geometrically because the update is a contraction with factor d.",
        code: "repeat: next = update(r); delta = sum|next - r|; r = next\nuntil delta < 1e-12 or iterations exhausted",
        check: "Symmetric cycle [[1],[2],[0]] must keep equal ranks 1/3 each — a wrong update breaks the symmetry visibly.",
      },
      {
        title: "Read ranks, not just order",
        explain:
          "In a star (everyone points to the center), the center dominates but leaves keep the teleport floor (1-d)/n. Report (damping, iterations, tolerance) with any ranking — results are defined relative to them.",
      },
    ],
    complexity: "O(iterations * (n + edges)) time, O(n + edges) space. Sparse and web-scale friendly.",
    failureModes: [
      "Dangling mass dropped: ranks decay toward 0 each iteration (sum shrinks below 1) — the classic bug.",
      "d=1 without teleport care: disconnected components trap mass arbitrarily; start vector decides the split.",
      "Confusing in/out direction: ranking by out-links instead of in-links inverts the meaning entirely.",
    ],
    tryNext: "Theory: eigen-directions (PageRank is power iteration on a stochastic matrix — same engine as PCA's step 3).",
  },
  {
    id: "adaboost-stumps",
    title: "AdaBoost over decision stumps",
    family: "Ensembles",
    goal: "Combine many one-question trees (stumps) into a strong classifier by reweighting examples toward the ones the ensemble keeps missing.",
    data: "Labels 0/1 mapped to -1/+1 inside. The bench core boosts stumps on small separable sets to perfect training accuracy within a few rounds.",
    steps: [
      {
        title: "Start with uniform weights",
        explain:
          "Each of n examples gets weight 1/n. Weights are the algorithm's memory: they steer each next stump toward current mistakes.",
        code: "weights[i] = 1 / n for all i",
      },
      {
        title: "Fit the best weighted stump",
        explain:
          "Search every feature/midpoint-threshold/polarity and keep the stump minimizing weighted error (sum of weights where the stump disagrees with y). Polarity handles both 'left is class 1' and its reverse.",
        code: "err = sum(weights[i] where stump(x_i) != y_i)\nkeep (feature, threshold, polarity) with min err",
        check: "On perfectly separable 1D data the first stump already has err=0 and boosting stops after round 1.",
      },
      {
        title: "Weight the voter by its accuracy",
        explain:
          "alpha = 0.5 * ln((1-err)/err). A stump with err=0.1 earns alpha≈1.1; err near 0.5 earns alpha near 0 (ignore it); err below 0.5 is required — flip polarity instead of accepting worse-than-random.",
        code: "alpha = 0.5 * Math.log((1 - err) / err)",
        check: "err=0.25 gives alpha≈0.55; err=0.4 gives alpha≈0.20 — worse stumps vote more quietly.",
      },
      {
        title: "Reweight: mistakes get louder",
        explain:
          "Multiply each weight by exp(-alpha * y_i * h(x_i)) with +/-1 encoding: correct predictions shrink, mistakes grow by factor exp(2*alpha) relative. Renormalize weights to sum 1.",
        code: "w_i *= exp(-alpha * ySign_i * predSign_i); w_i /= sum(w)",
        check: "After reweighting, the stump just added has exactly 50% weighted error — the next stump must find a different angle.",
      },
      {
        title: "Vote with alpha-weighted signs",
        explain:
          "Final score = sum(alpha_r * h_r(x)); predict 1 when score >= 0. Add rounds while training error falls or a round budget ends — too many rounds eventually memorize label noise.",
        code: "score = sum(alpha * (stump(x) === 1 ? 1 : -1))\npredict = score >= 0 ? 1 : 0",
      },
    ],
    complexity: "O(rounds * (n*d*candidates + n)) — stump search dominates.",
    failureModes: [
      "Label noise: mislabeled points' weights explode exponentially; boosting chases them (use robust losses or cleaning for noisy data).",
      "err >= 0.5 at some round: alpha <= 0 — stop or flip; continuing corrupts the vote.",
      "Over-boosting: training accuracy saturates while held-out accuracy degrades — cap rounds on validation performance.",
    ],
    tryNext: "Building block: decision tree guide (a depth-1 tree is a stump). Theory: bias-variance (boosting mostly cuts bias).",
  },
];
