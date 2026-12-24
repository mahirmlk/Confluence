// Theory & maths track: context-first readings. Every entry is anchored in
// one concrete situation (no generic definitions), derives its formula,
// works the numbers, and names where the reasoning breaks.
export type TheoryEntry = {
  id: string;
  title: string;
  setting: string;
  question: string;
  derivation: string[];
  workedExample: string;
  edgeCases: string[];
  checkQuestion: string;
  checkAnswer: string;
  connectsTo: string;
};

export const theoryEntries: TheoryEntry[] = [
  {
    id: "bayes-base-rate-clinic",
    title: "Why a good test still flags mostly healthy patients",
    setting:
      "A clinic screens 10,000 people for a condition present in 1%. The test catches 90% of true cases and false-flags 5% of healthy people. A patient tests positive. How likely is the condition real?",
    question: "Most positives are false alarms — is the test broken, or is the arithmetic inevitable?",
    derivation: [
      "Count people before percentages: 1% of 10,000 = 100 sick; 90 true positives.",
      "9,900 healthy people; 5% false-flagged = 495 false positives.",
      "P(sick | positive) = 90 / (90 + 495) = 90/585 ≈ 15.4%. The denominator is all positives, not all patients.",
      "General form: posterior = (sensitivity * prevalence) / (sensitivity * prevalence + falseRate * (1 - prevalence)).",
    ],
    workedExample:
      "Raise prevalence to 6% (same test): true positives 540, false positives 470, posterior = 540/1010 ≈ 53.5%. The test did not change — the patient mix did. Below ~5.3% prevalence, a positive is still more likely false than true.",
    edgeCases: [
      "Prevalence 0%: posterior is 0/positive-count — undefined until you realize every alert is false by construction.",
      "Perfect sensitivity does not rescue a rare condition: false positives from the huge healthy majority still dominate.",
      "Improving specificity from 95% to 99% cuts false positives five-fold — usually worth more than extra sensitivity at low prevalence.",
    ],
    checkQuestion: "Prevalence 1%, sensitivity 90%, false rate 1% (specificity 99%). Posterior?",
    checkAnswer: "True positives 90, false positives 99, posterior = 90/189 ≈ 47.6%. Still under half — specificity had to improve 5x to get near a coin flip.",
    connectsTo: "Guided lab: Bayes & base rates. Algorithm: Gaussian naive Bayes (priors decide borderline cases).",
  },
  {
    id: "averaging-variance-correlation",
    title: "Averaging helps — until measurements move together",
    setting:
      "A lab times the same packing process. One timing has standard deviation 12s. Teams average n independent timings and report the mean's standard error.",
    question: "Why does quadrupling n only halve the uncertainty — and when does even that fail?",
    derivation: [
      "Var(sum of independent variables) = sum of variances = n*sigma^2.",
      "Mean divides the sum by n, and Var(c*X) = c^2*Var(X), so Var(mean) = n*sigma^2 / n^2 = sigma^2/n.",
      "SE = sigma/sqrt(n): quadrupling n (4x) multiplies SE by 1/sqrt(4) = 1/2.",
      "With pairwise correlation rho, Var(mean) = sigma^2/n * (1 + (n-1)*rho) — correlated copies barely average away.",
    ],
    workedExample:
      "sigma=12: n=4 gives SE=6s; n=16 gives SE=3s; n=64 gives SE=1.5s. Each halving costs 4x the measurements. With rho=0.5 at n=16: Var(mean) = (144/16)*(1+15*0.5) = 9*8.5 = 76.5, SE≈8.7s — worse than 4 independent measurements.",
    edgeCases: [
      "Duplicated rows are rho=1 copies: Var(mean) never falls, SE stays sigma however large n claims to be.",
      "Heavy-tailed timing distributions: the sigma/sqrt(n) law still holds for variance, but the mean's distribution approaches normality slowly.",
    ],
    checkQuestion: "sigma=12, n=100 independent. SE? And with rho=0.1?",
    checkAnswer: "Independent: 12/10 = 1.2s. Correlated: Var = (144/100)*(1+99*0.1)=1.44*10.9≈15.7, SE≈4.0s — 100 correlated readings behave like roughly 9 independent ones.",
    connectsTo: "Guided lab: Sampling & uncertainty. Algorithm: ridge regression (why correlated features inflate variance).",
  },
  {
    id: "entropy-coding-cost",
    title: "Surprise is the price of a symbol",
    setting:
      "You must transmit coin-flip outcomes where heads occurs 75% of the time. A fixed-length code spends 1 bit on every symbol. A good code spends less on heads (predicted) and more on tails (surprising).",
    question: "What is the fair average price per symbol, and what happens if your forecast is wrong?",
    derivation: [
      "Ideal code length for probability p is -log2(p) bits: p=0.75 costs 0.415 bits, p=0.25 costs 2 bits.",
      "Entropy H = expected cost under the TRUE distribution = -sum p*log2(p) = 0.811 bits here.",
      "If you code with forecast q but truth is p, average cost is cross-entropy H(p,q) = -sum p*log2(q), which exceeds H(p) by KL(p||q) >= 0.",
      "KL = 0 exactly when q = p. Mismatched forecasts always cost extra, even if 'close'.",
    ],
    workedExample:
      "Truth p=0.75. Forecast q=0.75: cost 0.811 bits. Forecast q=0.5 (fixed code): cost 1 bit. Forecast q=0.99: cost = -0.75*log2(0.99) - 0.25*log2(0.01) ≈ 0.011 + 1.661 = 1.672 bits — overconfidence on tails is punished brutally.",
    edgeCases: [
      "q=0 for an event that occurs: infinite cost. Never assign zero probability to possible events (hence clipping in log loss).",
      "Entropy is maximal (1 bit) at p=0.5 and zero at p=0 or 1: certainty is free to encode, maximal uncertainty costs the most.",
    ],
    checkQuestion: "Truth is a fair coin (p=0.5). Best forecast and its cost?",
    checkAnswer: "q=0.5, cost = H = 1 bit. Any other q costs more: q=0.9 costs -0.5*log2(0.9)-0.5*log2(0.1) ≈ 1.737 bits.",
    connectsTo: "Guided labs: Information theory, Mutual information. Algorithms: logistic/softmax regression (cross-entropy in nats).",
  },
  {
    id: "bias-variance-forecast",
    title: "Same street, forecast every morning",
    setting:
      "You forecast tomorrow's bakery queue length. Each day you refit on a fresh noisy sample. Your error comes from three places: a rigid rule (always predicts 10), sampling noise (the rule chases today's noise), and irreducible randomness.",
    question: "Why can a worse-fitting rule forecast better?",
    derivation: [
      "Expected squared error = bias^2 + variance + irreducible noise.",
      "Bias: systematic miss from a too-rigid model class (constant forecast). Variance: how much the fitted rule wiggles when the sample changes.",
      "Flexible rules (memorizing last week's exact pattern) cut bias but explode variance; rigid rules do the opposite.",
      "Adding data shrinks variance but leaves bias untouched — more data cannot fix the wrong model class.",
    ],
    workedExample:
      "Truth varies 8..12 by weekday (variance of truth around its mean ≈ 4, irreducible-ish for a no-weekday model). Constant-10 forecast: bias^2 ≈ 4 (misses weekday pattern), variance 0. Memorizing-yesterday forecast: bias ≈ 0, but yesterday's noise (sd 3) becomes today's full error, variance ≈ 9. Constant wins despite never being 'right'.",
    edgeCases: [
      "With infinite data, variance → 0 and only bias + noise remain: flexible wins eventually. Finite data is the whole game.",
      "Test error below train error is possible when the test sample is 'easier' — it does not mean leakage.",
    ],
    checkQuestion: "Doubling training data: which term(s) shrink?",
    checkAnswer: "Variance shrinks (roughly halved for averaging-like estimators). Bias and irreducible noise stay — model class and world unchanged.",
    connectsTo: "Guided lab: Forecasting. Algorithm: k-means (k as capacity). Theory: averaging-variance-correlation.",
  },
  {
    id: "eigen-directions",
    title: "Stretch, then rotate: axes a matrix keeps",
    setting:
      "A data cloud is stretched diagonally: points spread far along direction (1,2) and little across it. A matrix multiplies every vector; most directions get knocked off-axis, but a few special ones stay pointing the same way (only their length changes).",
    question: "How do you find those special directions, and why does ML care?",
    derivation: [
      "Eigenvector: A*v = lambda*v — output parallel to input; lambda is the stretch factor.",
      "For symmetric covariance C, eigenvectors are perpendicular and eigenvalues are variances along them; largest eigenvalue = most spread direction = PC1.",
      "Power iteration (v <- C*v/|C*v|) converges to the top eigenvector because the lambda1 component dominates geometrically.",
      "SVD generalizes this to any matrix: A = U*Sigma*V^T — rotate in, stretch axes, rotate out.",
    ],
    workedExample:
      "Points (x, 2x) exactly: covariance [[2.5, 5],[5, 10]] (for x in -2..2). Top eigenvector ≈ (0.447, 0.894) ∝ (1,2), eigenvalue 12.5 = all variance; explained ratio 100%. Add perpendicular noise sd 0.5: eigenvalues 12.5 and 0.25, PC1 explains 12.5/12.75 ≈ 98%.",
    edgeCases: [
      "Isotropic data (equal eigenvalues): every direction is 'top' — PC1 is arbitrary and unstable under resampling.",
      "Negative eigenvalues cannot occur for covariance (it is positive semidefinite) but general matrices can flip directions (lambda < 0).",
      "Eigenvectors are defined up to sign: (1,2) and (-1,-2) are the same axis.",
    ],
    checkQuestion: "Covariance [[4,0],[0,1]]: PC1 direction and explained ratio?",
    checkAnswer: "PC1 = (1,0) (x-axis), eigenvalue 4; ratio 4/(4+1) = 80%.",
    connectsTo: "Algorithm: PCA by power iteration. Guided labs: Low-rank approximation, Span & coordinates.",
  },
  {
    id: "gd-stability-cliff",
    title: "The learning-rate cliff",
    setting:
      "Gradient descent on f(w) = 2*w^2 (so gradient = 4w). Each step: w <- w - eta*4w = w*(1 - 4*eta). You choose eta. Nothing else changes.",
    question: "Why does a slightly-too-large eta destroy training instead of just slowing it?",
    derivation: [
      "Recurrence: w_t = (1 - 4*eta)^t * w_0. Convergence needs |1 - 4*eta| < 1, i.e. 0 < eta < 0.5.",
      "eta = 0.25: factor 0 — exact optimum in one step (the cliff's sweet spot for this quadratic).",
      "eta = 0.4: factor -0.6 — converges while oscillating across the minimum.",
      "eta = 0.5: factor -1 — alternates forever, zero progress. eta = 0.55: factor -1.2 — diverges while oscillating.",
    ],
    workedExample:
      "Start w=1. eta=0.4: 1, -0.6, 0.36, -0.216... loss 2, 0.72, 0.259... falls. eta=0.55: 1, -1.2, 1.44, -1.728... loss grows 2, 2.88, 4.15... The boundary eta=0.5 is where 'bigger steps, faster learning' silently becomes 'permanent oscillation'.",
    edgeCases: [
      "Steepest curvature sets the limit: with Hessian eigenvalue L, need eta < 2/L. Ill-conditioned problems have one direction forcing tiny eta while flat directions crawl.",
      "Stochastic gradients blur the cliff (noise kicks you around) but the same stability bound governs the mean dynamics.",
      "Loss exploding after a few good steps usually means eta crossed the bound for the sharpest direction, not a bug in gradients.",
    ],
    checkQuestion: "f(w)=2w^2, eta=0.3, w0=2. w after 3 steps?",
    checkAnswer: "Factor (1-1.2) = -0.2. w: 2 -> -0.4 -> 0.08 -> -0.016. Converges fast because eta is near the one-step optimum 0.25.",
    connectsTo: "Algorithm: linear regression GD (step 3 is this cliff in practice). Guided lab: Optimization.",
  },
  {
    id: "mutual-information-sensors",
    title: "Two sensors, one truth",
    setting:
      "A tank gauge reads the true level X perfectly. A second sensor reports Y = X with bits flipped at rate p (a binary-symmetric channel). How much does Y tell you about X?",
    question: "At what flip rate does the second sensor become useless — and when is it secretly perfect again?",
    derivation: [
      "Mutual information I(X;Y) = H(Y) - H(Y|X). For uniform X, Y is uniform so H(Y)=1 bit.",
      "Given X, Y differs only by flips: H(Y|X) = H(p) (binary entropy of flip rate).",
      "So I = 1 - H(p) bits: p=0 -> 1 bit (perfect copy), p=0.5 -> 0 (pure noise), p=1 -> 1 bit (perfectly inverted copy — still fully informative!).",
      "Agreement is not information: p=0.9 agrees rarely yet carries I = 1 - H(0.9) ≈ 0.531 bits, same as p=0.1.",
    ],
    workedExample:
      "p=0.1: I ≈ 0.531 bits per reading. p=0.3: H(0.3)≈0.881, I≈0.119 bits. To move 100 bits of level data you need ≈100/0.119 ≈ 840 readings at p=0.3 versus 189 at p=0.1.",
    edgeCases: [
      "Constant sensor (always reports 0): H(Y)=0, so I=0 regardless of X — a broken sensor that never varies carries no information.",
      "MI is symmetric: I(X;Y)=I(Y;X). 'Sensor informs about tank' equals 'tank informs about sensor reading'.",
      "Deterministic invertible transforms preserve MI; many-to-one maps (thresholding) destroy it irreversibly.",
    ],
    checkQuestion: "A sensor flips every bit (p=1). MI? Agreement rate?",
    checkAnswer: "MI = 1 - H(1) = 1 bit (perfect information once you know the inversion). Agreement = 0%. Information and agreement are different quantities.",
    connectsTo: "Guided labs: Information theory, Mutual information. Theory: entropy-coding-cost.",
  },
  {
    id: "regularization-geometry",
    title: "Why L1 corners, L2 circles",
    setting:
      "Fit a line to points with loss ellipses (contours of equal loss). Add a penalty constraint: ||w||_1 <= t (diamond: |w1|+|w2| <= t) or ||w||_2 <= t (circle). The solution is where a loss ellipse first touches the constraint shape.",
    question: "Why does the diamond produce exact zeros (feature selection) while the circle only shrinks?",
    derivation: [
      "Unconstrained optimum w* usually lies outside the constraint; optimum sits on the boundary where ellipse meets shape.",
      "Diamond boundary has corners on the axes. Ellipses expanding from w* hit a corner first generically — corner on an axis means one weight is exactly 0.",
      "Circle boundary is smooth everywhere: touch point generically has both weights nonzero, just shrunk toward 0.",
      "Penalty vs constraint are two views of one dial (Lagrange): bigger t = weaker regularization.",
    ],
    workedExample:
      "Loss contours centered at (3, 0.4) (nearly axis-aligned ellipse). Circle t=1: touch near (0.99, 0.13) — both kept, shrunk. Diamond t=1: ellipse growing from (3,0.4) reaches corner (1,0) before any edge point — w2 = 0 exactly, w1 = 1. Same t, different sparsity.",
    edgeCases: [
      "Correlated features: L1 picks one of a correlated pair arbitrarily (unstable selection); L2 spreads weight across both (stable, interpretable as group effect).",
      "t large enough to contain w*: constraint inactive, both penalties give the unregularized fit.",
      "L1 zeros are exact only at the corner-touch; near-corners give small-but-nonzero weights.",
    ],
    checkQuestion: "Unconstrained optimum is (0.2, 0.1). Constraint t=1 (either norm). Regularized solution?",
    checkAnswer: "Unchanged: (0.2, 0.1) is inside both the diamond (0.3 <= 1) and circle. Regularization only bites when the constraint excludes the unconstrained optimum.",
    connectsTo: "Guided lab: Optimization. Algorithms: linear/logistic GD (add penalty gradient: L2 adds lambda*w; L1 adds lambda*sign(w) a.e.).",
  },
];
