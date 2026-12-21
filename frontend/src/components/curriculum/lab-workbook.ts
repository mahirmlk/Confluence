export type WorkbookItem = { prompt: string; hint: string; solution: string };

export type WorkbookEntry = {
  scratchTitle: string;
  scratchIntro: string;
  scratchSteps: string[];
  scratchPython: string;
  scratchExpected: string;
  problems: WorkbookItem[];
  questions: WorkbookItem[];
};

// Companion problems and from-scratch implementations for the 30 Lab Bench
// lessons. Every scratch program runs standalone and prints scratchExpected.
export const WORKBOOK: Record<string, WorkbookEntry> = {
  vectors: {
    scratchTitle: "Cosine similarity from coordinate loops",
    scratchIntro: "No library similarity call. Two loops accumulate the dot product and both squared lengths, then one division gives cosine.",
    scratchSteps: ["Check the vectors share a length and reject zero lengths.", "Accumulate dot, normA squared and normB squared in one pass.", "Return dot divided by the square root of the product of squared lengths."],
    scratchPython: `def cosine(a, b):
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    return dot / (na * nb) ** 0.5

c = cosine([2.0, 0.0], [1.0, 3 ** 0.5])
print(f"cosine {c:.4f}")`,
    scratchExpected: "cosine 0.5000",
    problems: [
      { prompt: "a = (3, 4) and b = (4, 3). Compute the dot product and the cosine similarity.", hint: "Both lengths are 5. Divide the dot product by 25.", solution: "Dot product is 12 + 12 = 24. Cosine is 24 / 25 = 0.96. The angle is arccos(0.96), about 16.26 degrees." },
      { prompt: "Two arrows have lengths 2 and 5 with 120 degrees between them. What is the dot product?", hint: "cos(120 degrees) = -0.5.", solution: "Dot product is 2 * 5 * (-0.5) = -5. The negative value records that the projection of one arrow on the other points backwards." },
      { prompt: "Query q = (1, 0). Document A is (2, 1) and document B repeats it five times as (10, 5). Compare cosine(q, A) and cosine(q, B) with the two dot products.", hint: "B is a positive multiple of A, so direction is unchanged.", solution: "Dot products are 2 and 10. Cosines are both 2/sqrt(5), about 0.8944, because B only stretches A. Repetition changes the dot product and leaves cosine alone." },
      { prompt: "a = (1, 2) and b = (2, -1). Compute the dot product and cosine, then name the geometric relationship.", hint: "Multiply matching coordinates and add.", solution: "Dot product is 2 - 2 = 0, so cosine is 0. The vectors are perpendicular: neither points along the other at all." },
    ],
    questions: [
      { prompt: "A retrieval system ranks by Euclidean distance. Query (1, 0), candidate X (3, 0), candidate Y (1, 1). Which candidate wins on distance, and which wins on cosine?", hint: "Distance uses endpoints. Cosine uses direction only.", solution: "Distances are 2 for X and 1 for Y, so Y wins on distance. Cosines are 1 for X and about 0.7071 for Y, so X wins on cosine. The two rules answer different questions." },
      { prompt: "Why is cosine similarity undefined for the zero vector when Euclidean distance still works?", hint: "Distance needs only coordinates. Cosine needs a direction.", solution: "Distance from zero to b is the length of b, which is well defined. Cosine divides by the zero length and asks for an angle from a vector with no direction, so no value exists." },
    ],
  },
  matrices: {
    scratchTitle: "Determinant and inverse of a 2 by 2 matrix",
    scratchIntro: "For [[a, b], [c, d]] the determinant is ad minus bc. The inverse swaps a and d, negates b and c, then divides by the determinant.",
    scratchSteps: ["Compute det = a*d - b*c and check it is not zero.", "Build [[d, -b], [-c, a]] and divide each entry by det.", "Verify by multiplying the inverse with the original matrix."],
    scratchPython: `a, b, c, d = 2.0, 1.0, 0.0, 3.0
det = a * d - b * c
inv = [[d / det, -b / det], [-c / det, a / det]]
x, y = inv[0][0] * 5 + inv[0][1] * 9, inv[1][0] * 5 + inv[1][1] * 9
print(f"det {det:.1f} solve {x:.1f} {y:.1f}")`,
    scratchExpected: "det 6.0 solve 1.0 3.0",
    problems: [
      { prompt: "A = [[3, 1], [2, 4]]. Compute det A and the image of (1, 2).", hint: "det is 3*4 - 1*2. The image is 1 times column one plus 2 times column two.", solution: "det A = 12 - 2 = 10. A(1, 2) = (3 + 2, 2 + 8) = (5, 10)." },
      { prompt: "Two transforms B and C have determinants -2 and 3. What are the determinant and area scale of BC?", hint: "Determinants multiply under composition.", solution: "det(BC) = (-2)(3) = -6. Area scale is 6. The sign records that orientation flips once." },
      { prompt: "Solve [[2, 1], [0, 3]] x = (5, 9) by back substitution.", hint: "Read the second row first: 3*x2 = 9.", solution: "x2 = 3, then 2*x1 + 3 = 5 gives x1 = 1. The solution is (1, 3)." },
      { prompt: "A = [[1, 2], [3, 4]]. Compute det A, the area scale, and say whether orientation flips.", hint: "det is ad - bc = 1*4 - 2*3.", solution: "det A = -2. Area scale is 2, and the negative sign means the map reflects orientation while doubling area." },
    ],
    questions: [
      { prompt: "A shear [[1, 2], [0, 1]] has determinant 1. Does it preserve distances?", hint: "Follow the point (1, 1) and its length.", solution: "No. Area is preserved because the determinant is 1, but (1, 1) maps to (3, 1), whose length grows from sqrt(2) to sqrt(10). Area preservation and distance preservation are different claims." },
      { prompt: "Why does a zero determinant block every inverse method, including row reduction?", hint: "Think about what the columns do to the unit square.", solution: "Zero determinant means the columns are parallel, so the map flattens the plane onto a line. Distinct inputs share one output, and no rule can recover which input produced it." },
    ],
  },
  "span-bases": {
    scratchTitle: "Coordinates in a triangular basis",
    scratchIntro: "With basis columns (1, 0) and (1, h), the second coordinate of the target fixes the second coefficient directly. The first coefficient then cancels the horizontal part.",
    scratchSteps: ["Put the basis vectors in the columns of B.", "Set b = target_y / h from the second row.", "Set a = target_x - b from the first row, since the first basis vector is (1, 0)."],
    scratchPython: `def coords(h, tx, ty):
    b = ty / h
    a = tx - b
    return a, b

a, b = coords(0.25, 0.0, 1.0)
print(f"a {a:.1f} b {b:.1f}")`,
    scratchExpected: "a -4.0 b 4.0",
    problems: [
      { prompt: "Basis (1, 0) and (1, 0.5). Write (3, 1) in this basis.", hint: "b = 1 / 0.5 = 2, then a = 3 - b.", solution: "b = 2 and a = 1. Check: (1, 0) + 2*(1, 0.5) = (3, 1)." },
      { prompt: "At what height h do the coefficients for target (0, 1) reach magnitude 10?", hint: "b = 1/h, so solve 1/h = 10.", solution: "h = 0.1 (or -0.1 with both signs flipped). Coefficients are -10 and 10." },
      { prompt: "Basis vectors (1, 0) and (2, 0) with target (3, 0). How many representations exist?", hint: "Both vectors lie on the x-axis. Count free parameters.", solution: "Infinitely many. Any a and b with a + 2b = 3 works, for example (3, 0), (1, 1) and (-1, 2). Two vectors on one line cannot form a basis of the plane." },
      { prompt: "Basis (1, 0) and (1, -0.5). Write (0, 1) in this basis.", hint: "b = 1 / (-0.5). Then a = -b for x-coordinate 0.", solution: "b = -2 and a = 2. Check: 2*(1, 0) - 2*(1, -0.5) = (0, 1). Crossing below the axis flips both signs." },
    ],
    questions: [
      { prompt: "Large cancelling coefficients appear at small h. Does that prove the basis is dependent?", hint: "Dependence is an exact property. Size is a numerical one.", solution: "No. For every nonzero h the columns are independent and the representation is unique. Large coefficients warn that small input errors amplify, which is conditioning, not dependence." },
      { prompt: "Why does crossing h = 0 flip both coefficient signs for the same target?", hint: "b = 1/h changes sign when h does.", solution: "The second basis vector tips below the axis, so reaching height 1 needs a negative multiple of it. The first coefficient follows because a = -b here." },
    ],
  },
  "matrix-svd": {
    scratchTitle: "Rank-one reconstruction through the eigen decomposition",
    scratchIntro: "The leading left singular direction is the top eigenvector of A A-transpose. Keeping that component and dropping the rest gives the rank-one approximation and its Frobenius error.",
    scratchSteps: ["Form M = A A-transpose and compute its eigen decomposition.", "Take the largest eigenvalue and its eigenvector u.", "Approximate A by sigma * u * v-transpose and measure the residual."],
    scratchPython: `import numpy as np
A = np.diag([4.0, 2.0])
vals, vecs = np.linalg.eigh(A @ A.T)
k = int(np.argmax(vals))
sigma = vals[k] ** 0.5
u = vecs[:, k]
v = A.T @ u / sigma
approx = sigma * np.outer(u, v)
err = np.linalg.norm(A - approx)
print(f"error {err:.1f}")`,
    scratchExpected: "error 2.0",
    problems: [
      { prompt: "Singular values are 5, 3 and 1. What Frobenius error follows from keeping the top two components?", hint: "Only the discarded value contributes.", solution: "Error is 1, the discarded singular value. Squared error is 1 against total energy 35." },
      { prompt: "diag(6, 8) is rotated by orthogonal matrices. What are its singular values and rank-one error?", hint: "Rotation preserves singular values. Sort descending: 8 then 6.", solution: "Singular values are 8 and 6. Rank-one error is 6, and retained energy share is 64/100 = 64 percent." },
      { prompt: "A matrix has squared energy 50 and rank-one residual squared 2. What share of energy is kept?", hint: "Kept energy is total minus residual.", solution: "Kept share is 48/50 = 96 percent. The residual norm itself is sqrt(2), about 1.4142, in squared-energy units." },
      { prompt: "Singular values are 10 and 6. What share of squared energy does rank one keep?", hint: "Square both values: 100 and 36.", solution: "100/136, about 73.53 percent. Dropping the second component loses over a quarter of the energy here, with error 6." },
    ],
    questions: [
      { prompt: "Retained energy is 99 percent. Can the discarded 1 percent still decide a classification?", hint: "Energy measures reconstruction size, not label relevance.", solution: "Yes. A small-variance direction can separate the classes while large directions vary within each class. Energy retention alone cannot certify downstream usefulness." },
      { prompt: "Why does rotating A by orthogonal matrices leave singular values unchanged?", hint: "Rotations preserve lengths and angles.", solution: "Orthogonal factors only re-express the same stretches in new coordinates. The stretch sizes, which are the singular values, stay fixed." },
    ],
  },
  "discrete-probability": {
    scratchTitle: "Binomial probabilities by recurrence",
    scratchIntro: "Start from P(0) = (1-p)^n and step upward with P(k+1) = P(k) * (n-k)/(k+1) * p/(1-p). No factorials and no overflow from large binomial coefficients.",
    scratchSteps: ["Compute P(0) directly.", "Recur to the wanted k, multiplying by the ratio each step.", "Check the full distribution sums to one when all k are listed."],
    scratchPython: `def binom_pmf(n, p, k):
    prob = (1 - p) ** n
    for i in range(k):
        prob *= (n - i) / (i + 1) * p / (1 - p)
    return prob

print(f"P1 {binom_pmf(10, 0.1, 1):.4f} Pany {1 - binom_pmf(10, 0.1, 0):.4f}")`,
    scratchExpected: "P1 0.3874 Pany 0.6513",
    problems: [
      { prompt: "Four independent trials each succeed with p = 0.25. What is P(exactly one success)?", hint: "Choose the successful trial, then multiply.", solution: "4 * 0.25 * 0.75^3 = 0.4219. The complement check: P(none) = 0.3164, so P(any) = 0.6836." },
      { prompt: "How many independent p = 0.1 trials reach at least a 99 percent chance of one hit?", hint: "Solve 1 - 0.9^n >= 0.99.", solution: "n = 44. At n = 43 the chance is about 98.9 percent, and at 44 it is about 99.03 percent." },
      { prompt: "A fair coin is tossed five times. What is P(exactly three heads)?", hint: "C(5, 3) = 10 sequences out of 32 equally likely outcomes.", solution: "10/32 = 0.3125. Each three-head sequence has probability (1/2)^5, and there are 10 such sequences." },
      { prompt: "Three independent trials each succeed with p = 0.2. What is the chance of at least one success?", hint: "Cube the miss probability, then take the complement.", solution: "1 - 0.8^3 = 1 - 0.512 = 0.488, so 48.8 percent. Expected successes are only 0.6, yet any-hit odds sit near one half." },
    ],
    questions: [
      { prompt: "Expected hits equal 1. What share of rounds still have zero hits at p = 0.1?", hint: "Expected count 1 needs n = 10 here. Find P(0).", solution: "About 34.87 percent, since 0.9^10 is about 0.3487. An average of one hit per round does not promise a hit in each round." },
      { prompt: "Why does the recurrence avoid the overflow that factorials cause at large n?", hint: "Each step multiplies by a modest ratio instead of forming huge integers.", solution: "The recurrence carries one probability, always between 0 and 1, and scales it by (n-k)/(k+1) * p/(1-p). Factorials instead form numbers far beyond double range before dividing." },
    ],
  },
  bayes: {
    scratchTitle: "Posterior from expected counts",
    scratchIntro: "Convert rates to counts in a fixed population first. The posterior is then one division of counted alerts, with no formula to misapply.",
    scratchSteps: ["Fix a population size N and a prevalence.", "Count defective, true alerts, good parts and false alerts.", "Divide true alerts by all alerts."],
    scratchPython: `N = 10000
prev = 0.01
sens = 0.90
fpr = 0.05
defective = N * prev
alerts_true = defective * sens
alerts_false = (N - defective) * fpr
ppv = alerts_true / (alerts_true + alerts_false)
print(f"true {alerts_true:.0f} false {alerts_false:.0f} ppv {ppv:.4f}")`,
    scratchExpected: "true 90 false 495 ppv 0.1538",
    problems: [
      { prompt: "Prevalence 2 percent, sensitivity 90 percent, false-positive rate 5 percent, in 10,000 parts. How many true and false alerts occur, and what is the posterior?", hint: "Defective parts number 200. Good parts number 9,800.", solution: "True alerts 180, false alerts 490. Posterior is 180/670, about 26.87 percent." },
      { prompt: "At prevalence 1 percent, how low must the false-positive rate fall for the posterior to reach 50 percent with sensitivity 90 percent?", hint: "Set true alerts equal to false alerts per 10,000 parts.", solution: "True alerts are 90. Good parts are 9,900, so the false-positive rate must be 90/9900, about 0.91 percent. Specificity must reach about 99.09 percent." },
      { prompt: "A test has sensitivity 99 percent and false-positive rate 1 percent. Prevalence is 0.1 percent. What is the posterior in 100,000 people?", hint: "Count 100 true cases and 99,900 non-cases first.", solution: "True alerts 99, false alerts 999. Posterior is 99/1098, about 9.02 percent, despite both test rates looking excellent." },
      { prompt: "Prevalence 5 percent, sensitivity 90 percent, false-positive rate 5 percent, in 10,000 parts. What posterior does an alert carry?", hint: "Defective parts number 500 of 10,000.", solution: "True alerts 450, false alerts 475. Posterior is 450/925, about 48.65 percent. Near the crossover, an alert is close to a coin flip." },
    ],
    questions: [
      { prompt: "Sensitivity rises from 90 to 95 percent at fixed prevalence and false-positive rate. Does the posterior rise?", hint: "Only the numerator path grows.", solution: "Yes. True alerts grow in proportion to sensitivity while false alerts stay fixed, so the true share of alerts rises. Real threshold changes usually move both rates together, which needs a fresh count." },
      { prompt: "Why can a posterior computed on the whole population mislead for one ward or factory line?", hint: "Prevalence is an input. Subgroups carry their own base rates.", solution: "The formula weights each path by prevalence. A subgroup with a different defect rate inserts a different weight, so the population posterior need not apply inside it." },
    ],
  },
  "sampling-statistics": {
    scratchTitle: "Empirical standard error from repeated means",
    scratchIntro: "Draw many samples of size n from a population with known spread, average each sample, then measure the spread of those means. Compare it with sigma over sqrt(n).",
    scratchSteps: ["Draw B samples of size n with a fixed seed.", "Average each sample to get B means.", "Report the standard deviation of the means beside sigma/sqrt(n)."],
    scratchPython: `import numpy as np
rng = np.random.default_rng(7)
means = rng.normal(0, 12, size=(10000, 16)).mean(axis=1)
print(f"empirical {means.std(ddof=1):.2f} theory 3.00")`,
    scratchExpected: "empirical 3.02 theory 3.00",
    problems: [
      { prompt: "Population sigma is 20 seconds. What sample size gives a standard error of 2 seconds?", hint: "Solve 20/sqrt(n) = 2.", solution: "n = 100. At n = 25 the standard error is 4 seconds, so quadrupling n halves it." },
      { prompt: "Two studies report means from n = 9 and n = 36 with the same sigma. How do their standard errors compare?", hint: "Both use sigma/sqrt(n).", solution: "The n = 36 study has half the standard error, since sqrt(36) is twice sqrt(9)." },
      { prompt: "Variance of the mean at n = 25 is 36. What is sigma, and what is the variance at n = 100?", hint: "Var(mean) = sigma^2/n, so sigma^2 = 36*25.", solution: "sigma^2 = 900, so sigma = 30. At n = 100 the variance falls to 9." },
      { prompt: "Population sigma is 8 seconds. What standard error does n = 64 give?", hint: "SE is sigma divided by sqrt(n).", solution: "8/8 = 1 second. Sixteen observations would give 2 seconds, so quadrupling n halves the error again." },
    ],
    questions: [
      { prompt: "A dataset has 10,000 rows copied from 100 distinct measurements. Is n = 10,000 the right sample size for the standard error?", hint: "Count independent information, not rows.", solution: "No. Duplicates add no independent variation, so the effective n is closer to 100. Using 10,000 understates the standard error by a factor of 10." },
      { prompt: "Why does quadrupling n only halve the standard error?", hint: "Standard error scales with 1/sqrt(n).", solution: "Because sqrt(4n) = 2*sqrt(n). Precision gains diminish: each further halving costs four times the data of the last one." },
    ],
  },
  "info-theory": {
    scratchTitle: "Entropy, cross-entropy and KL from loops",
    scratchIntro: "All three quantities are weighted log sums. One pass computes expected surprise under the forecast, and subtracting source entropy isolates the KL excess.",
    scratchSteps: ["Validate that both distributions sum to one.", "Accumulate cross-entropy as sum of -p log q.", "Subtract entropy H(P) to get KL(P||Q)."],
    scratchPython: `import math
P = [0.75, 0.25]
Q = [0.75, 0.25]
cross = sum(-p * math.log2(q) for p, q in zip(P, Q))
ent = sum(-p * math.log2(p) for p in P if p > 0)
print(f"cross {cross:.4f} entropy {ent:.4f} kl {cross - ent:.4f}")`,
    scratchExpected: "cross 0.8113 entropy 0.8113 kl 0.0000",
    problems: [
      { prompt: "Source P is (0.5, 0.5) and forecast Q is (0.9, 0.1). Compute cross-entropy and KL in bits.", hint: "Cross-entropy averages -log2 q under P.", solution: "Cross-entropy is 0.5*0.1520 + 0.5*3.3219, about 1.7370 bits. Entropy of P is 1 bit, so KL is about 0.7370 bits." },
      { prompt: "Forecast Q puts probability 0 on an outcome with source probability 0.1. What is the cross-entropy?", hint: "Take the limit of -log2(q) as q approaches 0.", solution: "Infinite. One term is 0.1 * infinity, so the expected cost diverges. Smoothing forecasts away from exact zero avoids this." },
      { prompt: "Source entropy is 2 bits and KL(P||Q) is 0.3 bits. What cross-entropy do you pay on average?", hint: "Cross-entropy splits as entropy plus KL.", solution: "2.3 bits per observation on average. The 2 bits belong to the source itself, and 0.3 bits is the forecast penalty." },
      { prompt: "Source and forecast are both (0.5, 0.5). What are cross-entropy and KL?", hint: "Matching distributions carry zero excess cost.", solution: "Cross-entropy is 1 bit, all of it source entropy. KL is 0, since the forecast already matches the source." },
    ],
    questions: [
      { prompt: "Two forecasts give the same most likely class. Can their cross-entropies differ a lot?", hint: "Cross-entropy sees the full distribution, not just the argmax.", solution: "Yes. Forecasts (0.51, 0.49) and (0.99, 0.01) both rank class one first, yet the second pays far more when class two occurs. Ranking and probability quality are separate properties." },
      { prompt: "Why is KL(P||Q) different from KL(Q||P) in general?", hint: "The averaging weights also swap.", solution: "Each direction averages log ratios under its first argument. Swapping changes both the weights and the ratios, so the values differ except in special cases such as P = Q." },
    ],
  },
  "mutual-information": {
    scratchTitle: "Mutual information from a joint table",
    scratchIntro: "Build the 2 by 2 joint table for flip probability p, sum rows and columns for marginals, then accumulate p(x,y) log(p(x,y)/(p(x)p(y))).",
    scratchSteps: ["Fill the joint table from the flip rate and a fair input.", "Compute row and column sums for the marginals.", "Sum positive cells times their log ratio in bits."],
    scratchPython: `import math
p = 0.1
joint = [[(1 - p) / 2, p / 2], [p / 2, (1 - p) / 2]]
px = [sum(row) for row in joint]
py = [joint[0][j] + joint[1][j] for j in range(2)]
mi = 0.0
for i in range(2):
    for j in range(2):
        v = joint[i][j]
        mi += v * math.log2(v / (px[i] * py[j]))
print(f"mi {mi:.4f}")`,
    scratchExpected: "mi 0.5310",
    problems: [
      { prompt: "Flip rate is 0.25 on a fair bit. Compute the mutual information in bits.", hint: "I = 1 - H2(0.25), and H2(0.25) is about 0.8113.", solution: "I is about 0.1887 bits. A quarter of the flips remain as uncertainty even after observing the output." },
      { prompt: "Input is fair and the channel copies it with flip rate 0.5. What are H(X|Y) and I(X;Y)?", hint: "At p = 0.5 the output distribution is the same for both inputs.", solution: "H(X|Y) = 1 bit and I = 0 bits. The observation leaves the prior untouched." },
      { prompt: "Y always equals X inverted, with X fair. Compute I(X;Y).", hint: "Knowing Y determines X exactly.", solution: "H(X|Y) = 0, so I = 1 bit. Perfect disagreement carries the same information as perfect agreement here." },
      { prompt: "Fair input through a 10 percent flip channel. What uncertainty about X remains after seeing Y?", hint: "Remaining uncertainty is H2(0.1).", solution: "About 0.4690 bits remain, so each observation carries about 0.5310 bits. The copy looks accurate but still leaves flipping doubt." },
    ],
    questions: [
      { prompt: "Accuracy of Y as a copy of X is 10 percent. Can Y still be fully informative?", hint: "Informativeness measures remaining uncertainty, not agreement.", solution: "Yes, when flips are systematic. At flip rate 0.9 accuracy is 10 percent yet I is about 0.5310 bits, and at flip rate 1.0 accuracy is zero with I equal to 1 bit." },
      { prompt: "Why does a constant input force mutual information to zero even on a noiseless channel?", hint: "H(X) is zero, and I cannot exceed H(X).", solution: "A constant carries no uncertainty to remove. Copying it perfectly changes nothing about what an observer knows." },
    ],
  },
  derivatives: {
    scratchTitle: "Forward and centred differences on a cubic",
    scratchIntro: "For f(x) = x^3 at x = 2 the exact slope is 12. Tabulating both estimates over shrinking steps shows which error term survives.",
    scratchSteps: ["Evaluate f at x-h, x and x+h.", "Form the forward slope over h and the centred slope over 2h.", "Print errors against 12 for h = 1, 0.5 and 0.25."],
    scratchPython: `def f(x):
    return x ** 3

x = 2.0
for h in (1.0, 0.5, 0.25):
    fwd = (f(x + h) - f(x)) / h
    cen = (f(x + h) - f(x - h)) / (2 * h)
    print(f"h {h} fwd_err {fwd - 12:.2f} cen_err {cen - 12:.4f}")`,
    scratchExpected: "h 1.0 fwd_err 7.00 cen_err 1.0000\nh 0.5 fwd_err 3.25 cen_err 0.2500\nh 0.25 fwd_err 1.56 cen_err 0.0625",
    problems: [
      { prompt: "For f(x) = x^3 at x = 2 with h = 0.25, compute the centred slope and its error.", hint: "Centred error is h^2 for this cubic.", solution: "Centred slope is 12 + 0.0625 = 12.0625. Error is 0.0625." },
      { prompt: "For f(x) = x^2 at x = 3 with h = 0.4, compute forward and centred slopes.", hint: "Forward error for x^2 is h. Centred is exact for quadratics.", solution: "Forward slope is 6 + 0.4 = 6.4. Centred slope is exactly 6, since the quadratic terms cancel." },
      { prompt: "Centred error for the cubic scales as h^2. What h gives error below 0.0004?", hint: "Solve h^2 < 0.0004.", solution: "h below 0.02. At h = 0.02 the error is exactly 0.0004, so a strictly smaller step is needed for strictly below." },
      { prompt: "For f(x) = x^3 at x = 2 with h = 0.5, compute both slope estimates.", hint: "Forward error is 6h + h^2. Centred error is h^2.", solution: "Forward slope is 12 + 3.25 = 15.25. Centred slope is 12 + 0.25 = 12.25. Symmetry removed the large first-order term." },
    ],
    questions: [
      { prompt: "Why does halving h quarter the centred error here but only halve the forward error?", hint: "Forward error is order h. Centred error is order h^2 for this function.", solution: "The forward difference keeps a first-order term 6h, which halves with h. Symmetry cancels that term in the centred difference, leaving h^2, which quarters." },
      { prompt: "Why can a very small h make the computed slope worse in floating point?", hint: "Two nearly equal numbers subtract.", solution: "f(x+h) and f(x) agree in most digits, so their difference keeps few significant digits. Rounding error then dominates once h is tiny, even though truncation error keeps falling." },
    ],
  },
  "multivariable-calculus": {
    scratchTitle: "Steepest heading from the gradient",
    scratchIntro: "The directional derivative along a unit heading is the dot product with the gradient. Scanning headings finds the maximum near the gradient angle.",
    scratchSteps: ["Store the gradient (2, 4) at the point.", "For each whole-degree heading compute 2cos + 4sin.", "Report the heading with the largest slope and that slope."],
    scratchPython: `import math
best_a, best_v = 0, -1e9
for a in range(361):
    r = math.radians(a)
    v = 2 * math.cos(r) + 4 * math.sin(r)
    if v > best_v:
        best_a, best_v = a, v
print(f"heading {best_a} slope {best_v:.4f}")`,
    scratchExpected: "heading 63 slope 4.4720",
    problems: [
      { prompt: "Gradient is (2, 4). What is the slope along heading (-0.8, 0.6)?", hint: "Dot the gradient with the unit heading.", solution: "2*(-0.8) + 4*0.6 = -1.6 + 2.4 = 0.8. The heading still climbs, but slowly." },
      { prompt: "Gradient is (-3, 0). Which cardinal heading climbs fastest, and at what rate?", hint: "The steepest heading points along the gradient itself.", solution: "West, 180 degrees, at rate 3 per unit distance. East descends at rate 3." },
      { prompt: "For gradient (1, 1), compare slopes at 0, 45 and 90 degrees.", hint: "Use cos and sin of each heading.", solution: "At 0 degrees slope is 1. At 45 degrees slope is sqrt(2), about 1.4142. At 90 degrees slope is 1 again. The diagonal beats both axes." },
      { prompt: "Gradient is (0, -5). Which cardinal heading climbs fastest, and at what rate?", hint: "Head along the gradient direction itself.", solution: "South, at 270 degrees, at rate 5 per unit distance. North descends at rate 5, and east or west stay level." },
    ],
    questions: [
      { prompt: "Why can the steepest heading beat both coordinate axes?", hint: "It collects gains from both partial derivatives at once.", solution: "A diagonal unit step moves in x and y together. Its slope adds both contributions scaled by cosine and sine, so it can exceed either axis slope when both partials share a sign." },
      { prompt: "Zero gradient at a point. Does that guarantee a minimum?", hint: "A saddle also has zero gradient.", solution: "No. Stationary points include maxima, minima and saddles. Curvature in each direction, summarised by the Hessian, decides which case holds." },
    ],
  },
  "chain-rule": {
    scratchTitle: "One backpropagation step by hand",
    scratchIntro: "Loss to prediction to score to weight. Multiply the three local slopes, step against the gradient, and confirm the loss falls.",
    scratchSteps: ["Compute p = sigmoid(2w) with w = 2, x = 2, target 1.", "Form loss 0.5*(1-p)^2 and gradient 2*(p-1)*p*(1-p).", "Step w by -0.1*gradient and recompute the loss."],
    scratchPython: `import math
def sig(z):
    return 1 / (1 + math.exp(-z))

w, x, y = 0.0, 2.0, 1.0
p = sig(x * w)
grad = x * (p - y) * p * (1 - p)
w2 = w - 0.1 * grad
p2 = sig(x * w2)
print(f"loss {0.5 * (1 - p) ** 2:.4f} new_loss {0.5 * (1 - p2) ** 2:.4f} grad {grad:.2f}")`,
    scratchExpected: "loss 0.1250 new_loss 0.1188 grad -0.25",
    problems: [
      { prompt: "x = 2, target 1, w = 1. Compute p, the half-squared loss and dL/dw.", hint: "p = sigmoid(2). Gradient is x*(p-1)*p*(1-p).", solution: "p is about 0.8808. Loss is about 0.0071. Gradient is about -0.0250. The fit is already good, so the update is small." },
      { prompt: "At w = -3 with x = 2 and target 1, why is the gradient tiny while the loss is large?", hint: "Check p*(1-p) when p is near 0.0025.", solution: "Loss is about 0.4975, yet p*(1-p) is about 0.0025, so the gradient magnitude is only about 0.0049. Saturation hides a large error from squared loss." },
      { prompt: "With binary cross-entropy instead of half-squared loss, what is dL/dw at w = 0, x = 2, y = 1?", hint: "The logit derivative simplifies to p - y.", solution: "dL/dw = (p - y)*x = (0.5 - 1)*2 = -1. The sigmoid slope factor cancels under cross-entropy." },
      { prompt: "x = 2, target 0, w = 0, half-squared loss. What is dL/dw?", hint: "p = 0.5 here. Gradient is x*(p-y)*p*(1-p).", solution: "2 * 0.5 * 0.25 = 0.25. The positive gradient pushes w down on a descent step, away from the unwanted positive score." },
    ],
    questions: [
      { prompt: "A large step against the gradient raised the loss in a check. What went wrong?", hint: "Gradient direction is local. Step size decides whether the linear picture holds.", solution: "The step overshot the region where the tangent approximates the loss. Direction was right and length was wrong, so a smaller step along the same direction reduces the loss." },
      { prompt: "Why does multiplying local slopes give the full derivative?", hint: "Each inner change propagates through the next function.", solution: "The chain rule composes rates of change. A weight change moves the score, the score moves p, and p moves the loss, so the total rate is the product." },
    ],
  },
  optimization: {
    scratchTitle: "Gradient descent stability on a quadratic",
    scratchIntro: "For L(x) = 2x^2 each step multiplies x by (1 - 4a). Running the loop shows convergence, alternation without progress, and divergence as a grows.",
    scratchSteps: ["Start x at 1 and apply x = x - a*4x six times.", "Print the final position and loss for a = 0.25, 0.5 and 0.6.", "Read the multiplier magnitude from the pattern."],
    scratchPython: `for a in (0.25, 0.5, 0.6):
    x = 1.0
    for _ in range(6):
        x = x - a * 4 * x
    print(f"a {a} x {x:.4f} loss {2 * x * x:.4f}")`,
    scratchExpected: "a 0.25 x 0.0000 loss 0.0000\na 0.5 x 1.0000 loss 2.0000\na 0.6 x 7.5295 loss 113.3878",
    problems: [
      { prompt: "L(x) = 2x^2, x0 = 3, a = 0.3. Where is x after one step?", hint: "Slope is 4x, so x1 = 3 - 0.3*12.", solution: "x1 = -0.6. The multiplier is 1 - 1.2 = -0.2, and 3 * (-0.2) = -0.6." },
      { prompt: "For which positive rates does this quadratic converge?", hint: "Convergence needs |1 - 4a| below 1.", solution: "0 < a < 0.5. At a = 0.5 the magnitude is 1 and the point alternates forever. Above 0.5 it grows." },
      { prompt: "Two axes have curvatures 2 and 20 in L = x^2 + 10y^2. Which axis destabilises first as a rises?", hint: "Each axis multiplies by (1 - a*curvature).", solution: "The y-axis. It needs a below 0.1, while the x-axis allows a below 0.5. One shared rate must satisfy the tighter bound." },
      { prompt: "L(x) = 2x^2, x0 = 2, a = 0.25. Where is x after one step, and what is the loss?", hint: "Multiplier is 1 - 4a = 0 here.", solution: "x lands on 0 in one step, with loss 0. The multiplier 1 - 4a equals zero at a = 0.25, so one step lands exactly on the minimum." },
    ],
    questions: [
      { prompt: "After six steps x returns to 1 at a = 0.5. Did the method make progress?", hint: "Check the loss and the path, not only the endpoint.", solution: "No. The point alternates between 1 and -1 with loss 2 throughout. An even step count hides the sign flips when only the endpoint is reported." },
      { prompt: "Why does the fastest rate for one quadratic fail on a second axis with higher curvature?", hint: "Stability bounds depend on curvature.", solution: "Each curvature imposes its own bound a below 2/curvature. A rate tuned to the gentle axis exceeds the bound on the stiff axis and diverges there." },
    ],
  },
  "classical-ml-workspace": {
    scratchTitle: "k-nearest neighbours from distance loops",
    scratchIntro: "Rank training points by squared distance to the query, take the first k labels, and vote. Squared distances order the same as distances and skip the square root.",
    scratchSteps: ["Compute squared distances from the query to every training point.", "Sort indices by distance and read the first k labels.", "Return the majority label and the blue vote share."],
    scratchPython: `train = [(0.0, 0), (1.4, 1), (1.5, 1), (2.0, 0), (2.4, 0)]
query = 0.2
order = sorted(train, key=lambda t: (t[0] - query) ** 2)
labels = [lab for _, lab in order[:3]]
print(f"labels {labels} blue_share {labels.count(0) / 3:.4f}")`,
    scratchExpected: "labels [0, 1, 1] blue_share 0.3333",
    problems: [
      { prompt: "Ordered labels are B R R B B R R R B. What class does k = 7 predict, and with what vote share?", hint: "Count blue among the first seven labels.", solution: "Red wins 4 to 3. Blue share is 3/7, about 42.86 percent." },
      { prompt: "Feature one ranges 0 to 1000 and feature two ranges 0 to 1. Why does raw kNN mostly ignore feature two?", hint: "Compare squared differences in each feature.", solution: "Differences in feature one dominate the distance sum by orders of magnitude. Neighbours are chosen almost entirely by feature one unless features are scaled." },
      { prompt: "k = 1 fits every training point from a noisy set. What risk follows on held-out data?", hint: "Each query copies its single nearest label, noise included.", solution: "Held-out error rises because label noise becomes the prediction. Larger odd k averages noise away at the cost of blurrier boundaries." },
      { prompt: "Ordered labels are B R R B B R R R B. What does k = 9 predict, and with what blue share?", hint: "Count all nine labels.", solution: "Red wins 5 to 4. Blue share is 4/9, about 44.44 percent. Including every neighbour settles the vote the other way from k = 5." },
    ],
    questions: [
      { prompt: "Vote share at k = 5 is 60 percent blue. Is that a calibrated probability?", hint: "Neighbours are a selected local sample, not drawn cases.", solution: "No. It counts labels among nearby training points. Calibration needs held-out frequencies for points with that vote share, which usually differ." },
      { prompt: "Why use odd k for binary voting here?", hint: "Count the possible ties at even k.", solution: "Odd k cannot split evenly between two classes, so a strict majority always exists. Even k can tie and needs a tie rule." },
    ],
  },
  "logistic-regression": {
    scratchTitle: "Logistic regression by gradient descent",
    scratchIntro: "One feature, a balanced toy set, full-batch gradient descent on cross-entropy. Weights start at zero, so the first steps are data-driven only.",
    scratchSteps: ["Standardise nothing here: the toy feature already sits near unit scale.", "Loop 200 full-batch steps with rate 0.5, updating w and b from mean gradients.", "Print final weights and training accuracy at threshold 0.5."],
    scratchPython: `import numpy as np
X = np.array([[-1.5], [-0.5], [0.5], [1.5]])
y = np.array([0., 0., 1., 1.])
w = np.zeros(1)
b = 0.0
for _ in range(200):
    p = 1 / (1 + np.exp(-(X @ w + b)))
    w -= 0.5 * (X.T @ (p - y)) / len(y)
    b -= 0.5 * (p - y).mean()
pred = (1 / (1 + np.exp(-(X @ w + b))) >= 0.5).astype(float)
print(f"w {w[0]:.2f} b {b:.2f} acc {(pred == y).mean():.2f}")`,
    scratchExpected: "w 5.22 b 0.00 acc 1.00",
    problems: [
      { prompt: "Scores are 0.12, 0.35, 0.44, 0.55, 0.72, 0.91 with labels 0, 1, 0, 0, 1, 1. Count false alarms and misses at threshold 0.35.", hint: "Flag everything at or above 0.35.", solution: "False alarms: 2 (the 0.44 and 0.55 negatives). Misses: 0. Total errors 2, both false alarms." },
      { prompt: "A miss costs 10 times a false alarm. Which threshold wins on the six cases: 0.35 or 0.60?", hint: "Cost at 0.35 has 2 false alarms. Cost at 0.60 has misses to count.", solution: "At 0.35 cost is 2. At 0.60 cost is 10 (one miss, the 0.35 positive) plus 0 false alarms. Threshold 0.35 wins under this cost ratio." },
      { prompt: "Logit z = 2. What probability does the logistic model assign?", hint: "p = 1/(1 + exp(-z)).", solution: "p = 1/(1 + exp(-2)) is about 0.8808." },
      { prompt: "On the six lesson cases at threshold 0.5, how many false alarms and misses occur?", hint: "Flag scores at or above 0.5: 0.55, 0.72 and 0.91.", solution: "One false alarm (0.55) and one miss (0.35). Moving the cutoff to 0.60 removes the false alarm and keeps both misses at one each in cost terms." },
    ],
    questions: [
      { prompt: "Raising the threshold changed every prediction but no scores. Why keep the fitted model fixed while judging the rule?", hint: "Thresholding is a decision policy applied after fitting.", solution: "Scores come from fitted weights. The cutoff only converts scores to actions, so tuning it on validation data changes decisions without retraining. Costs on validation data should choose it." },
      { prompt: "Why does repeated threshold tuning on the test set corrupt the final estimate?", hint: "Test data starts to influence choices.", solution: "Each selection adapts to test noise, so the reported score flatters the chosen rule. The test set becomes part of training and held-out meaning is lost." },
    ],
  },
  "pipeline-engineering": {
    scratchTitle: "Split first, then fit the scaler",
    scratchIntro: "Fit the centre on training rows only, store it, and apply the stored value to later rows. The scaler never sees held-out data.",
    scratchSteps: ["Split rows before any fitting.", "Fit mean and standard deviation on the training part.", "Transform new values with the stored statistics."],
    scratchPython: `train = [1.0, 2.0, 3.0]
mu = sum(train) / len(train)
new = 10.0
print(f"mu {mu:.1f} centred_new {new - mu:.1f}")`,
    scratchExpected: "mu 2.0 centred_new 8.0",
    problems: [
      { prompt: "Training values are 2, 4 and 9. Centre a new value of 20 with the training mean.", hint: "Mean is (2+4+9)/3 = 5.", solution: "20 - 5 = 15. The stored mean from training applies unchanged to the new row." },
      { prompt: "Training column is 1, 2, 3 and a future value v = 22 leaks into the fit. What centre does the first training row get?", hint: "Leaked mean is (6 + 22)/4 = 7.", solution: "First row becomes 1 - 7 = -6, instead of -1 with the correct centre 2. Future data moved past training values." },
      { prompt: "In 5-fold cross-validation, which rows may fit the imputer in fold 3?", hint: "Only the training folds of that split.", solution: "The four folds used for training in fold 3. The held-out fold must stay untouched by imputer fitting, or its values leak into training." },
      { prompt: "Training values are 10 and 20. Centre both with their mean.", hint: "Mean is 15.", solution: "Values become -5 and 5. Centring preserves their gap of 10 while moving the midpoint to zero." },
    ],
    questions: [
      { prompt: "Leakage changed the centre but the test score barely moved. Is the pipeline then sound?", hint: "Method and outcome are separate judgements.", solution: "No. The score can coincide by luck while the protocol still lets held-out information shape training. Soundness concerns what data influenced fitting, not whether the metric happened to notice." },
      { prompt: "Why must the scaler be refit inside each cross-validation fold?", hint: "Each fold defines a new training set.", solution: "Fitting once on all rows puts every fold's held-out values into the statistics. Refitting per fold keeps each evaluation honest about an unseen fold." },
    ],
  },
  forecasting: {
    scratchTitle: "Naive and drift forecasts with MAE",
    scratchIntro: "Repeat the last value against extending the recent trend, score both over three horizons, and watch the winner flip with the future slope.",
    scratchSteps: ["Build forecasts (10, 10, 10) and (11, 12, 13).", "Form actuals from a future slope d.", "Average absolute errors for each method."],
    scratchPython: `actual = [10.5, 11.0, 11.5]
naive = [10.0, 10.0, 10.0]
drift = [11.0, 12.0, 13.0]
def mae(f):
    return sum(abs(a - b) for a, b in zip(actual, f)) / 3
print(f"naive_mae {mae(naive):.2f} drift_mae {mae(drift):.2f}")`,
    scratchExpected: "naive_mae 1.00 drift_mae 1.00",
    problems: [
      { prompt: "Actuals are 11, 9, 14. What MAE does the constant forecast 10 achieve?", hint: "Absolute errors are 1, 1 and 4.", solution: "MAE is 6/3 = 2. Averaging before taking absolute values would wrongly cancel the errors." },
      { prompt: "Series ends at 50 rising 2 per step. Future slope is -1. Which wins over horizons 1 to 3 at slope -1: naive 50 or drift +2?", hint: "Actuals are 49, 48, 47. Drift predicts 52, 54, 56.", solution: "Naive MAE is (1+2+3)/3 = 2. Drift MAE is (3+6+9)/3 = 6. Repeating the last value wins when the trend reverses." },
      { prompt: "At what future slope d do naive and drift tie in the lesson setup (last value 10, past slope 1)?", hint: "Errors are 2|d| and 2|d-1|.", solution: "d = 0.5. Both MAEs equal 1 there, since the future sits halfway between the two forecasts at every horizon." },
      { prompt: "Future slope is d = 2 in the lesson setup. What MAE does each method get?", hint: "Naive error is 2|d|. Drift error is 2|d-1|.", solution: "Naive MAE is 4 and drift MAE is 2. Overshooting the old trend still beats ignoring it when the future rises faster." },
    ],
    questions: [
      { prompt: "Why must forecasting validation hold out the final segment instead of random rows?", hint: "Later observations must not train earlier forecasts.", solution: "Random splits train on observations after the forecast origin, which leaks the future. Holding out a trailing segment preserves time order and matches deployment." },
      { prompt: "A trend model wins at horizon 1 and loses at horizon 6. What should the report say?", hint: "Rankings can depend on horizon.", solution: "Report the ordering per horizon instead of one winner. Different uses care about different horizons, and a single MAE averaged over horizons can hide the reversal." },
    ],
  },
  "neural-network": {
    scratchTitle: "Two-layer ReLU network, forward and back",
    scratchIntro: "One input, two hidden ReLU units with opposite weights and a shared bias, summed at the output. The backward pass shows which units learn on this input.",
    scratchSteps: ["Compute scores z1 = 1 + b and z2 = -1 + b at b = 0.", "Apply ReLU and sum for the output 1.", "Raise b to 1.5 and confirm both units activate for output 3."],
    scratchPython: `def relu(z):
    return max(0.0, z)

def output(b):
    return relu(1 + b) + relu(-1 + b)

print(f"b0 {output(0.0):.1f} b15 {output(1.5):.1f} active_at_15 {int(1 + 1.5 > 0) + int(-1 + 1.5 > 0)}")`,
    scratchExpected: "b0 1.0 b15 3.0 active_at_15 2",
    problems: [
      { prompt: "With output weights (1, -2) instead of (1, 1) and b = 2, what is the network output?", hint: "Activations at b = 2 are 3 and 1.", solution: "3 - 2*1 = 1. Readout weights change the output while hidden activity stays fixed." },
      { prompt: "For which bias range is exactly one hidden unit active in the lesson network?", hint: "Unit one needs b above -1. Unit two needs b above 1.", solution: "-1 < b <= 1 gives one active unit. At b = 0 only the first unit fires." },
      { prompt: "Input x = 3, weights +1 and -1, bias 0, readout sum. What is the output?", hint: "Scores are 3 and -3.", solution: "ReLU(3) + ReLU(-3) = 3 + 0 = 3." },
      { prompt: "Hidden bias is -2 with x = 1 in the lesson network. What is the output?", hint: "Scores are 1 + b and -1 + b.", solution: "0. Both scores, -1 and -3, fall below zero, so both ReLU units stay silent and the output is zero." },
    ],
    questions: [
      { prompt: "A unit is silent on one input. Does that prove the unit is dead?", hint: "Activity depends on the input batch.", solution: "No. ReLU units switch by input. A unit dead across a full batch and many steps is the real concern, since its gradient stays zero." },
      { prompt: "Why does the output slope in b double once both units activate?", hint: "Each active unit passes bias changes through with slope 1.", solution: "With one active unit, raising b raises the output at rate 1. With two active, both pass the change through, so the rate becomes 2." },
    ],
  },
  "computer-vision": {
    scratchTitle: "Zero-sum filter by direct convolution",
    scratchIntro: "Slide a 3 by 3 kernel with centre weight 4, edge weights -1 and corners 0 over a flat patch. Uniform brightness cancels by construction.",
    scratchSteps: ["Place the kernel on the patch centre.", "Multiply matching entries and sum.", "Repeat with a brighter centre to read the signed response."],
    scratchPython: `patch = [[64, 64, 64], [64, 48, 64], [64, 64, 64]]
kernel = [[0, -1, 0], [-1, 4, -1], [0, -1, 0]]
resp = sum(patch[i][j] * kernel[i][j] for i in range(3) for j in range(3))
print(f"response {resp}")`,
    scratchExpected: "response -64",
    problems: [
      { prompt: "Centre rises from 64 to 80 while neighbours stay at 64. What is the filter response?", hint: "Response is 4c - 256 for this patch family.", solution: "4*80 - 256 = 64. The centre now exceeds its neighbours by 16 each, times four edges." },
      { prompt: "All nine pixels are 200. What response does the filter give?", hint: "Kernel weights sum to zero.", solution: "Zero. Uniform brightness cancels: 4*200 - 4*200 = 0. The mean response would be 200 instead." },
      { prompt: "Centre is 255, neighbours 64. What raw response arises, and why might a display hide it?", hint: "Compute 4*255 - 256 first.", solution: "Raw response is 764, far above the 0 to 255 pixel range. Clipping to 255 before inspection would hide how strong the centre is." },
      { prompt: "Centre is 32 and all four neighbours are 64. What signed response results?", hint: "Response is 4c minus four times 64.", solution: "128 - 256 = -128. The centre sits below its surround, so the signed response goes negative." },
    ],
    questions: [
      { prompt: "Why does a zero-sum kernel ignore flat regions at every brightness?", hint: "Each pixel value multiplies weights that sum to zero.", solution: "For a constant patch the weighted sum factors as the constant times the weight sum, which is zero. Brightness alone produces no response." },
      { prompt: "Mean pooling on the same patch returns about 62.22 at centre 48. What does pooling preserve that the filter discards?", hint: "One summary keeps level, the other keeps local contrast.", solution: "Pooling keeps average brightness, including the flat component. The zero-sum filter removes that component and keeps only centre-versus-surround differences." },
    ],
  },
  "reinforcement-learning": {
    scratchTitle: "Value iteration on a two-state chain",
    scratchIntro: "State B ends the episode with value 0. State A can move to B for reward 1. Value iteration propagates that reward backwards at rate gamma.",
    scratchSteps: ["Set V(B) = 0 and start V(A) = 0.", "Update V(A) = 1 + gamma*V(B) repeatedly.", "Show V(A) settling at 1 when B stays terminal."],
    scratchPython: `gamma = 0.9
V = {"A": 0.0, "B": 0.0}
for _ in range(5):
    V["A"] = 1 + gamma * V["B"]
print(f"V_A {V['A']:.2f} gamma3_return {10 * gamma ** 3:.4f}")`,
    scratchExpected: "V_A 1.00 gamma3_return 7.2900",
    problems: [
      { prompt: "Reward 10 arrives after two steps at gamma 0.8. What is its present value?", hint: "Discount twice: 10 * 0.8^2.", solution: "6.4. Moving the reward one step earlier multiplies its value by 1/0.8 = 1.25 relative to arriving after three steps." },
      { prompt: "Immediate 4 against delayed 10 after three steps. Smallest hundredth of gamma where waiting wins?", hint: "Solve 10*gamma^3 > 4.", solution: "gamma = 0.74. At 0.73 the delayed return is about 3.89 and loses. At 0.74 it is about 4.05 and wins." },
      { prompt: "Rewards are 1 per step forever with gamma 0.5. What is the return?", hint: "Sum the geometric series 1 + 0.5 + 0.25 + ...", solution: "2. The series sums to 1/(1 - 0.5)." },
      { prompt: "Reward 8 arrives after one step at gamma 0.5. What is its present value?", hint: "Discount once: 8 * 0.5.", solution: "4. One step of delay halves the value at this discount rate." },
    ],
    questions: [
      { prompt: "Gamma equals 1 with rewards continuing forever. What breaks?", hint: "Undiscounted infinite sums can diverge.", solution: "The return can be infinite, so Bellman equations lose the contraction that guarantees a finite fixed point. Discounting or episodic termination restores finite values." },
      { prompt: "Why does value iteration stop changing V(B) in the scratch program?", hint: "B is terminal, so its value is defined as 0.", solution: "Terminal states have no future rewards by definition. Updates only propagate value into predecessors such as A." },
    ],
  },
  "generative-diffusion": {
    scratchTitle: "Forward diffusion sample from a constant schedule",
    scratchIntro: "With beta fixed at 0.1 the retained power after t steps is 0.9^t. One direct formula then gives the noisy coordinate, its mean and its spread.",
    scratchSteps: ["Compute retained power abar = 0.9^t.", "Form xt = sqrt(abar)*x0 + sqrt(1-abar)*eps.", "Report the signal-to-noise ratio abar/(1-abar)."],
    scratchPython: `import math
t = 2
abar = 0.9 ** t
x0, eps = 2.0, 0.5
xt = math.sqrt(abar) * x0 + math.sqrt(1 - abar) * eps
snr = abar / (1 - abar)
print(f"xt {xt:.4f} snr {snr:.4f}")`,
    scratchExpected: "xt 2.0179 snr 4.2632",
    problems: [
      { prompt: "Retained power is 0.25 and x0 is -4. What is the conditional mean of xt?", hint: "Mean is sqrt(0.25) * (-4). Noise has mean zero.", solution: "-2. The signal amplitude halves, while individual samples spread with standard deviation sqrt(0.75), about 0.8660." },
      { prompt: "At retained power 0.5, how do signal and noise multipliers compare?", hint: "Both square roots equal sqrt(0.5).", solution: "They are equal, about 0.7071 each. Signal-to-noise ratio is 1." },
      { prompt: "Retained power falls from 0.9 to 0.1. What happens to conditional mean and standard deviation for x0 = 3?", hint: "Mean is sqrt(a)*3 and spread is sqrt(1-a).", solution: "Mean falls from about 2.8460 to about 0.9487. Spread rises from about 0.3162 to about 0.9487." },
      { prompt: "Retained power is 0.36 and x0 is 5. What is the conditional mean?", hint: "Mean is sqrt(0.36) times x0.", solution: "0.6 * 5 = 3. The noise standard deviation at the same step is sqrt(0.64) = 0.8." },
    ],
    questions: [
      { prompt: "A late-timestep sample is mostly noise. Can the clean value be recovered from that sample alone?", hint: "Generation faces this exact problem without x0.", solution: "No, not uniquely. Many clean values could have produced similar noisy samples. A learned reverse model uses a prior over clean data to choose plausibly, which this analytic example does not." },
      { prompt: "Why does training sample a random t instead of stepping through every timestep?", hint: "The marginal formula jumps directly to any t.", solution: "q(xt|x0) is available in closed form at every t, so one random t gives a valid training case without simulating the whole chain." },
    ],
  },
  "flow-matching": {
    scratchTitle: "Euler integration of dx/dt = x",
    scratchIntro: "The velocity rule never changes. Only the step count moves, which isolates solver error from model error. Thirteen steps first land within 0.1 of e.",
    scratchSteps: ["Set step size h = 1/n and x = 1.", "Repeat x = x + h*x for n steps.", "Compare the endpoint with e for n = 1, 2 and 13."],
    scratchPython: `import math
for n in (1, 2, 13):
    x = 1.0
    h = 1.0 / n
    for _ in range(n):
        x = x + h * x
    print(f"n {n} x {x:.4f} err {math.e - x:.4f}")`,
    scratchExpected: "n 1 x 2.0000 err 0.7183\nn 2 x 2.2500 err 0.4683\nn 13 x 2.6206 err 0.0977",
    problems: [
      { prompt: "Start at 2 with velocity equal to position. Take two Euler steps of length 0.5. Where do you finish?", hint: "Step one adds h*x with x = 2. Then recompute velocity.", solution: "4.5. Step one reaches 3, step two adds 1.5. Reusing the first velocity would wrongly give 4." },
      { prompt: "Why do all Euler endpoints here undershoot e?", hint: "Velocity grows along the path, but each step freezes the starting speed.", solution: "Within each step the true speed rises while Euler holds the initial slower value, so every step falls short and the errors accumulate." },
      { prompt: "Doubling steps from 8 to 16 changes evaluations how, and error roughly how?", hint: "Error falls roughly like 1/n for this method.", solution: "Evaluations double from 8 to 16. Error roughly halves, from about 0.1696 to about 0.0871, since Euler error is first order." },
      { prompt: "One Euler step from x = 1 over a full second with velocity equal to position. Where do you land, and what is the error?", hint: "Endpoint is 1 + 1*1 = 2. True endpoint is e.", solution: "You land at 2 with error about 0.7183. The single frozen velocity misses all the growth inside the step." },
    ],
    questions: [
      { prompt: "The velocity field is exact yet the endpoint is wrong. Which error is present?", hint: "Solver error comes from discretisation alone.", solution: "Numerical integration error. Finer steps shrink it without touching the field. Model error would remain even with perfect integration." },
      { prompt: "Why does the midpoint rule beat Euler on a curved field at the same step count?", hint: "It samples velocity partway through each step.", solution: "Midpoint evaluates the field near the step centre, cancelling the first-order error term. Euler uses only the step start, where the frozen velocity is stalest." },
    ],
  },
  "tokenizer-position": {
    scratchTitle: "Byte-pair merges applied left to right",
    scratchIntro: "Start from single bytes. Each learned merge scans the token list and joins non-overlapping occurrences of the chosen pair.",
    scratchSteps: ["Represent the input as a list of byte tokens.", "For each merge rule, scan left to right joining matching adjacent pairs.", "Print the token count and the tokens after two rules."],
    scratchPython: `tokens = list("ababa")
for pair in [("a", "b"), ("ab", "a")]:
    out = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            out.append(pair[0] + pair[1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    tokens = out
print(f"count {len(tokens)} tokens {tokens}")`,
    scratchExpected: "count 2 tokens ['ab', 'aba']",
    problems: [
      { prompt: "Tokenise abab with only the ab merge rule. How many tokens remain?", hint: "Both pairs merge without overlap.", solution: "Two tokens: [ab, ab]." },
      { prompt: "Tokenise ababa with only the ab rule. What remains?", hint: "The final a has no partner.", solution: "Three tokens: [ab, ab, a]. The unpaired byte stays as its own token." },
      { prompt: "Offsets for [ab, ab, a] tokenising ababa: what byte span does the last token cover?", hint: "Spans are half-open ranges over bytes.", solution: "Bytes [4, 5). The first two tokens cover [0, 2) and [2, 4). Spans let offsets point back into the original text." },
      { prompt: "Tokenise baab using only the ab merge rule. How many tokens remain?", hint: "Scan left to right for adjacent a then b.", solution: "Three tokens: [b, a, ab]. Only the middle a joins the final b. The leading b and the first a stay single because neither starts an ab pair." },
    ],
    questions: [
      { prompt: "Why must merges be applied in learned order instead of most-frequent-first each round?", hint: "Training order defines the vocabulary the model expects.", solution: "Inference must replay the exact merge sequence used to build the vocabulary. Reordering can create tokens that training never produced and miss tokens it did." },
      { prompt: "Two tokenizers split the same sentence differently. Why can their models not share token IDs directly?", hint: "IDs index different merge histories.", solution: "Each ID names a specific byte sequence under its own merge order. The same integer can denote different text, so IDs transfer only with the tokenizer that defined them." },
    ],
  },
  "transformer-microscope": {
    scratchTitle: "Scaled dot-product attention in NumPy",
    scratchIntro: "One query against two keys with scale 1/sqrt(d). Softmax weights the two values, and masking the second key hands all weight to the first.",
    scratchSteps: ["Form scores from query-key dot products. The scale is 1 here because the toy key width gives sqrt(d) = 1 after the chosen unit vectors.", "Apply stable softmax over the two scores.", "Mix the values and note that masking the second key would hand all weight to the first."],
    scratchPython: `import numpy as np
q = np.array([1., 0.])
keys = np.array([[1., 0.], [0., 1.]])
values = np.array([2., 8.])
scores = keys @ q
w = np.exp(scores - scores.max())
w = w / w.sum()
print(f"weights {w[0]:.4f} {w[1]:.4f} mixed {(w @ values):.4f}")`,
    scratchExpected: "weights 0.7311 0.2689 mixed 3.6136",
    problems: [
      { prompt: "Scores are (0, 0) with the second position masked and values (3, 9). What is the mixed value?", hint: "Masking happens before softmax.", solution: "3. The permitted position takes weight 1. The masked value 9 contributes nothing." },
      { prompt: "Scores are (2, 0) over values (10, 20) with no mask. Compute the weights and mixed value.", hint: "Softmax of (2, 0) is about (0.8808, 0.1192).", solution: "Mixed value is about 0.8808*10 + 0.1192*20 = 11.1920." },
      { prompt: "Why divide scores by sqrt(d_k) before softmax?", hint: "Dot products grow with dimension when components are unit-size.", solution: "Without scaling, large d pushes scores apart and softmax saturates toward one-hot weights with tiny gradients. Dividing by sqrt(d_k) keeps score spread roughly constant as width grows." },
      { prompt: "Scores are (0, 0) over values (5, 7) with no mask. What is the mixed value?", hint: "Equal scores give equal weights.", solution: "6. Each value takes weight one half, so the mixture is (5 + 7)/2 = 6." },
    ],
    questions: [
      { prompt: "A token receives the largest attention weight in its row. Does that prove it caused the output?", hint: "Weights mix values inside one layer.", solution: "No. Later layers transform the mixture, and value vectors carry the content. Weight size shows mixing proportion here, not a causal explanation of the final answer." },
      { prompt: "Adding a constant to every score in a row leaves weights unchanged. Why?", hint: "The same exponential factor cancels top and bottom.", solution: "exp(s+c) factors as exp(c)*exp(s) in every term. The common factor divides out in normalisation, which stable softmax exploits by subtracting the row maximum." },
    ],
  },
  "text-generation": {
    scratchTitle: "Temperature reshapes the sampling distribution",
    scratchIntro: "Logits (0, -1, -2) at chosen temperatures. Lower temperature sharpens toward the top token, higher temperature flattens toward uniform.",
    scratchSteps: ["Divide logits by temperature T.", "Apply softmax with the max subtracted for stability.", "Report the top-token share and entropy at T = 0.5, 1 and 2."],
    scratchPython: `import math
logits = [0., -1., -2.]
for T in (0.5, 1.0, 2.0):
    scaled = [z / T for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    total = sum(exps)
    probs = [e / total for e in exps]
    ent = -sum(p * math.log2(p) for p in probs)
    print(f"T {T} top {probs[0] * 100:.1f} entropy {ent:.4f}")`,
    scratchExpected: "T 0.5 top 86.7 entropy 0.6363\nT 1.0 top 66.5 entropy 1.2009\nT 2.0 top 50.6 entropy 1.4718",
    problems: [
      { prompt: "Two logits are both 4. At temperature 0.2, what share goes to the first token?", hint: "Equal logits stay equal after scaling.", solution: "50 percent. Temperature cannot break an exact tie." },
      { prompt: "Logits (0, -1, -2) at T = 1. What percentage goes to the top token?", hint: "Exponentials are 1, 0.3679 and 0.1353.", solution: "About 66.52 percent, from 1 / 1.5032." },
      { prompt: "As T approaches 0 with a unique top logit, what distribution results?", hint: "Scaled gaps grow without bound.", solution: "Greedy selection. The top token takes probability approaching 1 and entropy approaches 0." },
      { prompt: "Logits are (2, 0) at temperature 2. What share goes to the top token?", hint: "Scaled logits are (1, 0). Exponentials are e and 1.", solution: "e/(e+1), about 73.11 percent. Temperature 2 flattens the same gap that at temperature 1 would give about 88.08 percent." },
    ],
    questions: [
      { prompt: "Temperature changes sampling spread. Does it change the ranking of tokens?", hint: "Dividing by a positive T preserves order.", solution: "No. Positive scaling keeps logit order fixed. Only the probabilities assigned to each rank change, which alters how often lower ranks get picked." },
      { prompt: "Why subtract the maximum scaled logit before exponentiating?", hint: "The softmax ratio is unchanged by a common shift.", solution: "Exponentials stay at most 1, so overflow is impossible even for huge logits. Normalisation restores the same probabilities." },
    ],
  },
  "inference-efficiency": {
    scratchTitle: "KV-cache bytes from tensor dimensions",
    scratchIntro: "Each token stores one key and one value per layer and head. Bytes per token follow from layers, heads, head width and element size, then scale with sequence length.",
    scratchSteps: ["Compute elements per token: 2 * layers * heads * head_dim.", "Multiply by bytes per element and by token count.", "Report MiB and GiB for 4096 tokens."],
    scratchPython: `layers, heads, dim, byts = 32, 32, 128, 2
per_token = 2 * layers * heads * dim * byts
total = per_token * 4096
print(f"per_token_bytes {per_token} total_mib {total / 1024 ** 2:.1f}")`,
    scratchExpected: "per_token_bytes 524288 total_mib 2048.0",
    problems: [
      { prompt: "At 2048 tokens with this model shape, how many MiB does one sequence need?", hint: "Per-token bytes are 524288, which is 0.5 MiB.", solution: "1024 MiB. Four independent sequences at 2048 tokens need 4096 MiB in total before overhead." },
      { prompt: "Grouped-query attention cuts KV heads from 32 to 8. What happens to cache bytes?", hint: "Bytes scale linearly with KV head count.", solution: "Cache falls to one quarter. The 4096-token example drops from 2048 MiB to 512 MiB." },
      { prompt: "Context doubles from 2048 to 4096 tokens. What happens to cache size?", hint: "Bytes are linear in token count.", solution: "Cache doubles. Attention compute still grows quadratically with length, which the cache count alone does not show." },
      { prompt: "Per-token cache is 0.5 MiB for this shape. How much do 8192 tokens need for one sequence?", hint: "Multiply 0.5 MiB by 8192.", solution: "4096 MiB, or 4 GiB, for one sequence. Batching several such sequences multiplies the total before any overhead." },
    ],
    questions: [
      { prompt: "Why does cache memory grow during generation while weights stay fixed?", hint: "Every new token appends a key and value per layer.", solution: "Autoregressive decoding reuses past keys and values instead of recomputing them. Each step adds one token of cache, so memory grows linearly with generated length." },
      { prompt: "Two models report the same context length. Why can cache needs differ fourfold?", hint: "Layers, KV heads, head width and precision all enter the product.", solution: "Cache bytes multiply all four factors. Different architectures at the same context length can easily differ by 4 times or more." },
    ],
  },
  retrieval: {
    scratchTitle: "Term-count cosine ranking from scratch",
    scratchIntro: "Count query terms in each document, build count vectors over the query vocabulary, and rank by cosine. Duplicates inflate counts without adding new terms.",
    scratchSteps: ["Fix the vocabulary from the query terms.", "Build count vectors for query and documents.", "Rank documents by cosine and print the order with scores."],
    scratchPython: `import math
vocab = ["cat", "mat"]
query = [1.0, 1.0]
docs = {"short": [1.0, 1.0], "long": [3.0, 3.0], "partial": [1.0, 0.0]}
def cos(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)
ranked = sorted(docs.items(), key=lambda kv: -cos(query, kv[1]))
print(" ".join(name for name, _ in ranked))`,
    scratchExpected: "long short partial",
    problems: [
      { prompt: "Three relevant passages sit at ranks 1, 4 and 7. What are recall and precision at k = 4?", hint: "Hits by rank 4 number 2 of 3 relevant.", solution: "Recall is 2/3, about 66.67 percent. Precision is 2/4 = 50 percent. The denominators differ." },
      { prompt: "Relevant passages move to ranks 1, 2 and 3. What is precision at 5, and why is recall already complete?", hint: "All three relevant items appear within the top five.", solution: "Precision at 5 is 3/5 = 60 percent. Recall is 100 percent because every relevant passage has been retrieved by rank 3." },
      { prompt: "A relevant passage sits at rank 100 in a 1000-document corpus. What k guarantees recall 1 here?", hint: "Recall reaches 1 only past the last relevant rank.", solution: "k must reach 100. Smaller k values miss that passage entirely, however good precision looks at small k." },
      { prompt: "Relevant passages sit at ranks 1, 4 and 7. What are recall and precision at k = 7?", hint: "All three relevant passages appear by rank 7.", solution: "Recall is 100 percent. Precision is 3/7, about 42.86 percent. Reaching full recall still leaves most returned slots irrelevant." },
    ],
    questions: [
      { prompt: "Why can precision fall while recall rises as k grows?", hint: "Denominators move differently.", solution: "Recall divides hits by the fixed relevant total, so it never falls. Precision divides hits by k, so each extra miss dilutes it even when hits still arrive." },
      { prompt: "The scratch ranking ties short and long documents. What breaks the tie in a real system?", hint: "Count vectors here ignore term rarity and document length details.", solution: "Inverse document frequency weights rare terms higher, and length normalisation handles long documents. Pure counts cannot tell (1, 1) from (3, 3) by cosine." },
    ],
  },
  "agent-workflow": {
    scratchTitle: "Threshold policy with abstention",
    scratchIntro: "Two supported answers score 90 and 70. Two unsupported answers score 60 and 30. One threshold decides answer versus abstain for each score.",
    scratchSteps: ["Label each fixture score as supported or unsupported.", "For a threshold t, answer when score >= t and abstain otherwise.", "Count correct outcomes across all four cases."],
    scratchPython: `cases = [(90, True), (70, True), (60, False), (30, False)]
for t in (50, 65, 80):
    correct = sum(1 for s, ok in cases if (s >= t) == ok)
    print(f"t {t} correct {correct}")`,
    scratchExpected: "t 50 correct 3\nt 65 correct 4\nt 80 correct 3",
    problems: [
      { prompt: "Valid request scores 60 and unsupported scores 70. How many single thresholds accept the first and reject the second?", hint: "Acceptance is monotone in score.", solution: "Zero. Any threshold accepting 60 also accepts 70. The ranking needs another signal, not a better cutoff." },
      { prompt: "At threshold 65 in the fixture, which cases answer and which abstain?", hint: "Answer when score is at least 65.", solution: "Scores 90 and 70 answer. Scores 60 and 30 abstain. All four outcomes are correct." },
      { prompt: "Threshold drops to 50. Which case flips, and what kind of error appears?", hint: "The unsupported 60 now passes.", solution: "The unsupported case at 60 starts answering. That is a false acceptance: the system speaks where it should have abstained." },
      { prompt: "Threshold rises to 80 in the fixture. Which supported case now abstains?", hint: "Supported scores are 90 and 70.", solution: "The supported case at 70. Correct outcomes fall from 4 to 3, trading a false acceptance risk for a missed answer." },
    ],
    questions: [
      { prompt: "Why keep an abstention outcome separate from a wrong answer in evaluation?", hint: "Silence on unsupported questions differs from a confident error.", solution: "Abstaining avoids presenting unsupported content as fact. Counting abstentions as plain errors hides whether failures were cautious or misleading." },
      { prompt: "A threshold separates the fixture perfectly. Does that certify the matcher?", hint: "Four cases cannot pin down a score distribution.", solution: "No. New scores between 60 and 70 would test the boundary, and overlapping scores would break separation entirely. The fixture shows the policy arithmetic only." },
    ],
  },
  "agent-guardrails": {
    scratchTitle: "Allowlist and validation gates in code",
    scratchIntro: "A request executes only when its arguments validate, its tool is allowlisted, and consent rules pass. Read-only or approved writes proceed. The rest wait or stop.",
    scratchSteps: ["Encode the five request variants with their properties.", "Require valid arguments and an allowlisted tool for any progress.", "Execute reads immediately and writes only with approval."],
    scratchPython: `def decide(variant):
    valid = variant != 0
    allowed = variant != 1
    read = variant == 2
    approved = variant == 4
    if not (valid and allowed):
        return "blocked"
    if read or approved:
        return "execute"
    return "pending"

for v in range(5):
    print(f"variant {v} {decide(v)}")`,
    scratchExpected: "variant 0 blocked\nvariant 1 blocked\nvariant 2 execute\nvariant 3 pending\nvariant 4 execute",
    problems: [
      { prompt: "Three approved writes arrive: one unlisted tool, one invalid arguments, one passing both checks. How many execute?", hint: "Approval satisfies only the consent condition.", solution: "One. Missing permission or invalid input blocks execution regardless of consent." },
      { prompt: "Variant 3 waits for consent. What single change lets it execute without weakening the other gates?", hint: "Variant 3 is valid and allowlisted already.", solution: "Record approval for that write. Validation and allowlist already pass, so consent is the only missing condition." },
      { prompt: "A read variant arrives with invalid arguments. Execute, pending or blocked?", hint: "Validity is checked before the read shortcut.", solution: "Blocked. Read-only access skips the approval gate, not the validation gate." },
      { prompt: "Among variants 2 and 3, which executes immediately and which waits?", hint: "Variant 2 is read-only. Variant 3 is a write without approval.", solution: "Variant 2 executes at once. Variant 3 stays pending until consent arrives, since both pass validation and the allowlist." },
    ],
    questions: [
      { prompt: "Why keep pending distinct from blocked in the trace?", hint: "Pending cases can proceed after consent. Blocked cases cannot.", solution: "The outcomes need different handling. Pending waits for a human decision, while blocked needs the request fixed or refused. Merging them hides which recovery applies." },
      { prompt: "Consent is granted by the same agent that issued the request. What is lost?", hint: "Approval must come from a party with authority over the action.", solution: "The independent check disappears. Self-approval turns the gate into a formality, so traces should record who granted consent." },
    ],
  },
  "agent-evaluation": {
    scratchTitle: "Coverage and pass rate with unfinished cases",
    scratchIntro: "Four scheduled cases: pass, pass, fail, pass. Coverage counts finished cases over scheduled ones. Pass rate counts passes over finished ones only.",
    scratchSteps: ["Mark each case passed, failed or unfinished.", "Coverage is finished divided by scheduled.", "Pass rate is passed divided by finished, undefined when none finish."],
    scratchPython: `cases = ["pass", "pass", "fail", "pass"]
for done in range(5):
    seen = cases[:done]
    finished = len(seen)
    passed = seen.count("pass")
    rate = f"{100 * passed / finished:.1f}" if finished else "undefined"
    print(f"done {done} coverage {done * 25} pass_rate {rate}")`,
    scratchExpected: "done 0 coverage 0 pass_rate undefined\ndone 1 coverage 25 pass_rate 100.0\ndone 2 coverage 50 pass_rate 100.0\ndone 3 coverage 75 pass_rate 66.7\ndone 4 coverage 100 pass_rate 75.0",
    problems: [
      { prompt: "Ten cases scheduled: 6 pass, 2 fail, 2 never finish. What are coverage and pass rate?", hint: "Finished cases number 8. Coverage divides by 10, pass rate by 8.", solution: "Coverage is 80 percent. Pass rate among finished cases is 6/8 = 75 percent." },
      { prompt: "A suite reports 100 percent pass rate with coverage 25 percent. How should it read?", hint: "One finished case passed. Three never ran.", solution: "One of one finished cases passed, with three scheduled cases missing. The headline hides that most of the suite produced no evidence." },
      { prompt: "After revealing 3 of the 4 lesson cases, what coverage and pass rate show?", hint: "Revealed cases are pass, pass, fail.", solution: "Coverage 75 percent. Pass rate 2/3, about 66.67 percent." },
      { prompt: "All 4 lesson cases finish: pass, pass, fail, pass. What coverage and pass rate result?", hint: "Finished cases cover the whole suite. Passes number 3 of 4.", solution: "Coverage 100 percent and pass rate 75 percent. Full coverage with a lower pass rate carries more evidence than a perfect score on a quarter of the suite." },
    ],
    questions: [
      { prompt: "Why define pass rate over finished cases instead of scheduled ones?", hint: "Unfinished cases carry no pass or fail evidence.", solution: "Mixing them in would punish harness failures as model failures. Separate coverage and pass rate keep missing observations visible beside performance." },
      { prompt: "Zero cases have finished. Why must pass rate stay undefined instead of 0 percent?", hint: "0/0 carries no information about quality.", solution: "Reporting 0 percent would claim total failure with no evidence. Undefined correctly signals that nothing was measured yet." },
    ],
  },
};
