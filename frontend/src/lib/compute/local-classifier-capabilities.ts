/** Frontend source of truth for models available through fixed local ML commands.
 * Worker and Hono boundaries intentionally repeat validation independently.
 */
export interface LocalClassifierParameterRule {
  defaultValue: number;
  minimum: number;
  maximum: number;
  integer?: boolean;
  minimumExclusive?: boolean;
  errorMessage?: string;
}

const CLASSIFICATION_ENSEMBLE = { parameters: { n_estimators: { defaultValue: 100, minimum: 1, maximum: 100, integer: true } } } as const;

const LOCAL_CLASSIFIER_CAPABILITIES = {
  "logistic-regression": { parameters: { C: { defaultValue: 1, minimum: 0, maximum: 10_000, minimumExclusive: true } }, autopsy: true },
  "gaussian-nb": { parameters: { var_smoothing: { defaultValue: 1e-9, minimum: 0, maximum: 1 } }, autopsy: true },
  "decision-tree": { parameters: { max_depth: { defaultValue: 5, minimum: 1, maximum: 20, integer: true } }, autopsy: true },
  knn: { parameters: { n_neighbors: { defaultValue: 5, minimum: 1, maximum: 30, integer: true } }, autopsy: true },
  "random-forest": { parameters: { n_estimators: { ...CLASSIFICATION_ENSEMBLE.parameters.n_estimators, errorMessage: "Local Random Forest supports between 1 and 100 trees." } }, autopsy: true },
  "rbf-svm": { parameters: { C: { defaultValue: 1, minimum: 0, maximum: 100, minimumExclusive: true } }, autopsy: true },
  "linear-svm": { parameters: { C: { defaultValue: 1, minimum: 0, maximum: 100, minimumExclusive: true } }, autopsy: true },
  "poly-svm": { parameters: {
    C: { defaultValue: 1, minimum: 0, maximum: 100, minimumExclusive: true },
    degree: { defaultValue: 3, minimum: 2, maximum: 5, integer: true },
  }, autopsy: true },
  "extra-trees": { parameters: CLASSIFICATION_ENSEMBLE.parameters, autopsy: true },
  adaboost: { parameters: { n_estimators: { defaultValue: 50, minimum: 1, maximum: 100, integer: true } }, autopsy: true },
  "gradient-boosting": { parameters: CLASSIFICATION_ENSEMBLE.parameters, autopsy: true },
  qda: { parameters: { reg_param: { defaultValue: 0.01, minimum: 0, maximum: 1 } }, autopsy: true },
  "gp-classifier": { parameters: { length_scale: { defaultValue: 1, minimum: 0.1, maximum: 10 } }, autopsy: false },
  perceptron: { parameters: { alpha: { defaultValue: 0.0001, minimum: 0.0001, maximum: 1 } }, autopsy: true },
  mlp: { parameters: { hidden_layer_sizes: { defaultValue: 100, minimum: 1, maximum: 100, integer: true } }, autopsy: false },
} as const;

export type LocalClassifierAlgorithm = keyof typeof LOCAL_CLASSIFIER_CAPABILITIES;
export type LocalAutopsyClassifier = {
  [Algorithm in LocalClassifierAlgorithm]: typeof LOCAL_CLASSIFIER_CAPABILITIES[Algorithm]["autopsy"] extends true ? Algorithm : never
}[LocalClassifierAlgorithm];

/** Classifiers whose shared implementation is supported by the bounded local race path. */
export type LocalAlgorithmRaceClassifier = LocalAutopsyClassifier | "mlp";

export const LOCAL_CLASSIFIER_ALGORITHMS = Object.freeze(
  Object.keys(LOCAL_CLASSIFIER_CAPABILITIES) as LocalClassifierAlgorithm[],
);
export const LOCAL_AUTOPSY_CLASSIFIERS = Object.freeze(
  LOCAL_CLASSIFIER_ALGORITHMS.filter((algorithm) => LOCAL_CLASSIFIER_CAPABILITIES[algorithm].autopsy),
) as readonly LocalAutopsyClassifier[];

/** Registered held-out Autopsy fits that standardize inside the training-fold pipeline. */
export const LOCAL_AUTOPSY_STANDARDIZED_CLASSIFIERS = Object.freeze([
  "logistic-regression", "knn", "linear-svm", "rbf-svm", "poly-svm", "perceptron",
] as const satisfies readonly LocalAutopsyClassifier[]);

export function localAutopsyUsesStandardScaling(algorithm: string): boolean {
  return LOCAL_AUTOPSY_STANDARDIZED_CLASSIFIERS.includes(algorithm as typeof LOCAL_AUTOPSY_STANDARDIZED_CLASSIFIERS[number]);
}

export function isLocalClassifierAlgorithm(algorithm: string): algorithm is LocalClassifierAlgorithm {
  return Object.prototype.hasOwnProperty.call(LOCAL_CLASSIFIER_CAPABILITIES, algorithm);
}

export function localClassifierParameterKeys(algorithm: string): readonly string[] | null {
  return isLocalClassifierAlgorithm(algorithm) ? Object.keys(LOCAL_CLASSIFIER_CAPABILITIES[algorithm].parameters) : null;
}

/** Validate UI/guest parameters against the same ranges used to select a local classifier. */
export function localClassifierParameterError(
  algorithm: string,
  hyperparameters: Readonly<Record<string, number | undefined>>,
  options: { rowCount?: number; requireExplicit?: boolean } = {},
): string | null {
  if (!isLocalClassifierAlgorithm(algorithm)) return "This classifier has no shared local implementation yet.";
  if (!hyperparameters || Object.getPrototypeOf(hyperparameters) !== Object.prototype) return "Classifier parameters must be a plain object.";

  const rules = LOCAL_CLASSIFIER_CAPABILITIES[algorithm].parameters as Readonly<Record<string, LocalClassifierParameterRule>>;
  if (Object.keys(hyperparameters).some((key) => !Object.prototype.hasOwnProperty.call(rules, key))) return "The selected classifier has an unsupported parameter in this local request.";
  for (const [key, rule] of Object.entries(rules)) {
    const supplied = hyperparameters[key];
    if (supplied === undefined && options.requireExplicit) return `${key} is required in a saved local classifier run.`;
    const value = supplied ?? rule.defaultValue;
    if (!Number.isFinite(value)
      || (rule.minimumExclusive ? value <= rule.minimum : value < rule.minimum)
      || value > rule.maximum
      || (rule.integer && !Number.isInteger(value))) {
      return rule.errorMessage ?? `${key} must be ${rule.minimumExclusive ? "greater than" : "at least"} ${rule.minimum} and at most ${rule.maximum}${rule.integer ? " (integer)" : ""}.`;
    }
    if (algorithm === "knn" && options.rowCount !== undefined && value >= options.rowCount) {
      return "KNN neighbors must be lower than the available training rows.";
    }
  }
  return null;
}

export interface LocalClassifierBudget {
  rows: number;
  grid: number;
  classes: number;
}

const SUPPORT_VECTOR_CLASSIFIERS = new Set<LocalClassifierAlgorithm>(["rbf-svm", "linear-svm", "poly-svm"]);
const ENSEMBLE_CLASSIFIERS = new Set<LocalClassifierAlgorithm>(["random-forest", "extra-trees", "adaboost", "gradient-boosting"]);

/** Limits for bounded classifier visualization commands, before work-specific checks. */
export function localClassifierBudget(algorithm: string, datasetName: string): LocalClassifierBudget | null {
  if (!isLocalClassifierAlgorithm(algorithm)) return null;
  if (algorithm === "gp-classifier") return { rows: 30, grid: 20, classes: 2 };
  if (algorithm === "mlp") return { rows: 250, grid: 40, classes: 10 };

  const uploadedCsv = datasetName === "uploaded-csv";
  const boundedCost = SUPPORT_VECTOR_CLASSIFIERS.has(algorithm)
    || (ENSEMBLE_CLASSIFIERS.has(algorithm) && (uploadedCsv || algorithm !== "random-forest"));
  return boundedCost
    ? { rows: 400, grid: 60, classes: 10 }
    : { rows: 1000, grid: 120, classes: 10 };
}
