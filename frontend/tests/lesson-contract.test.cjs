const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const lesson = require("../src/app/labs/neural/xor-lesson-manifest.cjs");
const logisticLesson = require("../src/app/labs/ml/logistic-regression/lesson-manifest.cjs");
const { validateLessonManifest } = require("../src/app/labs/neural/lesson-contract.cjs");

const VIEWS = [
  "experiment-controls",
  "learned-boundary",
  "loss-over-epochs",
  "representation-debugger",
  "sample-inspector",
];

test("authored XOR lesson satisfies the complete learning contract and links to real views", () => {
  assert.deepEqual(validateLessonManifest(lesson, { viewIds: VIEWS }), []);
  assert.equal(lesson.experiment.preset.values.optimizer, "adam");
  assert.equal(lesson.challenge.contrastingPreset.values.optimizer, "sgd");
  assert.equal(lesson.evidence.provenance.includes("TensorFlow.js CPU worker"), true);
  assert.equal(lesson.steps.kind, "temporal");
});

test("contract reports all missing learning sections in one pass", () => {
  const incomplete = structuredClone(lesson);
  delete incomplete.context.example;
  incomplete.math.symbols = [];
  incomplete.steps.items[1].evidence = " ";
  incomplete.references.sources[0].url = "http://not-secure.example";
  const issues = validateLessonManifest(incomplete, { viewIds: VIEWS });
  assert.ok(issues.includes("context.example: required non-empty text"));
  assert.ok(issues.includes("math.symbols: expected at least one authored entry"));
  assert.ok(issues.includes("steps.items[1]: title and evidence are required"));
  assert.ok(issues.includes("references.sources[0].url: expected an https URL"));
  assert.equal(issues.length >= 4, true);
});

test("regression metrics explain the out-of-fold evaluation boundary", () => {
  const metrics = fs.readFileSync(path.join(__dirname, "../src/components/metrics/RegressionMetricsDashboard.tsx"), "utf8");
  assert.match(metrics, /Regression Metrics\{local \? " · local" : ""\}/u);
  assert.match(metrics, /Each prediction is out of fold; this is not an independent final test set/u);
  assert.match(metrics, /five folds are not five independent datasets/u);
});

test("classification metrics explain cross-validation and keep unsupported local cases on-device", () => {
  const metrics = fs.readFileSync(path.join(__dirname, "../src/components/metrics/MetricsDashboard.tsx"), "utf8");
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  assert.match(metrics, /at most five folds; each prediction comes from a fold that did not train on that row/u);
  assert.match(metrics, /not an untouched final test set/u);
  assert.match(page, /Local classification metrics support the nine seeded synthetic datasets and 13 bounded classifiers\. Reduce the settings or choose a supported preset\./u);
});

test("metrics paths are local-only and expose generation-guarded status", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const classHandler = page.slice(page.indexOf("const fetchClassMetrics = useCallback"), page.indexOf("const fetchRegMetrics = useCallback"));
  const regressionHandler = page.slice(page.indexOf("const fetchRegMetrics = useCallback"), page.indexOf("const fetchClustMetrics = useCallback"));

  for (const handler of [classHandler, regressionHandler]) {
    assert.match(handler, /catch \(error\)[\s\S]*?generation === localMetricsGenerationRef\.current[\s\S]*?setLocalMetricsError/u);
    assert.match(handler, /finally[\s\S]*?if \(generation === localMetricsGenerationRef\.current\) setLocalMetricsLoading\(false\)/u);
    assert.doesNotMatch(handler, /console\.error/u);
    assert.doesNotMatch(handler, /getClassificationMetrics\(|getRegressionMetrics\(/u);
  }
  assert.match(page, /Classification evaluation unavailable: \{localMetricsError\}/u);
  assert.doesNotMatch(page, /Legacy FastAPI (?:classification|regression) metrics (?:completed|failed)/u);
});

test("remaining analysis paths are local-only and surface failures instead of logging only", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const spans = [
    ["fetchCV", "fetchCoef"],
    ["fetchCoef", "fetchLC"],
    ["fetchLC", "fetchRegLC"],
    ["fetchRegLC", "fetchRegCV"],
    ["fetchRegCV", "fetchElbow"],
    ["fetchDecisionPath", null],
  ];

  assert.doesNotMatch(page, /const runLegacyAnalysis = useCallback|explicitly selected legacy FastAPI/u);
  assert.doesNotMatch(page, /fetchPrediction/u);
  for (const [start, end] of spans) {
    const startAt = page.indexOf(`const ${start} = useCallback`);
    const endAt = end ? page.indexOf(`const ${end} = useCallback`, startAt) : page.indexOf("  useEffect(() => {", startAt);
    assert.ok(startAt > 0, `${start} handler should exist`);
    const handler = page.slice(startAt, endAt);
    assert.doesNotMatch(handler, /runLegacyAnalysis\(/u, `${start} should not use a legacy server analysis contract`);
    assert.doesNotMatch(handler, /console\.error\(err\)/u, `${start} should not hide errors in the console`);
    assert.doesNotMatch(handler, /\/api\/(?:classification|regression|clustering)\//u, `${start} should not call retired routes`);
  }
});

test("local-only runs report failures in the workspace without a server path", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  assert.doesNotMatch(page, /const fetchPrediction = useCallback|startServerRun|Run with server/u);
  assert.doesNotMatch(page, /The explicitly selected legacy server run failed/u);
  assert.doesNotMatch(page, /Send custom points to legacy server API/u);
  assert.match(page, /Local preview failed: \{localError\}/u);
  assert.match(page, /Computed locally with scikit-learn/u);
});

test("restoring a saved configuration cancels all prior-config evaluation handles", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const configEffectStart = page.search(/useLayoutEffect\(\(\) => \{\r?\n\s*if \(previousPreviewConfigKeyRef\.current === previewConfigKey\) return;/u);
  assert.notEqual(configEffectStart, -1, "config-change invalidation effect should be present");
  const configEffect = page.slice(configEffectStart);
  const replayGuard = configEffect.indexOf("if (replayAutoFetchKeyRef.current === previewConfigKey) return;");
  assert.ok(replayGuard > 0, "config effect should retain the saved replay shortcut");
  const beforeReplay = configEffect.slice(0, replayGuard);
  for (const handle of [
    "legacyMetricsControllerRef.current?.abort()",
    "elbowAbortRef.current?.abort()",
    "legacyAnalysisControllerRef.current?.abort()",
    "cancelLocalRequest(analysisRequestRef.current)",
    "cancelLocalRequest(localMetricsRequestRef.current)",
    "cancelLocalRequest(localRequestRef.current)",
    "cancelLocalRequest(explainRequestRef.current)",
    "cancelLocalRequest(permutationRequestRef.current)",
    "cancelLocalRequest(calibrationRequestRef.current)",
    "cancelLocalRequest(fairnessRequestRef.current)",
    "cancelLocalRequest(robustnessRequestRef.current)",
  ]) {
    assert.ok(beforeReplay.includes(handle), `${handle} must be invalidated before replay returns`);
  }
  for (const generation of ["analysisGenerationRef", "localMetricsGenerationRef", "explainGenerationRef", "permutationGenerationRef", "calibrationGenerationRef", "fairnessGenerationRef", "robustnessGenerationRef"]) {
    assert.ok(beforeReplay.includes(`${generation}.current++`), `${generation} must ignore any late response`);
  }

  const restoreConfig = page.slice(page.indexOf("const restoreGuestConfig = (config: GuestRunConfig)"), page.indexOf("const guestRunConfig: GuestRunConfig", page.indexOf("const restoreGuestConfig = (config: GuestRunConfig)")));
  for (const output of ["setClassMetrics(null)", "setRegMetrics(null)", "setClustMetrics(null)", "setCvResult(null)", "setLcResult(null)", "setCoefResult(null)", "setDpResult(null)", "setElbowResult(null)", "setLocalHeldoutMetrics(null)", "setExplainResult(null)", "setExplainProvenance(null)", "setPermutationImportance(null)", "setCalibrationResult(null)", "setFairnessResult(null)", "setRobustnessResult(null)", "setLocalComputeEstimate(null)"]) {
    assert.ok(restoreConfig.includes(output), `${output} should be cleared when draft settings are restored`);
  }

  const pointChangeStart = page.indexOf("const handleCustomPointsChange = useCallback");
  const pointChangeEnd = page.indexOf("const [localCsvInput", pointChangeStart);
  const pointChange = page.slice(pointChangeStart, pointChangeEnd);
  assert.match(pointChange, /localMetricsGenerationRef\.current\+\+/u);
  assert.match(pointChange, /cancelLocalRequest\(localMetricsRequestRef\.current\)/u);
  assert.match(pointChange, /setLocalMetricsLoading\(false\)/u);
});

test("regression learning curves and fold metrics use bounded local worker routes", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const worker = fs.readFileSync(path.join(__dirname, "../public/workers/ml-core.worker.js"), "utf8");
  const core = fs.readFileSync(path.join(__dirname, "../../packages/ml-core/src/confluence_ml/algorithms/regression.py"), "utf8");
  const foldView = fs.readFileSync(path.join(__dirname, "../src/components/metrics/RegressionCrossValidationView.tsx"), "utf8");
  assert.match(page, /operation: "regression-learning-curve"/u);
  assert.match(page, /runCataloguedLocal<LearningCurveResponse>/u);
  assert.match(page, /operation: "regression-cross-validation"/u);
  assert.match(page, /runCataloguedLocal<RegressionCrossValidationResponse>/u);
  assert.match(page, /Select the server run mode explicitly/u);
  assert.match(worker, /compute_regression_learning_curve_from_data/u);
  assert.match(worker, /compute_regression_cross_validation_from_data/u);
  assert.match(core, /KFold\(n_splits=int\(n_folds\), shuffle=True, random_state=int\(random_state\)\)/u);
  assert.match(foldView, /folds overlap in training data and are not independent datasets/u);
  assert.match(foldView, /mean squared error/i);
});

test("classification learning curves route locally only within reviewed bounds", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const worker = fs.readFileSync(path.join(__dirname, "../public/workers/ml-core.worker.js"), "utf8");
  const core = fs.readFileSync(path.join(__dirname, "../../packages/ml-core/src/confluence_ml/algorithms/metrics.py"), "utf8");
  assert.match(page, /operation: "classification-learning-curve"/u);
  assert.match(page, /runCataloguedLocal<LearningCurveResponse>/u);
  assert.match(page, /localClassificationLearningCurveLimitReason/u);
  assert.match(page, /Select the server run mode explicitly to use the legacy API/u);
  assert.match(worker, /compute_classification_learning_curve_from_data/u);
  assert.match(core, /StratifiedKFold\(n_splits=split_count, shuffle=True, random_state=42\)/u);
});

test("classification cross-validation preserves measured fold surfaces and labels local results", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const worker = fs.readFileSync(path.join(__dirname, "../public/workers/ml-core.worker.js"), "utf8");
  const core = fs.readFileSync(path.join(__dirname, "../../packages/ml-core/src/confluence_ml/algorithms/metrics.py"), "utf8");
  const view = fs.readFileSync(path.join(__dirname, "../src/components/metrics/CrossValidationView.tsx"), "utf8");
  assert.match(page, /operation: "classification-cross-validation"/u);
  assert.match(page, /runCataloguedLocal<ClassificationCrossValidationResponse>/u);
  assert.match(page, /localClassificationCrossValidationLimitReason/u);
  assert.match(worker, /compute_classification_cross_validation_from_data/u);
  assert.match(core, /contour_extractor=|contour_extractor\(/u);
  assert.match(view, /Each accuracy uses only its held-out fold/u);
  assert.match(view, /Cross-Validation\{local \? " · local" : ""\}/u);
});

test("classifier coefficient summaries preserve the fitted model and explain unavailable terms", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const worker = fs.readFileSync(path.join(__dirname, "../public/workers/ml-core.worker.js"), "utf8");
  const core = fs.readFileSync(path.join(__dirname, "../../packages/ml-core/src/confluence_ml/algorithms/metrics.py"), "utf8");
  const view = fs.readFileSync(path.join(__dirname, "../src/components/metrics/CoefficientInspector.tsx"), "utf8");
  assert.match(page, /operation: "classification-coefficients"/u);
  assert.match(page, /runCataloguedLocal<CoefficientResponse>/u);
  assert.match(page, /localClassificationCoefficientsLimitReason/u);
  assert.match(worker, /compute_classification_coefficients_from_data/u);
  assert.match(core, /feature_importances_/u);
  assert.match(view, /does not expose coefficients or impurity-based feature importances/u);
  assert.match(view, /local \? " · local" : ""/u);
});

test("contract catches links that point at no rendered experiment view", () => {
  const invalidLink = structuredClone(lesson);
  invalidLink.links[0].view = "future-placeholder";
  const issues = validateLessonManifest(invalidLink, { viewIds: VIEWS });
  assert.ok(issues.includes("links[0].view: unknown view #future-placeholder"));
});

test("every lesson deep link has a matching rendered anchor in the neural route", () => {
  const page = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/NeuralLab.tsx"), "utf8");
  const renderedIds = [...page.matchAll(/id="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(validateLessonManifest(lesson, { viewIds: renderedIds }), []);
  assert.match(page, /createRunArtifactEnvelope/u);
  assert.match(page, /module_id: "neural-network"/u);
  assert.match(page, /config: completedConfig/u, "the export must preserve the config used for the completed run");
  assert.match(page, /selected_epoch: selectedSnapshot\.epoch/u);
  assert.match(page, /disabled=\{!exportAvailable\}/u, "partial or canceled checkpoints must not be exported as completed runs");
  assert.match(page, /new ComputeEngineRegistry\(\)/u, "the neural route must use the shared engine registry");
  assert.match(page, /new TensorFlowEngine\(/u, "the neural route must use the local TensorFlow engine");
  assert.match(page, /checkpoint_kind === "epoch"/u, "the chart must consume measured checkpoint events");
  assert.match(page, /attemptId,/u, "the neural run must retain its bounded attempt identity");
});

test("malformed step values are reported instead of throwing", () => {
  const malformed = structuredClone(lesson);
  malformed.steps.items[0].title = 7;
  assert.doesNotThrow(() => validateLessonManifest(malformed));
  const issues = validateLessonManifest(malformed);
  assert.ok(issues.includes("steps.items[0]: title and evidence are required"));
});

test("logistic-regression lesson satisfies the typed contract and links only to rendered views", () => {
  const componentPath = path.join(__dirname, "../src/app/labs/ml/logistic-regression/LogisticRegressionLesson.tsx");
  const component = fs.readFileSync(componentPath, "utf8");
  const renderedIds = [...component.matchAll(/id="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(new Set(renderedIds).size, renderedIds.length, "rendered lesson anchors must be unique");
  assert.deepEqual(validateLessonManifest(logisticLesson, { viewIds: renderedIds }), []);
  assert.equal(logisticLesson.experiment.preset.target, "model-controls");
  assert.equal(logisticLesson.challenge.contrastingPreset.target, "model-controls");
  assert.equal(logisticLesson.steps.kind, "linked-static");
  assert.match(logisticLesson.evidence.limitations, /no held-out accuracy/i);
  assert.match(component, /ariaLabel="Computed probability surface/);
  assert.match(component, /const exportPython/);
  assert.match(component, /key=\{current\.sequence\}/, "new runs remount the chart rather than interpolating model states");
});

test("logistic lesson meets the VIS-01 math and linking items (KaTeX, expandable derivation, symbol highlighting, next concept)", () => {
  const component = fs.readFileSync(path.join(__dirname, "../src/app/labs/ml/logistic-regression/LogisticRegressionLesson.tsx"), "utf8");
  assert.equal(logisticLesson.version, "1.1.0");
  assert.match(logisticLesson.math.equationTex, /\\frac\{1\}\{1\+e\^\{-z\}\}/u);
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(lesson\.math\.equationTex/u);
  assert.match(component, /<details className="mt-2">[\s\S]*?<summary[^>]*>Derivation \(expandable\)<\/summary>/u);
  assert.match(component, /aria-pressed=\{isActive\}/u, "symbols are toggle buttons");
  assert.match(component, /SYMBOL_TARGETS/u, "symbol clicks highlight linked intuition entries");
  assert.equal(logisticLesson.nextConcept.href, "/app");
  assert.match(component, /lesson\.nextConcept\.href/u);
  assert.match(component, /aria-label="Next concept"/u);
});

test("logistic lesson is wired to the existing fixed Pyodide worker and shared Python estimators", () => {
  const component = fs.readFileSync(path.join(__dirname, "../src/app/labs/ml/logistic-regression/LogisticRegressionLesson.tsx"), "utf8");
  const worker = fs.readFileSync(path.join(__dirname, "../public/workers/ml-core.worker.js"), "utf8");
  const pythonDataset = fs.readFileSync(path.join(__dirname, "../../packages/ml-core/src/confluence_ml/datasets/synthetic.py"), "utf8");
  const pythonEstimator = fs.readFileSync(path.join(__dirname, "../../packages/ml-core/src/confluence_ml/algorithms/classification.py"), "utf8");
  assert.match(component, /LocalMlWorkerClient/);
  assert.match(worker, /from confluence_ml\.algorithms\.classification import fit_logistic_probability_grid/);
  assert.match(worker, /from confluence_ml\.datasets\.synthetic import make_blobs_dataset/);
  assert.match(worker, /prepare_logistic_visualization_features/);
  assert.match(pythonDataset, /random_state=42/);
  assert.match(pythonEstimator, /LogisticRegression\(/);
});

test("Gaussian Process uncertainty lesson describes and displays measured posterior standard deviation", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const help = fs.readFileSync(path.join(__dirname, "../src/components/controls/HelpPanel.tsx"), "utf8");
  const diagrams = fs.readFileSync(path.join(__dirname, "../src/components/algorithms/diagrams.tsx"), "utf8");
  assert.match(page, /grid=\{result\.uncertainty_grid\}/u);
  assert.match(page, /Measured standard deviation range/u);
  assert.match(page, /not a calibrated coverage guarantee or observation-noise interval/u);
  assert.match(help, /latent-function standard deviation/u);
  assert.match(help, /not a calibrated coverage guarantee/u);
  assert.match(diagrams, /Illustration: a Gaussian Process gives a posterior distribution over functions; its uncertainty reflects model assumptions and is not a calibrated coverage guarantee by itself/u);
  assert.doesNotMatch(diagrams, /calibrated uncertainty estimates/u);
});

test("algorithm encyclopedia distinguishes model probability estimates and neighbor vote share from calibration or confidence", () => {
  const algorithms = fs.readFileSync(path.join(__dirname, "../src/app/algorithms/page.tsx"), "utf8");
  assert.match(algorithms, /Maps linear scores to model-estimated class probabilities; calibration must be checked on held-out data/u);
  assert.match(algorithms, /That estimate is not necessarily calibrated/u);
  assert.match(algorithms, /learned associations in this model, not causal effects/u);
  assert.match(algorithms, /A small set of key settings, including regularization strength C, can be tuned/u);
  assert.doesNotMatch(algorithms, /Outputs calibrated probabilities/u);
  assert.doesNotMatch(algorithms, /No tuning hyperparameters/u);
  assert.match(algorithms, /80% neighbor vote share—not necessarily an 80% probability/u);
  assert.doesNotMatch(algorithms, /80% confidence/u);
  assert.match(algorithms, /Calibration is not guaranteed: check it by comparing predicted probabilities with observed frequencies on held-out data/u);
});

test("kernel, boosting, Naive Bayes, and linear-regression lessons state their scientific limits", () => {
  const algorithms = fs.readFileSync(path.join(__dirname, "../src/app/algorithms/page.tsx"), "utf8");
  assert.match(algorithms, /Small moves to non-support points that keep them outside the margin do not change that boundary/u);
  assert.doesNotMatch(algorithms, /All other points can be moved freely/u);
  assert.match(algorithms, /A separating boundary is not guaranteed when duplicate inputs have conflicting labels/u);
  assert.match(algorithms, /does not guarantee separation or clinical validity/u);
  assert.match(algorithms, /its training objective is convex and has a mathematical global optimum; this does not guarantee a numerical solver reaches the exact optimum/u);
  assert.match(algorithms, /not a calibrated confidence or probability/u);
  assert.match(algorithms, /feature-space dimension grows combinatorially with the original feature count and degree; it is not simply d/u);
  assert.match(algorithms, /does not guarantee detection of unseen poses or occlusions/u);
  assert.match(algorithms, /Each learner's vote weight is derived from its training error/u);
  assert.match(algorithms, /good class ranking is not guaranteed/u);
  assert.match(algorithms, /Gaussian errors are not required for BLUE/u);
  assert.match(algorithms, /does not show that adding a bedroom causes a \$20K increase/u);
  assert.match(algorithms, /if XᵀX is invertible: w\* = \(XᵀX\)⁻¹Xᵀy; otherwise solve by least squares/u);
  assert.doesNotMatch(algorithms, /Statistical inference \(confidence intervals, p-values\)/u);
});

test("MLP regression lesson exposes the existing seeded estimator and local caps", () => {
  const page = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
  const help = fs.readFileSync(path.join(__dirname, "../src/components/controls/HelpPanel.tsx"), "utf8");
  const guestRuns = fs.readFileSync(path.join(__dirname, "../../packages/storage-core/src/guest-runs.ts"), "utf8");
  assert.match(guestRuns, /MLPRegressor\(hidden_layer_sizes=\(\$\{h\.hidden_layer_sizes\},\), max_iter=500, random_state=42\)/u);
  assert.match(page, /MLP Regressor learns a one-hidden-layer nonlinear mapping over 500 iterations/u);
  assert.match(help, /MLP Regressor: Hidden Width/u);
  assert.match(help, /not a guarantee that training converged to a global optimum/u);
});