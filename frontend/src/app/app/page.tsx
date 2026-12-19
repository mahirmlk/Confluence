"use client";

import React, { useCallback, useState, useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useAppStore, ALGORITHMS } from "@confluence/ui-core/store";
import { AlgorithmPanel } from "@/components/controls/AlgorithmPanel";
import { UploadPanel, type LocalCsvRunInput } from "@/components/controls/UploadPanel";
import { InlineDataEditor } from "@/components/controls/InlineDataEditor";
import { RecommendPanel } from "@/components/controls/RecommendPanel";
import { HeatmapCanvas } from "@/components/canvas/HeatmapCanvas";
import { regressionColormap } from "@/components/canvas/HeatmapCanvas";
import { ClusteringCanvas } from "@/components/canvas/ClusteringCanvas";
import { DimReductionCanvas } from "@/components/canvas/DimReductionCanvas";
import { PointEditor } from "@/components/canvas/PointEditor";
import { DataGeneratorStudio } from "@/components/controls/DataGeneratorStudio";
import { PredictionExplainer, LearningModeToggle, MetricExplainerModal, TreeBuilder } from "@/components/explain";
import { TrainingPlayground, WrongPredictionExplorer } from "@/components/training";
import { HyperparameterComparison, AlgorithmRace, BenchmarkSuite } from "@/components/compare";
import { PCAExplorer, CodeGenerator, AIAssistant, FloatingAIAssistant } from "@/components/tools";
import { explainPrediction, type ExplainPredictionResponse } from "@confluence/api-core/client";
import { ErrorBoundary } from "@/components/canvas/ErrorBoundary";
import { MetricsDashboard } from "@/components/metrics/MetricsDashboard";
import { LocalHeldoutMetrics } from "@/components/metrics/LocalHeldoutMetrics";
import { PermutationImportancePanel, type PermutationScoring } from "@/components/metrics/PermutationImportancePanel";
import { CounterfactualPanel } from "@/components/metrics/CounterfactualPanel";
import { MulticlassCounterfactualPanel } from "@/components/metrics/MulticlassCounterfactualPanel";
import { PartialDependencePanel } from "@/components/metrics/PartialDependencePanel";
import { MulticlassPartialDependencePanel } from "@/components/metrics/MulticlassPartialDependencePanel";
import { ImbalancePanel } from "@/components/metrics/ImbalancePanel";
import { AnomalyPanel } from "@/components/metrics/AnomalyPanel";
import { ActiveLearningPanel } from "@/components/metrics/ActiveLearningPanel";
import { ShapleyPanel } from "@/components/metrics/ShapleyPanel";
import { MulticlassShapleyPanel } from "@/components/metrics/MulticlassShapleyPanel";
import { FittedCalibrationPanel } from "@/components/metrics/FittedCalibrationPanel";
import { MulticlassCalibrationPanel } from "@/components/metrics/MulticlassCalibrationPanel";
import { HyperparameterSearchPanel } from "@/components/metrics/HyperparameterSearchPanel";
import { HyperparameterGridSearchPanel } from "@/components/metrics/HyperparameterGridSearchPanel";
import { BiasVariancePanel } from "@/components/metrics/BiasVariancePanel";
import { LocalCalibrationPanel } from "@/components/metrics/LocalCalibrationPanel";
import { LocalFairnessPanel } from "@/components/metrics/LocalFairnessPanel";
import { LocalRobustnessPanel } from "@/components/metrics/LocalRobustnessPanel";
import { RegressionMetricsDashboard } from "@/components/metrics/RegressionMetricsDashboard";
import { ClusteringMetricsDashboard, ElbowPlot } from "@/components/metrics/ClusteringMetricsDashboard";
import { CrossValidationView } from "@/components/metrics/CrossValidationView";
import { RegressionCrossValidationView } from "@/components/metrics/RegressionCrossValidationView";
import { CoefficientInspector } from "@/components/metrics/CoefficientInspector";
import { LearningCurvePlot } from "@/components/metrics/LearningCurvePlot";
import { DecisionPathView } from "@/components/metrics/DecisionPathView";
import { TaxonomyExplorer } from "@/components/taxonomy/TaxonomyExplorer";
import { ComparisonMode } from "@/components/comparison/ComparisonMode";
import { StreamingViz } from "@/components/streaming/StreamingViz";
import dynamic from "next/dynamic";
// Three.js loads only when the 3D view is opened, keeping it out of the /app initial bundle.
const Scene3D = dynamic(() => import("@/components/three/Scene3D").then((m) => m.Scene3D), {
  ssr: false,
  loading: () => <div className="flex h-full items-center justify-center text-sm text-muted-foreground" role="status">Loading 3D view…</div>,
});
import { HelpPanel } from "@/components/controls/HelpPanel";
import { AppNavbar } from "@/components/layout/AppNavbar";
import {
  COLLAPSED_SIDEBAR_WIDTH,
  DEFAULT_SIDEBAR_WIDTH,
  MAX_SIDEBAR_WIDTH,
  MIN_SIDEBAR_WIDTH,
  SIDEBAR_RESIZER_WIDTH,
  clampSidebarWidth,
  chooseCanvasDimension,
  readSidebarWidth,
  resizeSidebarWidth,
} from "@/components/layout/workspace-layout-contract.cjs";
import {
  predictClassification,
  predictRegression,
  predictClustering,
  reduceDimensions,
  getClassificationMetrics,
  getRegressionMetrics,
  getRegressionLearningCurve,
  getRegressionCrossValidation,
  getCrossValidation,
  getCoefficients,
  getLearningCurve,
  getDecisionPath,
  type PredictionResponse,
  type ClassificationMetrics,
  type RegressionResponse,
  type RegressionMetricsResponse,
  type ClusteringResponse,
  type DimReductionResponse,
  type CrossValidationResponse,
  type ClassificationCrossValidationResponse,
  type RegressionCrossValidationResponse,
  type CoefficientResponse,
  type LearningCurveResponse,
  type DecisionPathResponse,
  type ModelAutopsyResponse,
  type PermutationImportanceResponse,
} from "@confluence/api-core/client";
import { useUrlState, ShareButton, ExportButton, ThemeToggle } from "@/components/ui/UrlState";
import { API_URL } from "@confluence/app-core/config";
import { LocalMlWorkerClient, type LocalCalibrationRequest, type LocalCalibrationResult, type LocalClassificationCoefficientsRequest, type LocalClassificationCrossValidationRequest, type LocalClassificationLearningCurveRequest, type LocalClassificationMetricsRequest, type LocalClusteringRequest, type LocalComputeResponse, type LocalDimReductionRequest, type LocalFairnessRequest, type LocalFairnessResult, type LocalLegacyKMeansRequest, type CounterfactualResult, type LocalCounterfactualRequest, type MulticlassCounterfactualResult, type LocalMulticlassCounterfactualRequest, type LocalUploadedMulticlassTemperatureCalibrationRequest, type LocalUploadedMulticlassShapleyRequest, type LocalUploadedMulticlassPartialDependenceRequest, type LocalUploadedMulticlassCounterfactualRequest, type LocalPartialDependenceRequest, type PartialDependenceResult, type MulticlassPartialDependenceResult, type LocalMulticlassPartialDependenceRequest, type ImbalanceResult, type LocalImbalanceRequest, type AnomalyResult, type LocalAnomalyRequest, type ActiveLearningResult, type LocalActiveLearningRequest, type ShapleyResult, type LocalShapleyRequest, type MulticlassShapleyResult, type LocalMulticlassShapleyRequest, type FittedCalibrationResult, type LocalFittedCalibrationRequest, type MulticlassTemperatureCalibrationResult, type LocalMulticlassTemperatureCalibrationRequest, type HyperparameterSearchResult, type LocalHyperparameterSearchRequest, type HyperparameterGridResult, type LocalHyperparameterGridSearchRequest, type BiasVarianceResult, type LocalBiasVarianceRequest, type LocalPermutationImportanceRequest, type LocalRegressionRequest, type LocalRegressionCrossValidationRequest, type LocalRegressionLearningCurveRequest, type LocalRobustnessRequest, type LocalRobustnessResult, type LocalRuntimeProvenance, type LocalSyntheticClassificationRequest, type LocalUploadedAutopsyRequest, type LocalUploadedCalibrationRequest, type LocalUploadedClassificationRequest, type LocalUploadedFairnessRequest, type LocalUploadedPermutationImportanceRequest, type LocalUploadedRobustnessRequest } from "@confluence/compute-core/local-ml";
import { PyodideRunCoordinator } from "@confluence/compute-core/pyodide-run-coordinator";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { isLocalFirstCandidate, localClassificationCoefficientsLimitReason, localClassificationCrossValidationLimitReason, localClassificationLearningCurveLimitReason, localCustomPointsLimitReason, localFirstRunLimitReason, localRegressionEvaluationLimitReason, supportsLocalFirstRun, supportsLocalHeldoutMetrics, localUploadedClassificationLimitReason, supportsLocalUploadedHoldout, supportsLocalUploadedCalibration, supportsLocalUploadedFairness, supportsLocalUploadedPermutationImportance, supportsLocalUploadedRobustness, supportsLocalPermutationImportance, supportsLocalCounterfactual, supportsLocalPartialDependence, supportsLocalImbalance, supportsLocalHyperparameterSearch, supportsLocalCalibration, supportsLocalFairness, supportsLocalRobustness } from "@confluence/compute-core/local-first-routing";
import { localAutopsyUsesStandardScaling, localClassifierParameterKeys } from "@confluence/compute-core/local-classifier-capabilities";
import { isLocalBinarySyntheticClassificationDataset, isLocalBuiltinClassificationDataset, isLocalDimReductionDataset, isLocalMulticlassSyntheticClassificationDataset, isLocalSyntheticClassificationDataset, localBuiltin2dDatasetCapability, localBuiltinClassificationCapability } from "@confluence/compute-core/local-dataset-capabilities";
import { describeApiCacheStatus, describeApiResultMode } from "@confluence/visualization/provenance-copy";
import { GuestRunWorkspace } from "@/components/workspace/GuestRunWorkspace";
import { guestRunRequestMatchesConfig, guestCustomPointsEvidenceDataset, guestUploadedCsvEvidenceDataset, type GuestClassificationRunConfig, type GuestCustomPointsClassificationRunConfig, type GuestUploadedClassificationRunConfig, type GuestClusteringRunResult, type GuestRunConfig, type GuestRunSnapshot } from "@confluence/storage-core/guest-runs";
import { loadAudienceMode, saveAudienceMode, type AudienceMode } from "@confluence/app-core/audience-mode";
import { consumeCsvHandoff } from "@confluence/datasets-core/csv-handoff";

const queryClient = new QueryClient();

type Tab = "explore" | "compare" | "taxonomy" | "stream" | "playground" | "tools" | "help";
type DataSource = "synthetic" | "upload" | "custom" | "inline" | "generator";
type AnalysisPanel = "metrics" | "importance" | "counterfactual" | "multiclass-counterfactual" | "partial-dependence" | "multiclass-partial-dependence" | "imbalance" | "anomaly" | "active-learning" | "shapley" | "multiclass-shapley" | "fitted-calibration" | "multiclass-temperature-calibration" | "uploaded-multiclass-temperature-calibration" | "uploaded-multiclass-shapley" | "uploaded-multiclass-partial-dependence" | "uploaded-multiclass-counterfactual" | "hyperparameter-search" | "hyperparameter-grid-search" | "bias-variance" | "calibration" | "fairness" | "robustness" | "cv" | "coefficients" | "learning" | "decision" | "elbow" | "recommend" | "explain" | "tree-build" | "metric-explain";

function localRegressionParameters(algorithm: string, values: Record<string, number | undefined>): Record<string, number> {
  if (["ridge", "lasso"].includes(algorithm)) return { alpha: values.alpha ?? 1 };
  if (algorithm === "gaussian-process-regressor") return { alpha: values.alpha ?? 0.01 };
  if (algorithm === "mlp-regressor") return { hidden_layer_sizes: values.hidden_layer_sizes ?? 100 };
  if (algorithm === "elastic-net") return { alpha: values.alpha ?? 1, l1_ratio: values.l1_ratio ?? 0.5 };
  if (["svr-linear", "svr-rbf"].includes(algorithm)) return { C: values.C ?? 1 };
  if (algorithm === "svr-poly") return { C: values.C ?? 1, degree: values.degree ?? 3 };
  if (algorithm === "decision-tree-regressor") return { max_depth: values.max_depth ?? 5 };
  if (algorithm === "knn-regressor") return { n_neighbors: values.n_neighbors ?? 5 };
  if (["random-forest-regressor", "gradient-boosting-regressor"].includes(algorithm)) return { n_estimators: values.n_estimators ?? 100 };
  return {};
}

function localClassificationParameters(algorithm: string, values: Record<string, number | undefined>): Record<string, number> {
  const parameters: Record<string, Record<string, number>> = {
    "logistic-regression": { C: values.C ?? 1 },
    knn: { n_neighbors: values.n_neighbors ?? 5 },
    "decision-tree": { max_depth: values.max_depth ?? 5 },
    "rbf-svm": { C: values.C ?? 1 },
    "linear-svm": { C: values.C ?? 1 },
    "poly-svm": { C: values.C ?? 1, degree: values.degree ?? 3 },
    "random-forest": { n_estimators: values.n_estimators ?? 100 },
    "extra-trees": { n_estimators: values.n_estimators ?? 100 },
    adaboost: { n_estimators: values.n_estimators ?? 50 },
    "gradient-boosting": { n_estimators: values.n_estimators ?? 100 },
    "gaussian-nb": { var_smoothing: values.var_smoothing ?? 1e-9 },
    qda: { reg_param: values.reg_param ?? 0.01 },
    "gp-classifier": { length_scale: values.length_scale ?? 1 },
    perceptron: { alpha: values.alpha ?? 0.0001 },
    mlp: { hidden_layer_sizes: values.hidden_layer_sizes ?? 100 },
  };
  return parameters[algorithm] ?? {};
}

function isValidElbowSeries(value: unknown): value is { k_values: number[]; inertias: number[]; silhouettes: number[] } {
  if (!value || typeof value !== "object") return false;
  const series = value as Partial<{ k_values: number[]; inertias: number[]; silhouettes: number[] }>;
  const expectedK = Array.from({ length: 9 }, (_, index) => index + 2);
  return Array.isArray(series.k_values) && series.k_values.length === expectedK.length
    && series.k_values.every((item, index) => item === expectedK[index])
    && Array.isArray(series.inertias) && series.inertias.length === expectedK.length
    && series.inertias.every((item) => Number.isFinite(item) && item >= 0)
    && Array.isArray(series.silhouettes) && series.silhouettes.length === expectedK.length
    && series.silhouettes.every((item) => Number.isFinite(item) && item >= -1 && item <= 1);
}
const AUDIENCE_MODE_OPTIONS: { value: AudienceMode; label: string }[] = [
  { value: "learn", label: "Learn" },
  { value: "explore", label: "Explore" },
  { value: "research", label: "Research" },
];

interface CustomPoint { x: number; y: number; label: number; }

type ResultProvenance =
  | {
      mode: "api-result";
      observedAt: string;
      algorithm: string;
      requestedDataset: string;
      selectedSource: string;
      sourceReference: string | null;
      request: { hyperparameters: Record<string, unknown>; noise: number; n_samples: number };
      cacheHit: boolean | null;
    }
  | {
      mode: "local-computation";
      observedAt: string;
      algorithm: string;
      dataset: string;
      request: { hyperparameters: Record<string, unknown>; noise: number; n_samples: number; resolution: number; n_components?: number };
      runtime: LocalRuntimeProvenance;
    }
  | {
      mode: "saved-replay";
      observedAt: string;
      createdAt: string;
      runId: string;
      algorithm: string;
      dataset: string;
      request: { hyperparameters: Record<string, unknown>; noise: number; n_samples: number; resolution: number; n_components?: number };
      runtime: LocalRuntimeProvenance;
    };

function makeLocalResultProvenance(
  algorithm: string,
  hyperparameters: Record<string, unknown>,
  noise: number,
  nSamples: number,
  resolution: number,
  runtime: LocalRuntimeProvenance,
  dataset = "synthetic blobs",
  nComponents?: number,
): ResultProvenance {
  return {
    mode: "local-computation",
    observedAt: new Date().toISOString(),
    algorithm,
    dataset,
    request: { hyperparameters, noise, n_samples: nSamples, resolution, ...(nComponents ? { n_components: nComponents } : {}) },
    runtime,
  };
}

function classificationHeatmapAriaLabel(result: {
  points: { y: number[] };
  viz_metadata?: { class_names?: string[] } | null;
  contour_lines: number[][][];
}, algorithm: string, datasetName: string): string {
  const encodedClasses = [...new Set(result.points.y)].sort((left, right) => left - right);
  const classNames = encodedClasses.map((label) => result.viz_metadata?.class_names?.[label] ?? `Class ${label}`);
  const samples = `${result.points.y.length} plotted samples show their observed class labels.`;
  if (classNames.length > 2) {
    return `${algorithm} multiclass decision surface for ${datasetName}. Background regions show predicted classes ${classNames.join(", ")}; ${samples}`;
  }
  const positiveClass = classNames[1] ?? "Class 1";
  const boundary = result.contour_lines.length > 0 ? " A contour marks the 0.5 probability boundary." : "";
  return `${algorithm} binary classification surface for ${datasetName}. Background color shows the estimated probability of ${positiveClass}; plotted points show observed classes ${classNames.join(" and ")}.${boundary}`;
}

function uncertaintyGridColormap(grid: number[][]): (value: number) => [number, number, number] {
  const values = grid.flat().filter(Number.isFinite);
  const minimum = values.length ? Math.min(...values) : 0;
  const maximum = values.length ? Math.max(...values) : 1;
  const span = maximum - minimum || 1;
  return (value) => {
    const relative = Math.max(0, Math.min(1, (value - minimum) / span));
    return [Math.round(40 + 195 * relative), Math.round(110 - 70 * relative), Math.round(220 - 180 * relative)];
  };
}

function useWindowSize() {
  const [size, setSize] = useState({ width: typeof window !== "undefined" ? window.innerWidth : 1200, height: typeof window !== "undefined" ? window.innerHeight : 800 });
  useEffect(() => {
    const update = () => setSize({ width: window.innerWidth, height: window.innerHeight });
    window.addEventListener("resize", update);
    update();
    return () => window.removeEventListener("resize", update);
  }, []);
  return size;
}

function ExploreView({ sidebarWidth, audienceMode }: { sidebarWidth: number; audienceMode: AudienceMode }) {
  const { family, algorithm, hyperparameters, datasetName, noise, nSamples, resolution, setAlgorithm, uploadedDatasetId, customDatasetId } = useAppStore();
  const [result, setResult] = useState<PredictionResponse | RegressionResponse | ClusteringResponse | DimReductionResponse | null>(null);
  const [classMetrics, setClassMetrics] = useState<ClassificationMetrics | null>(null);
  const [classMetricsLocal, setClassMetricsLocal] = useState(false);
  const [localHeldoutMetrics, setLocalHeldoutMetrics] = useState<ModelAutopsyResponse | null>(null);
  const [localMetricsLoading, setLocalMetricsLoading] = useState(false);
  const [localMetricsError, setLocalMetricsError] = useState("");
  const [localMetricsProgress, setLocalMetricsProgress] = useState("");
  const [permutationImportance, setPermutationImportance] = useState<PermutationImportanceResponse | null>(null);
  const [permutationProvenance, setPermutationProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [permutationScoring, setPermutationScoring] = useState<PermutationScoring>("accuracy");
  const [permutationRepeats, setPermutationRepeats] = useState(5);
  const [permutationLoading, setPermutationLoading] = useState(false);
  const [permutationError, setPermutationError] = useState("");
  const [permutationProgress, setPermutationProgress] = useState("");
  const [counterfactualResult, setCounterfactualResult] = useState<CounterfactualResult | null>(null);
  const [counterfactualProvenance, setCounterfactualProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [counterfactualImmutable, setCounterfactualImmutable] = useState<number | null>(null);
  const [counterfactualLoading, setCounterfactualLoading] = useState(false);
  const [counterfactualError, setCounterfactualError] = useState("");
  const [counterfactualProgress, setCounterfactualProgress] = useState("");
  const [multiclassCounterfactualResult, setMulticlassCounterfactualResult] = useState<MulticlassCounterfactualResult | null>(null);
  const [multiclassCounterfactualProvenance, setMulticlassCounterfactualProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [multiclassCounterfactualImmutable, setMulticlassCounterfactualImmutable] = useState<number | null>(null);
  const [multiclassCounterfactualLoading, setMulticlassCounterfactualLoading] = useState(false);
  const [multiclassCounterfactualError, setMulticlassCounterfactualError] = useState("");
  const [multiclassCounterfactualProgress, setMulticlassCounterfactualProgress] = useState("");
  const [partialDependenceResult, setPartialDependenceResult] = useState<PartialDependenceResult | null>(null);
  const [partialDependenceProvenance, setPartialDependenceProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [partialDependenceFeature, setPartialDependenceFeature] = useState(0);
  const [partialDependenceGridPoints, setPartialDependenceGridPoints] = useState(10);
  const [partialDependenceLoading, setPartialDependenceLoading] = useState(false);
  const [partialDependenceError, setPartialDependenceError] = useState("");
  const [partialDependenceProgress, setPartialDependenceProgress] = useState("");
  const [multiclassPdpResult, setMulticlassPdpResult] = useState<MulticlassPartialDependenceResult | null>(null);
  const [multiclassPdpProvenance, setMulticlassPdpProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [multiclassPdpFeature, setMulticlassPdpFeature] = useState(0);
  const [multiclassPdpGridPoints, setMulticlassPdpGridPoints] = useState(10);
  const [multiclassPdpLoading, setMulticlassPdpLoading] = useState(false);
  const [multiclassPdpError, setMulticlassPdpError] = useState("");
  const [multiclassPdpProgress, setMulticlassPdpProgress] = useState("");
  const [imbalanceResult, setImbalanceResult] = useState<ImbalanceResult | null>(null);
  const [imbalanceProvenance, setImbalanceProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [imbalancePrevalence, setImbalancePrevalence] = useState(0.15);
  const [imbalanceResampling, setImbalanceResampling] = useState<LocalImbalanceRequest["resampling"]>("undersample-majority");
  const [imbalanceClassWeight, setImbalanceClassWeight] = useState<"balanced" | null>(null);
  const [imbalanceThreshold, setImbalanceThreshold] = useState(0.5);
  const [imbalanceCostFp, setImbalanceCostFp] = useState(1);
  const [imbalanceCostFn, setImbalanceCostFn] = useState(5);
  const [imbalanceLoading, setImbalanceLoading] = useState(false);
  const [imbalanceError, setImbalanceError] = useState("");
  const [imbalanceProgress, setImbalanceProgress] = useState("");
  const [anomalyResult, setAnomalyResult] = useState<AnomalyResult | null>(null);
  const [anomalyProvenance, setAnomalyProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [anomalyDetector, setAnomalyDetector] = useState<LocalAnomalyRequest["detector"]>("isolation-forest");
  const [anomalyContamination, setAnomalyContamination] = useState(0.1);
  const [anomalyCount, setAnomalyCount] = useState(24);
  const [anomalyLoading, setAnomalyLoading] = useState(false);
  const [anomalyError, setAnomalyError] = useState("");
  const [anomalyProgress, setAnomalyProgress] = useState("");
  const [activeLearningResult, setActiveLearningResult] = useState<ActiveLearningResult | null>(null);
  const [activeLearningProvenance, setActiveLearningProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [activeLearningInitial, setActiveLearningInitial] = useState(12);
  const [activeLearningBatch, setActiveLearningBatch] = useState(8);
  const [activeLearningRounds, setActiveLearningRounds] = useState(10);
  const [activeLearningLoading, setActiveLearningLoading] = useState(false);
  const [activeLearningError, setActiveLearningError] = useState("");
  const [activeLearningProgress, setActiveLearningProgress] = useState("");
  const [shapleyResult, setShapleyResult] = useState<ShapleyResult | null>(null);
  const [shapleyProvenance, setShapleyProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [shapleySampleIndex, setShapleySampleIndex] = useState(0);
  const [shapleyBackgroundSize, setShapleyBackgroundSize] = useState(16);
  const [shapleyLoading, setShapleyLoading] = useState(false);
  const [shapleyError, setShapleyError] = useState("");
  const [shapleyProgress, setShapleyProgress] = useState("");
  const [multiclassShapleyResult, setMulticlassShapleyResult] = useState<MulticlassShapleyResult | null>(null);
  const [multiclassShapleyProvenance, setMulticlassShapleyProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [multiclassShapleySampleIndex, setMulticlassShapleySampleIndex] = useState(0);
  const [multiclassShapleyBackgroundSize, setMulticlassShapleyBackgroundSize] = useState(16);
  const [multiclassShapleyLoading, setMulticlassShapleyLoading] = useState(false);
  const [multiclassShapleyError, setMulticlassShapleyError] = useState("");
  const [multiclassShapleyProgress, setMulticlassShapleyProgress] = useState("");
  const [fittedCalibrationResult, setFittedCalibrationResult] = useState<FittedCalibrationResult | null>(null);
  const [fittedCalibrationProvenance, setFittedCalibrationProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [fittedCalibrationMethod, setFittedCalibrationMethod] = useState<LocalFittedCalibrationRequest["method"]>("sigmoid");
  const [fittedCalibrationBins, setFittedCalibrationBins] = useState(10);
  const [fittedCalibrationLoading, setFittedCalibrationLoading] = useState(false);
  const [fittedCalibrationError, setFittedCalibrationError] = useState("");
  const [fittedCalibrationProgress, setFittedCalibrationProgress] = useState("");
  const [multiclassCalibrationResult, setMulticlassCalibrationResult] = useState<MulticlassTemperatureCalibrationResult | null>(null);
  const [multiclassCalibrationProvenance, setMulticlassCalibrationProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [multiclassCalibrationBins, setMulticlassCalibrationBins] = useState(10);
  const [multiclassCalibrationLoading, setMulticlassCalibrationLoading] = useState(false);
  const [multiclassCalibrationError, setMulticlassCalibrationError] = useState("");
  const [multiclassCalibrationProgress, setMulticlassCalibrationProgress] = useState("");
  const [uploadedMulticlassResult, setUploadedMulticlassResult] = useState<MulticlassTemperatureCalibrationResult | null>(null);
  const [uploadedMulticlassProvenance, setUploadedMulticlassProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [uploadedMulticlassBins, setUploadedMulticlassBins] = useState(10);
  const [uploadedMulticlassLoading, setUploadedMulticlassLoading] = useState(false);
  const [uploadedMulticlassError, setUploadedMulticlassError] = useState("");
  const [uploadedMulticlassProgress, setUploadedMulticlassProgress] = useState("");
  const [uploadedShapleyResult, setUploadedShapleyResult] = useState<MulticlassShapleyResult | null>(null);
  const [uploadedShapleyProvenance, setUploadedShapleyProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [uploadedShapleySampleIndex, setUploadedShapleySampleIndex] = useState(0);
  const [uploadedShapleyBackgroundSize, setUploadedShapleyBackgroundSize] = useState(16);
  const [uploadedShapleyLoading, setUploadedShapleyLoading] = useState(false);
  const [uploadedShapleyError, setUploadedShapleyError] = useState("");
  const [uploadedShapleyProgress, setUploadedShapleyProgress] = useState("");
  const [uploadedPdpResult, setUploadedPdpResult] = useState<MulticlassPartialDependenceResult | null>(null);
  const [uploadedPdpProvenance, setUploadedPdpProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [uploadedPdpFeature, setUploadedPdpFeature] = useState(0);
  const [uploadedPdpGridPoints, setUploadedPdpGridPoints] = useState(10);
  const [uploadedPdpLoading, setUploadedPdpLoading] = useState(false);
  const [uploadedPdpError, setUploadedPdpError] = useState("");
  const [uploadedPdpProgress, setUploadedPdpProgress] = useState("");
  const [uploadedCfResult, setUploadedCfResult] = useState<MulticlassCounterfactualResult | null>(null);
  const [uploadedCfProvenance, setUploadedCfProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [uploadedCfImmutable, setUploadedCfImmutable] = useState<number | null>(null);
  const [uploadedCfLoading, setUploadedCfLoading] = useState(false);
  const [uploadedCfError, setUploadedCfError] = useState("");
  const [uploadedCfProgress, setUploadedCfProgress] = useState("");
  const [hyperparameterSearchResult, setHyperparameterSearchResult] = useState<HyperparameterSearchResult | null>(null);
  const [hyperparameterSearchProvenance, setHyperparameterSearchProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [hyperparameterParamName, setHyperparameterParamName] = useState("C");
  const [hyperparameterCandidatesText, setHyperparameterCandidatesText] = useState("0.01, 0.1, 1, 10, 100");
  const [hyperparameterScoring, setHyperparameterScoring] = useState<"accuracy" | "balanced_accuracy" | "f1_macro">("accuracy");
  const [hyperparameterSearchLoading, setHyperparameterSearchLoading] = useState(false);
  const [hyperparameterSearchError, setHyperparameterSearchError] = useState("");
  const [hyperparameterSearchProgress, setHyperparameterSearchProgress] = useState("");
  const [hyperparameterGridResult, setHyperparameterGridResult] = useState<HyperparameterGridResult | null>(null);
  const [hyperparameterGridProvenance, setHyperparameterGridProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [hyperparameterGridParamA, setHyperparameterGridParamA] = useState("C");
  const [hyperparameterGridParamB, setHyperparameterGridParamB] = useState("max_iter");
  const [hyperparameterGridCandidatesAText, setHyperparameterGridCandidatesAText] = useState("0.01, 0.1, 1, 10");
  const [hyperparameterGridCandidatesBText, setHyperparameterGridCandidatesBText] = useState("100, 300");
  const [hyperparameterGridScoring, setHyperparameterGridScoring] = useState<"accuracy" | "balanced_accuracy" | "f1_macro">("accuracy");
  const [hyperparameterGridLoading, setHyperparameterGridLoading] = useState(false);
  const [hyperparameterGridError, setHyperparameterGridError] = useState("");
  const [hyperparameterGridProgress, setHyperparameterGridProgress] = useState("");
  const [biasVarianceResult, setBiasVarianceResult] = useState<BiasVarianceResult | null>(null);
  const [biasVarianceProvenance, setBiasVarianceProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [biasVarianceBootstrap, setBiasVarianceBootstrap] = useState(16);
  const [biasVarianceLoading, setBiasVarianceLoading] = useState(false);
  const [biasVarianceError, setBiasVarianceError] = useState("");
  const [biasVarianceProgress, setBiasVarianceProgress] = useState("");
  const [calibrationResult, setCalibrationResult] = useState<LocalCalibrationResult | null>(null);
  const [calibrationProvenance, setCalibrationProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [calibrationBins, setCalibrationBins] = useState(10);
  const [calibrationLoading, setCalibrationLoading] = useState(false);
  const [calibrationError, setCalibrationError] = useState("");
  const [calibrationProgress, setCalibrationProgress] = useState("");
  const [fairnessResult, setFairnessResult] = useState<LocalFairnessResult | null>(null);
  const [fairnessProvenance, setFairnessProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [fairnessFeature, setFairnessFeature] = useState(0);
  const [fairnessQuantile, setFairnessQuantile] = useState(0.5);
  const [fairnessLoading, setFairnessLoading] = useState(false);
  const [fairnessError, setFairnessError] = useState("");
  const [fairnessProgress, setFairnessProgress] = useState("");
  const [robustnessResult, setRobustnessResult] = useState<LocalRobustnessResult | null>(null);
  const [robustnessProvenance, setRobustnessProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [robustnessShiftKind, setRobustnessShiftKind] = useState<"covariate" | "label">("covariate");
  const [robustnessFeature, setRobustnessFeature] = useState(0);
  const [robustnessShiftValue, setRobustnessShiftValue] = useState(1);
  const [robustnessPositivePrevalence, setRobustnessPositivePrevalence] = useState(0.7);
  const [robustnessLoading, setRobustnessLoading] = useState(false);
  const [robustnessError, setRobustnessError] = useState("");
  const [robustnessProgress, setRobustnessProgress] = useState("");
  const [regMetrics, setRegMetrics] = useState<RegressionMetricsResponse | null>(null);
  const [regMetricsLocal, setRegMetricsLocal] = useState(false);
  const [clustMetrics, setClustMetrics] = useState<{ silhouette?: number; davies_bouldin?: number; inertia?: number; grid_assignment?: string } | null>(null);
  const [cvResult, setCvResult] = useState<CrossValidationResponse | null>(null);
  const [cvTask, setCvTask] = useState<"classification" | "regression">("classification");
  const [cvLocal, setCvLocal] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState("");
  const [analysisError, setAnalysisError] = useState("");
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [coefResult, setCoefResult] = useState<CoefficientResponse | null>(null);
  const [coefLocal, setCoefLocal] = useState(false);
  const [lcResult, setLcResult] = useState<LearningCurveResponse | null>(null);
  const [dpResult, setDpResult] = useState<DecisionPathResponse | null>(null);
  const [elbowResult, setElbowResult] = useState<{ k_values: number[]; inertias: number[]; silhouettes: number[] } | null>(null);
  const [loading, setLoading] = useState(false);
  const [localLoading, setLocalLoading] = useState(false);
  const [localFirstMode, setLocalFirstMode] = useState(true);
  const [localFirstArmed, setLocalFirstArmed] = useState(false);
  const [localProgress, setLocalProgress] = useState("");
  const [localComputeEstimate, setLocalComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [localError, setLocalError] = useState("");
  const [serverError, setServerError] = useState("");
  const [localProvenance, setLocalProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [resultProvenance, setResultProvenance] = useState<ResultProvenance | null>(null);
  const localWorkerRef = useRef<LocalMlWorkerClient | null>(null);
  const localRunCoordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const localRequestRef = useRef<number | string | null>(null);
  const localMetricsRequestRef = useRef<number | string | null>(null);
  const localMetricsGenerationRef = useRef(0);
  const legacyMetricsControllerRef = useRef<AbortController | null>(null);
  const permutationRequestRef = useRef<number | string | null>(null);
  const permutationGenerationRef = useRef(0);
  const counterfactualRequestRef = useRef<number | string | null>(null);
  const counterfactualGenerationRef = useRef(0);
  const multiclassCounterfactualRequestRef = useRef<number | string | null>(null);
  const multiclassCounterfactualGenerationRef = useRef(0);
  const partialDependenceRequestRef = useRef<number | string | null>(null);
  const partialDependenceGenerationRef = useRef(0);
  const multiclassPdpRequestRef = useRef<number | string | null>(null);
  const multiclassPdpGenerationRef = useRef(0);
  const imbalanceRequestRef = useRef<number | string | null>(null);
  const imbalanceGenerationRef = useRef(0);
  const anomalyRequestRef = useRef<number | string | null>(null);
  const anomalyGenerationRef = useRef(0);
  const activeLearningRequestRef = useRef<number | string | null>(null);
  const activeLearningGenerationRef = useRef(0);
  const shapleyRequestRef = useRef<number | string | null>(null);
  const shapleyGenerationRef = useRef(0);
  const multiclassShapleyRequestRef = useRef<number | string | null>(null);
  const multiclassShapleyGenerationRef = useRef(0);
  const fittedCalibrationRequestRef = useRef<number | string | null>(null);
  const fittedCalibrationGenerationRef = useRef(0);
  const multiclassCalibrationRequestRef = useRef<number | string | null>(null);
  const multiclassCalibrationGenerationRef = useRef(0);
  const uploadedMulticlassRequestRef = useRef<number | string | null>(null);
  const uploadedMulticlassGenerationRef = useRef(0);
  const uploadedShapleyRequestRef = useRef<number | string | null>(null);
  const uploadedShapleyGenerationRef = useRef(0);
  const uploadedPdpRequestRef = useRef<number | string | null>(null);
  const uploadedPdpGenerationRef = useRef(0);
  const uploadedCfRequestRef = useRef<number | string | null>(null);
  const uploadedCfGenerationRef = useRef(0);
  const hyperparameterSearchRequestRef = useRef<number | string | null>(null);
  const hyperparameterSearchGenerationRef = useRef(0);
  const hyperparameterGridRequestRef = useRef<number | string | null>(null);
  const hyperparameterGridGenerationRef = useRef(0);
  const biasVarianceRequestRef = useRef<number | string | null>(null);
  const biasVarianceGenerationRef = useRef(0);
  const calibrationRequestRef = useRef<number | string | null>(null);
  const calibrationGenerationRef = useRef(0);
  const fairnessRequestRef = useRef<number | string | null>(null);
  const fairnessGenerationRef = useRef(0);
  const robustnessRequestRef = useRef<number | string | null>(null);
  const robustnessGenerationRef = useRef(0);
  const analysisRequestRef = useRef<number | string | null>(null);
  const analysisGenerationRef = useRef(0);
  const legacyAnalysisControllerRef = useRef<AbortController | null>(null);
  const legacyAnalysisPanelRef = useRef<AnalysisPanel | null>(null);
  const elbowAbortRef = useRef<AbortController | null>(null);
  const resultGenerationRef = useRef(0);
  const getLocalRunCoordinator = useCallback(() => {
    const worker = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
    return localRunCoordinatorRef.current ?? (localRunCoordinatorRef.current = new PyodideRunCoordinator(worker));
  }, []);
  const runCataloguedLocal = useCallback(<T,>(request: Record<string, unknown>, onProgress: (message: string) => void = setLocalProgress, moduleId = "classical-ml-workspace", onEstimate: (estimate: ComputeEstimate) => void = setLocalComputeEstimate) => {
    elbowAbortRef.current?.abort();
    elbowAbortRef.current = null;
    legacyMetricsControllerRef.current?.abort();
    legacyMetricsControllerRef.current = null;
    if (legacyAnalysisControllerRef.current) {
      legacyAnalysisControllerRef.current.abort();
      legacyAnalysisControllerRef.current = null;
      legacyAnalysisPanelRef.current = null;
    }
    setServerError("");
    setLocalComputeEstimate(null);
    return getLocalRunCoordinator().start<T>(request, onProgress, moduleId, onEstimate);
  }, [getLocalRunCoordinator]);
  const cancelLocalRequest = useCallback((runHandle: number | string | null) => {
    if (runHandle === null) return;
    if (typeof runHandle === "number") localWorkerRef.current?.cancel(runHandle);
    else void localRunCoordinatorRef.current?.cancel(runHandle);
  }, []);
  // Pre-load the pinned local runtime during idle time so the first local run is instant.
  // Skipped entirely on Save-Data or slow (2g/3g) connections.
  useEffect(() => {
    if (!localFirstMode) return;
    const connection = (navigator as Navigator & { connection?: { saveData?: boolean; effectiveType?: string } }).connection;
    if (connection?.saveData || connection?.effectiveType === "2g" || connection?.effectiveType === "3g") return;
    let idleId: number | undefined;
    let timer: number | undefined;
    const warm = () => { if (document.visibilityState === "visible") void getLocalRunCoordinator().warm(); };
    if (typeof window.requestIdleCallback === "function") idleId = window.requestIdleCallback(warm, { timeout: 4000 });
    else timer = window.setTimeout(warm, 2500);
    return () => {
      if (idleId !== undefined) window.cancelIdleCallback?.(idleId);
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [getLocalRunCoordinator, localFirstMode]);
  const [show3D, setShow3D] = useState(false);
  const [dataSource, setDataSource] = useState<DataSource>("synthetic");
  const [customPoints, setCustomPoints] = useState<CustomPoint[]>([]);
  const handleCustomPointsChange = useCallback((points: CustomPoint[]) => {
    resultGenerationRef.current++;
    analysisGenerationRef.current++;
    localMetricsGenerationRef.current++;
    legacyMetricsControllerRef.current?.abort();
    legacyMetricsControllerRef.current = null;
    if (localMetricsRequestRef.current !== null) {
      cancelLocalRequest(localMetricsRequestRef.current);
      localMetricsRequestRef.current = null;
    }
    elbowAbortRef.current?.abort();
    elbowAbortRef.current = null;
    legacyAnalysisControllerRef.current?.abort();
    legacyAnalysisControllerRef.current = null;
    legacyAnalysisPanelRef.current = null;
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
    }
    if (analysisRequestRef.current !== null) {
      cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
    }
    useAppStore.getState().setCustomDatasetId(null);
    setCustomPoints(points);
    setResult(null);
    setDpResult(null);
    setAnalysisLoading(false);
    setAnalysisError("");
    setLocalMetricsLoading(false);
    setLocalMetricsError("");
    setLocalMetricsProgress("");
    setResultProvenance(null);
    setLocalProvenance(null);
    setLocalError("");
    setLocalProgress("");
    setLoading(false);
    setLocalLoading(false);
  }, [cancelLocalRequest]);
  const [localCsvInput, setLocalCsvInput] = useState<LocalCsvRunInput | null>(null);
  const [localCsvMode, setLocalCsvMode] = useState(false);
  const [csvHandoff, setCsvHandoff] = useState<{ file: File; targetName: string; featureNames: string[] } | null>(null);
  useEffect(() => {
    const route = new URL(window.location.href);
    if (!route.searchParams.has("localCsvHandoff")) return;
    route.searchParams.delete("localCsvHandoff");
    window.history.replaceState(window.history.state, "", `${route.pathname}${route.search}${route.hash}`);
    let active = true;
    consumeCsvHandoff().then((handoff) => {
      if (!active) return;
      if (!handoff) {
        setLocalError("The local CSV handoff expired or could not be found. Return to Dataset Studio and send the file again.");
        return;
      }
      setCsvHandoff(handoff);
      const store = useAppStore.getState();
      store.setFamily("classification");
      store.setDatasetName("uploaded");
      store.setUploadedDatasetId(null);
      store.setCustomDatasetId(null);
      store.setAlgorithm("logistic-regression");
      setDataSource("upload");
      setLocalProgress("A one-time local CSV handoff was received. Confirm feature mapping in the upload panel before running.");
    }).catch(() => {
      if (active) setLocalError("The pending local CSV handoff could not be read. Reopen Dataset Studio and try the handoff again.");
    });
    return () => { active = false; };
  }, []);
  const previewConfigKey = JSON.stringify([
    family, algorithm, hyperparameters, datasetName, noise, nSamples, resolution,
    dataSource, uploadedDatasetId, customDatasetId, dataSource === "custom" ? customPoints : null,
  ]);
  const previousPreviewConfigKeyRef = useRef(previewConfigKey);
  const replayAutoFetchKeyRef = useRef<string | null>(null);
  const skipNextAutoRunRef = useRef(false);
  const localFirstSelection = useMemo(() => ({
    family, algorithm, datasetName, dataSource, hasUploadedDataset: Boolean(uploadedDatasetId),
    hasCustomDataset: Boolean(customDatasetId), nSamples, resolution, noise, hyperparameters,
  }), [family, algorithm, datasetName, dataSource, uploadedDatasetId, customDatasetId, nSamples, resolution, noise, hyperparameters]);
  const localFirstCandidate = isLocalFirstCandidate(localFirstSelection);
  const localFirstEligible = supportsLocalFirstRun(localFirstSelection);
  const localFirstLimitReason = localFirstCandidate ? localFirstRunLimitReason(localFirstSelection) : null;
  const hasMappedLocalCsv = dataSource === "upload" && localCsvInput !== null;
  const localCsvRunReason = hasMappedLocalCsv && family === "classification"
    ? localUploadedClassificationLimitReason({
      algorithm, hyperparameters, rowCount: localCsvInput.X.length,
      resolution, classCount: localCsvInput.classNames.length,
    })
    : localCsvInput && family !== "classification" ? "Local CSV computation currently supports classification only." : null;
  const localCsvRunEligible = hasMappedLocalCsv && family === "classification" && localCsvRunReason === null;
  const customPointClasses = [...new Set(customPoints.map((point) => point.label))].sort((left, right) => left - right);
  const localCustomPointsRunReason = dataSource === "custom" && family === "classification"
    ? localCustomPointsLimitReason({
      algorithm, hyperparameters, rowCount: customPoints.length, resolution,
      classCounts: customPointClasses.map((label) => customPoints.filter((point) => point.label === label).length),
    }) ?? (customPointClasses.some((label, index) => label !== index) ? "Draw one class 0 point and one class 1 point." : null)
    : "Local custom-point classification supports classification experiments only.";
  const localCustomPointsRunEligible = dataSource === "custom" && family === "classification" && localCustomPointsRunReason === null;
  const [activePanel, setActivePanel] = useState<AnalysisPanel | null>(null);
  const analysisPanelCloseRef = useRef<HTMLButtonElement | null>(null);
  const analysisPanelFocusReturnRef = useRef<HTMLElement | null>(null);
  const analysisPanelWasOpenRef = useRef(false);
  const analysisPanelWasMobileRef = useRef(false);
  useEffect(() => {
    if (activePanel !== "metrics" && legacyMetricsControllerRef.current) {
      legacyMetricsControllerRef.current.abort();
      legacyMetricsControllerRef.current = null;
      localMetricsGenerationRef.current++;
      setLocalMetricsLoading(false);
      setLocalMetricsProgress("Legacy FastAPI metrics request canceled.");
    }
  }, [activePanel]);
  useEffect(() => {
    if (legacyAnalysisControllerRef.current && legacyAnalysisPanelRef.current !== activePanel) {
      legacyAnalysisControllerRef.current.abort();
      legacyAnalysisControllerRef.current = null;
      legacyAnalysisPanelRef.current = null;
      analysisGenerationRef.current++;
      setAnalysisLoading(false);
      setAnalysisProgress("Legacy FastAPI analysis canceled.");
    }
  }, [activePanel]);
  useEffect(() => {
    if (activePanel !== "elbow") {
      elbowAbortRef.current?.abort();
      elbowAbortRef.current = null;
    }
  }, [activePanel]);
  useEffect(() => () => {
    analysisGenerationRef.current++;
    legacyMetricsControllerRef.current?.abort();
    legacyMetricsControllerRef.current = null;
    legacyAnalysisControllerRef.current?.abort();
    elbowAbortRef.current?.abort();
  }, []);
  const [showPointEditor, setShowPointEditor] = useState(false);
  const [explainResult, setExplainResult] = useState<ExplainPredictionResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [explainProgress, setExplainProgress] = useState("");
  const [explainError, setExplainError] = useState("");
  const [explainPoint, setExplainPoint] = useState<[number, number] | null>(null);
  const [explainProvenance, setExplainProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const explainRequestRef = useRef<number | string | null>(null);
  const explainGenerationRef = useRef(0);
  const [learningMode, setLearningMode] = useState(false);
  const [metricExplainTarget, setMetricExplainTarget] = useState<{ name: string; value: number } | null>(null);
  const [showWrongPredictions, setShowWrongPredictions] = useState(false);
  const [showMore, setShowMore] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasContainerRef = useRef<HTMLDivElement>(null);
  const [canvasViewport, setCanvasViewport] = useState({ width: 0, height: 0 });
  const { width: winW, height: winH } = useWindowSize();
  useEffect(() => {
    const isMobile = winW < 768;
    const wasOpen = analysisPanelWasOpenRef.current;
    if (activePanel && isMobile && (!wasOpen || !analysisPanelWasMobileRef.current)) {
      if (!wasOpen || !analysisPanelWasMobileRef.current) {
        analysisPanelFocusReturnRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      }
      requestAnimationFrame(() => analysisPanelCloseRef.current?.focus());
    } else if (!activePanel && wasOpen && analysisPanelWasMobileRef.current) {
      const returnTarget = analysisPanelFocusReturnRef.current;
      if (returnTarget?.isConnected && !returnTarget.hasAttribute("disabled")) returnTarget.focus();
      else canvasContainerRef.current?.focus();
      analysisPanelFocusReturnRef.current = null;
    }
    analysisPanelWasOpenRef.current = activePanel !== null;
    analysisPanelWasMobileRef.current = isMobile;
  }, [activePanel, winW]);
  useEffect(() => {
    if (!activePanel || winW >= 768) return;
    const handleMobileInspectorKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setActivePanel(null);
      }
    };
    document.addEventListener("keydown", handleMobileInspectorKeyDown);
    return () => document.removeEventListener("keydown", handleMobileInspectorKeyDown);
  }, [activePanel, winW]);

  useEffect(() => {
    const container = canvasContainerRef.current;
    if (!container) return;
    const setMeasuredSize = (width: number, height: number) => {
      const next = { width: Math.max(0, Math.round(width)), height: Math.max(0, Math.round(height)) };
      setCanvasViewport((current) => current.width === next.width && current.height === next.height ? current : next);
    };
    const observer = typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver((entries) => {
          const content = entries[0]?.contentRect;
          if (content) setMeasuredSize(content.width, content.height);
        });
    if (observer) {
      observer.observe(container);
      return () => observer.disconnect();
    }
    const measure = () => {
      const rect = container.getBoundingClientRect();
      const style = window.getComputedStyle(container);
      const horizontalPadding = Number.parseFloat(style.paddingLeft) + Number.parseFloat(style.paddingRight);
      const verticalPadding = Number.parseFloat(style.paddingTop) + Number.parseFloat(style.paddingBottom);
      setMeasuredSize(rect.width - horizontalPadding, rect.height - verticalPadding);
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [audienceMode]);

  const fetchPrediction = useCallback(async () => {
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
      setLocalLoading(false);
      setLocalProgress("Local preview superseded by a server-backed run.");
    }
    const generation = ++resultGenerationRef.current;
    setLoading(true);
    setServerError("");
    setResultProvenance(null);
    try {
      const base: Record<string, unknown> = { algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples };
      if (dataSource === "upload" && uploadedDatasetId) {
        base.session_id = uploadedDatasetId;
      } else if (dataSource === "custom" && customDatasetId) {
        base.session_id = customDatasetId;
      }
      if (dataSource === "upload" && localCsvInput && family !== "classification") {
        throw new Error("The current local CSV pilot supports classification only. Choose a classification algorithm or explicitly send a numeric target through the legacy server route.");
      }
      if (family === "classification") {
        if (dataSource === "upload" && localCsvInput) {
          throw new Error("Mapped CSV runs require the explicit Run locally action; CSV rows are not sent to the server run API.");
        }
        const next = await predictClassification(base as never);
        if (generation === resultGenerationRef.current) {
          setResult(next);
          setResultProvenance({ mode: "api-result", observedAt: new Date().toISOString(), algorithm, requestedDataset: datasetName, selectedSource: dataSource, sourceReference: dataSource === "upload" ? uploadedDatasetId : dataSource === "custom" ? customDatasetId : null, request: { hyperparameters, noise, n_samples: nSamples }, cacheHit: typeof (next as { cache_hit?: unknown }).cache_hit === "boolean" ? (next as { cache_hit: boolean }).cache_hit : null });
          setLocalProvenance(null);
          setLocalError("");
          setLocalProgress("");
        }
      } else if (family === "regression") {
        const next = await predictRegression(base as never);
        if (generation === resultGenerationRef.current) {
          setResult(next);
          setResultProvenance({ mode: "api-result", observedAt: new Date().toISOString(), algorithm, requestedDataset: datasetName, selectedSource: dataSource, sourceReference: dataSource === "upload" ? uploadedDatasetId : dataSource === "custom" ? customDatasetId : null, request: { hyperparameters, noise, n_samples: nSamples }, cacheHit: typeof (next as { cache_hit?: unknown }).cache_hit === "boolean" ? (next as { cache_hit: boolean }).cache_hit : null });
          setLocalProvenance(null);
          setLocalError("");
          setLocalProgress("");
        }
      } else if (family === "clustering") {
        const next = await predictClustering(base as never);
        if (generation === resultGenerationRef.current) {
          setResult(next);
          setResultProvenance({ mode: "api-result", observedAt: new Date().toISOString(), algorithm, requestedDataset: datasetName, selectedSource: dataSource, sourceReference: dataSource === "upload" ? uploadedDatasetId : dataSource === "custom" ? customDatasetId : null, request: { hyperparameters, noise, n_samples: nSamples }, cacheHit: typeof (next as { cache_hit?: unknown }).cache_hit === "boolean" ? (next as { cache_hit: boolean }).cache_hit : null });
          setLocalProvenance(null);
          setLocalError("");
          setLocalProgress("");
        }
      } else if (family === "dim-reduction") {
        const next = await reduceDimensions({ ...base, n_components: 2 } as never);
        if (generation === resultGenerationRef.current) {
          setResult(next);
          setResultProvenance({ mode: "api-result", observedAt: new Date().toISOString(), algorithm, requestedDataset: datasetName, selectedSource: dataSource, sourceReference: dataSource === "upload" ? uploadedDatasetId : dataSource === "custom" ? customDatasetId : null, request: { hyperparameters, noise, n_samples: nSamples }, cacheHit: typeof (next as { cache_hit?: unknown }).cache_hit === "boolean" ? (next as { cache_hit: boolean }).cache_hit : null });
          setLocalProvenance(null);
          setLocalError("");
          setLocalProgress("");
        }
      }
    } catch (err) {
      if (generation === resultGenerationRef.current) {
        if (dataSource === "upload" && localCsvInput) setLocalError(err instanceof Error ? err.message : "The local CSV run failed.");
        else setServerError(err instanceof Error ? err.message : "The legacy server run could not be completed.");
      }
    }
    finally {
      if (generation === resultGenerationRef.current) setLoading(false);
    }
  }, [family, algorithm, datasetName, hyperparameters, noise, nSamples, dataSource, uploadedDatasetId, customDatasetId, localCsvInput, cancelLocalRequest]);

  const runLocalCsvPreview = useCallback(async () => {
    if (!localCsvInput || !localCsvRunEligible || dataSource !== "upload" || family !== "classification") return;
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting the local CSV worker…");
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
    }
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const run = runCataloguedLocal<PredictionResponse>({
        operation: "uploaded-classification", algorithm: algorithm as LocalUploadedClassificationRequest["algorithm"],
        hyperparameters: Object.fromEntries(Object.entries(hyperparameters).filter((entry): entry is [string, number] => typeof entry[1] === "number")),
        X: localCsvInput.X, y: localCsvInput.y, feature_names: localCsvInput.featureNames, class_names: localCsvInput.classNames, resolution: Math.max(20, Math.min(120, resolution)),
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance(algorithm, hyperparameters, 0, localCsvInput.X.length, Math.max(20, Math.min(120, resolution)), output.provenance, guestUploadedCsvEvidenceDataset({ source_sha256: localCsvInput.sha256, feature_names: localCsvInput.featureNames, target_name: localCsvInput.targetName })));
        setLocalProgress(`Local run used ${localCsvInput.X.length} complete rows; ${localCsvInput.excludedRows} incomplete rows were excluded. CSV values stayed in this browser.`);
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) setLocalError(error instanceof Error ? error.message : "The local CSV run failed.");
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [localCsvInput, localCsvRunEligible, dataSource, family, algorithm, hyperparameters, resolution, runCataloguedLocal, cancelLocalRequest]);

  const runLocalCustomPointsPreview = useCallback(async () => {
    if (dataSource !== "custom" || family !== "classification" || !localCustomPointsRunEligible) return;
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting the local custom-points worker…");
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
    }
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const points = customPoints.map(({ x, y }) => [x, y]);
      const labels = customPoints.map(({ label }) => label);
      const run = runCataloguedLocal<PredictionResponse>({
        operation: "uploaded-classification",
        algorithm: algorithm as LocalUploadedClassificationRequest["algorithm"],
        hyperparameters: Object.fromEntries(Object.entries(hyperparameters).filter((entry): entry is [string, number] => typeof entry[1] === "number")),
        X: points, y: labels, feature_names: ["Feature 1", "Feature 2"],
        class_names: [...new Set(labels)].sort((left, right) => left - right).map((label) => `Class ${label}`), resolution: Math.max(20, Math.min(120, resolution)),
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance(algorithm, localClassificationParameters(algorithm, hyperparameters), 0, points.length, Math.max(20, Math.min(120, resolution)), output.provenance, guestCustomPointsEvidenceDataset({ source_X: points, source_y: labels })));
        setLocalProgress(`Local classifier used all ${points.length} plotted points. Point coordinates stayed in this browser.`);
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) setLocalError(error instanceof Error ? error.message : "The local custom-points run failed.");
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [dataSource, family, localCustomPointsRunEligible, customPoints, algorithm, hyperparameters, resolution, runCataloguedLocal, cancelLocalRequest]);

  const startLocalCustomPointsRun = useCallback(() => {
    if (!localCustomPointsRunEligible) return;
    setLocalFirstMode(true);
    setLocalFirstArmed(true);
    skipNextAutoRunRef.current = true;
    void runLocalCustomPointsPreview();
  }, [localCustomPointsRunEligible, runLocalCustomPointsPreview]);

  const startLocalCsvRun = useCallback(() => {
    if (!localCsvInput || !localCsvRunEligible) return;
    if (!localCsvMode) {
      skipNextAutoRunRef.current = true;
      setLocalCsvMode(true);
    }
    void runLocalCsvPreview();
  }, [localCsvInput, localCsvRunEligible, localCsvMode, runLocalCsvPreview]);

  const runLocalPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const run = runCataloguedLocal<LocalComputeResponse>({
        operation: "synthetic-classification",
        algorithm: "logistic-regression",
        dataset_name: datasetName,
        hyperparameters: { C: hyperparameters.C ?? 1 },
        noise,
        n_samples: nSamples,
        resolution,
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance("logistic-regression", { C: hyperparameters.C ?? 1 }, noise, nSamples, resolution, output.provenance));
        setLocalProgress("Local preview completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [datasetName, hyperparameters.C, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalRegressionPreview = useCallback(async () => {
    if (family !== "regression" || !["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"].includes(algorithm) || !["sine", "diabetes", "diabetes-full"].includes(datasetName) || dataSource !== "synthetic" || uploadedDatasetId || customDatasetId) return;
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local regression worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const effectiveNoise = datasetName === "sine" ? noise : 0;
      const run = runCataloguedLocal<RegressionResponse>({
        operation: "regression",
        algorithm: algorithm as "linear-regression" | "ridge" | "lasso" | "elastic-net" | "svr-linear" | "svr-rbf" | "svr-poly" | "decision-tree-regressor" | "knn-regressor" | "random-forest-regressor" | "gradient-boosting-regressor" | "gaussian-process-regressor" | "mlp-regressor",
        dataset_name: datasetName as "sine" | "diabetes" | "diabetes-full",
        hyperparameters: ["ridge", "lasso"].includes(algorithm) ? { alpha: hyperparameters.alpha ?? 1 } : algorithm === "gaussian-process-regressor" ? { alpha: hyperparameters.alpha ?? 0.01 } : algorithm === "mlp-regressor" ? { hidden_layer_sizes: hyperparameters.hidden_layer_sizes ?? 100 } : algorithm === "elastic-net" ? { alpha: hyperparameters.alpha ?? 1, l1_ratio: hyperparameters.l1_ratio ?? 0.5 } : ["svr-linear", "svr-rbf"].includes(algorithm) ? { C: hyperparameters.C ?? 1 } : algorithm === "svr-poly" ? { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 } : algorithm === "decision-tree-regressor" ? { max_depth: hyperparameters.max_depth ?? 5 } : algorithm === "knn-regressor" ? { n_neighbors: hyperparameters.n_neighbors ?? 5 } : ["random-forest-regressor", "gradient-boosting-regressor"].includes(algorithm) ? { n_estimators: hyperparameters.n_estimators ?? 100 } : {},
        noise: effectiveNoise,
        n_samples: nSamples,
        resolution,
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance(algorithm, ["ridge", "lasso"].includes(algorithm) ? { alpha: hyperparameters.alpha ?? 1 } : algorithm === "gaussian-process-regressor" ? { alpha: hyperparameters.alpha ?? 0.01 } : algorithm === "mlp-regressor" ? { hidden_layer_sizes: hyperparameters.hidden_layer_sizes ?? 100 } : algorithm === "elastic-net" ? { alpha: hyperparameters.alpha ?? 1, l1_ratio: hyperparameters.l1_ratio ?? 0.5 } : ["svr-linear", "svr-rbf"].includes(algorithm) ? { C: hyperparameters.C ?? 1 } : algorithm === "svr-poly" ? { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 } : algorithm === "decision-tree-regressor" ? { max_depth: hyperparameters.max_depth ?? 5 } : algorithm === "knn-regressor" ? { n_neighbors: hyperparameters.n_neighbors ?? 5 } : ["random-forest-regressor", "gradient-boosting-regressor"].includes(algorithm) ? { n_estimators: hyperparameters.n_estimators ?? 100 } : {}, datasetName === "sine" ? noise : 0, nSamples, resolution, output.provenance, datasetName === "sine" ? "synthetic sine" : `sklearn ${datasetName}`));
        setLocalProgress(`Local ${algorithm === "decision-tree-regressor" ? "Decision Tree Regressor" : algorithm === "svr-linear" ? "Linear SVR" : algorithm === "svr-rbf" ? "RBF SVR" : algorithm === "svr-poly" ? "Polynomial SVR" : algorithm === "random-forest-regressor" ? "Random Forest Regressor" : algorithm === "gradient-boosting-regressor" ? "Gradient Boosting Regressor" : algorithm === "gaussian-process-regressor" ? "Gaussian Process Regressor" : algorithm === "mlp-regressor" ? "MLP Regressor" : algorithm} preview completed.`);
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [family, algorithm, hyperparameters.alpha, hyperparameters.l1_ratio, hyperparameters.C, hyperparameters.degree, hyperparameters.max_depth, hyperparameters.n_neighbors, hyperparameters.n_estimators, hyperparameters.hidden_layer_sizes, datasetName, dataSource, uploadedDatasetId, customDatasetId, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalDimReductionPreview = useCallback(async () => {
    if (family !== "dim-reduction" || !["pca", "tsne", "umap", "isomap", "lda"].includes(algorithm)
      || dataSource !== "synthetic" || uploadedDatasetId || customDatasetId) return;
    const parameters: Record<string, number> = algorithm === "tsne" ? { perplexity: hyperparameters.perplexity ?? 30 }
      : ["umap", "isomap"].includes(algorithm) ? { n_neighbors: hyperparameters.n_neighbors ?? (algorithm === "umap" ? 15 : 5) } : {};
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local dimensionality-reduction worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const request: LocalDimReductionRequest = {
        operation: "dim-reduction",
        algorithm: algorithm as LocalDimReductionRequest["algorithm"],
        dataset_name: datasetName,
        hyperparameters: parameters,
        n_components: 2,
        noise,
        n_samples: nSamples,
      };
      const run = runCataloguedLocal<DimReductionResponse>(request as unknown as Record<string, unknown>, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance(algorithm, parameters, noise, nSamples, resolution, output.provenance, `built-in ${datasetName}`, 2));
        setLocalProgress(output.result.info.fallback
          ? `${algorithm} used the explicitly reported ${output.result.info.fallback} fallback.`
          : `Local ${algorithm} embedding completed for ${output.result.points.X.length} rows.`);
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) setLocalError(error instanceof Error ? error.message : String(error));
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [family, algorithm, hyperparameters.perplexity, hyperparameters.n_neighbors, dataSource, uploadedDatasetId, customDatasetId, datasetName, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalKMeansPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress(`Starting local ${algorithm} worker…`);
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const clusteringRequest: LocalClusteringRequest = {
        operation: "clustering",
        algorithm: algorithm as LocalClusteringRequest["algorithm"],
        dataset_name: datasetName as LocalClusteringRequest["dataset_name"],
        hyperparameters: algorithm === "dbscan"
          ? { eps: hyperparameters.eps ?? 0.5, min_samples: hyperparameters.min_samples ?? 5 }
          : { n_clusters: hyperparameters.n_clusters ?? 3 },
        noise,
        n_samples: nSamples,
        resolution,
      };
      const legacyKMeansRequest: LocalLegacyKMeansRequest = {
        algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: hyperparameters.n_clusters ?? 3 },
        noise, n_samples: nSamples, resolution,
      };
      const run = runCataloguedLocal<LocalComputeResponse>((algorithm === "kmeans" && datasetName === "blobs" ? legacyKMeansRequest : clusteringRequest) as unknown as Record<string, unknown>, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance(algorithm, clusteringRequest.hyperparameters, noise, nSamples, resolution, output.provenance, `built-in ${datasetName}`));
        setLocalProgress(`Local ${algorithm} preview completed.`);
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [algorithm, datasetName, hyperparameters.n_clusters, hyperparameters.eps, hyperparameters.min_samples, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalGaussianNBPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local Gaussian Naive Bayes worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const run = runCataloguedLocal<LocalComputeResponse>({
        operation: "visualization",
        algorithm: "gaussian-nb",
        dataset_name: "blobs",
        hyperparameters: { var_smoothing: hyperparameters.var_smoothing ?? 1e-9 },
        noise,
        n_samples: nSamples,
        resolution,
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance("gaussian-nb", { var_smoothing: hyperparameters.var_smoothing ?? 1e-9 }, noise, nSamples, resolution, output.provenance));
        setLocalProgress("Local Gaussian Naive Bayes preview completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [hyperparameters.var_smoothing, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalKNNPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local KNN worker...");
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const run = runCataloguedLocal<LocalComputeResponse>({
        operation: "visualization",
        algorithm: "knn",
        dataset_name: "blobs",
        hyperparameters: { n_neighbors: hyperparameters.n_neighbors ?? 5 },
        noise,
        n_samples: nSamples,
        resolution,
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance("knn", { n_neighbors: hyperparameters.n_neighbors ?? 5 }, noise, nSamples, resolution, output.provenance));
        setLocalProgress("Local KNN preview completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [hyperparameters.n_neighbors, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalDecisionTreePreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local decision-tree worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const run = runCataloguedLocal<LocalComputeResponse>({
        operation: "visualization",
        algorithm: "decision-tree",
        dataset_name: "blobs",
        hyperparameters: { max_depth: hyperparameters.max_depth ?? 5 },
        noise,
        n_samples: nSamples,
        resolution,
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance("decision-tree", { max_depth: hyperparameters.max_depth ?? 5 }, noise, nSamples, resolution, output.provenance));
        setLocalProgress("Local decision-tree preview completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [hyperparameters.max_depth, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalRandomForestPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local Random Forest worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const run = runCataloguedLocal<LocalComputeResponse>({
        operation: "visualization",
        algorithm: "random-forest",
        dataset_name: "blobs",
        hyperparameters: { n_estimators: hyperparameters.n_estimators ?? 100 },
        noise,
        n_samples: nSamples,
        resolution,
      }, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance("random-forest", { n_estimators: hyperparameters.n_estimators ?? 100 }, noise, nSamples, resolution, output.provenance));
        setLocalProgress("Local Random Forest preview completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [hyperparameters.n_estimators, noise, nSamples, resolution, runCataloguedLocal]);

  const runLocalClassificationPreview = useCallback(async () => {
    const isBuiltinDataset = isLocalBuiltinClassificationDataset(datasetName);
    if (dataSource !== "synthetic" || uploadedDatasetId || customDatasetId
      || (!isBuiltinDataset && !isLocalSyntheticClassificationDataset(datasetName))) return;
    const classifierParameters: Record<string, Record<string, number>> = {
      "logistic-regression": { C: hyperparameters.C ?? 1 },
      knn: { n_neighbors: hyperparameters.n_neighbors ?? 5 },
      "decision-tree": { max_depth: hyperparameters.max_depth ?? 5 },
      "rbf-svm": { C: hyperparameters.C ?? 1 },
      "linear-svm": { C: hyperparameters.C ?? 1 },
      "poly-svm": { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 },
      "random-forest": { n_estimators: hyperparameters.n_estimators ?? 100 },
      "extra-trees": { n_estimators: hyperparameters.n_estimators ?? 100 },
      adaboost: { n_estimators: hyperparameters.n_estimators ?? 50 },
      "gradient-boosting": { n_estimators: hyperparameters.n_estimators ?? 100 },
      "gaussian-nb": { var_smoothing: hyperparameters.var_smoothing ?? 1e-9 },
      qda: { reg_param: hyperparameters.reg_param ?? 0.01 },
      "gp-classifier": { length_scale: hyperparameters.length_scale ?? 1 },
      perceptron: { alpha: hyperparameters.alpha ?? 0.0001 },
      mlp: { hidden_layer_sizes: hyperparameters.hidden_layer_sizes ?? 100 },
    };
    if (family === "dim-reduction" && dataSource === "synthetic" && !uploadedDatasetId && !customDatasetId
      && ["pca", "tsne", "umap", "isomap", "lda"].includes(algorithm)) {
      const reducerParameters = algorithm === "tsne" ? { perplexity: hyperparameters.perplexity ?? 30 }
        : ["umap", "isomap"].includes(algorithm) ? { n_neighbors: hyperparameters.n_neighbors ?? (algorithm === "umap" ? 15 : 5) } : {};
      return {
        family: "dim-reduction",
        algorithm: algorithm as Extract<GuestRunConfig, { family: "dim-reduction" }>["algorithm"],
        dataset_name: datasetName as Extract<GuestRunConfig, { family: "dim-reduction" }>["dataset_name"],
        hyperparameters: reducerParameters,
        n_components: 2,
        noise,
        n_samples: nSamples,
        resolution,
        seed: 42,
      };
    }
    if (family === "clustering" && ["kmeans", "dbscan", "agglomerative", "gmm", "spectral"].includes(algorithm) && isLocalDimReductionDataset(datasetName)
      && dataSource === "synthetic" && !uploadedDatasetId && !customDatasetId) {
      const clusteringParameters = algorithm === "dbscan"
        ? { eps: hyperparameters.eps ?? 0.5, min_samples: hyperparameters.min_samples ?? 5 }
        : { n_clusters: hyperparameters.n_clusters ?? 3 };
      return {
        family: "clustering",
        algorithm: algorithm as Extract<GuestRunConfig, { family: "clustering" }> ["algorithm"],
        dataset_name: datasetName as Extract<GuestRunConfig, { family: "clustering" }> ["dataset_name"],
        hyperparameters: clusteringParameters,
        noise,
        n_samples: nSamples,
        resolution,
        seed: 42,
      };
    }
    if (family !== "classification" || (!isBuiltinDataset && !isLocalSyntheticClassificationDataset(datasetName))) return;
    const params = classifierParameters[algorithm];
    if (!params) return;
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress(`Starting local ${algorithm} worker…`);
    const generation = ++resultGenerationRef.current;
    let requestId: number | string | null = null;
    try {
      const request = {
        operation: isBuiltinDataset ? "builtin-classification" : "synthetic-classification",
        algorithm: algorithm as LocalSyntheticClassificationRequest["algorithm"],
        dataset_name: datasetName, hyperparameters: params, noise: isBuiltinDataset ? 0 : noise, n_samples: nSamples, resolution,
      };
      const run = runCataloguedLocal<LocalComputeResponse>(request as unknown as Record<string, unknown>, setLocalProgress);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === resultGenerationRef.current) {
        setResult(output.result);
        setLocalProvenance(output.provenance);
        setResultProvenance(makeLocalResultProvenance(algorithm, params, isBuiltinDataset ? 0 : noise, nSamples, resolution, output.provenance,
          isBuiltinDataset ? `scikit-learn ${datasetName} (registered built-in)` : `synthetic ${datasetName}`));
        setLocalProgress(`Local ${algorithm} preview completed.`);
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLocalError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalLoading(false);
      }
    }
  }, [family, algorithm, datasetName, dataSource, uploadedDatasetId, customDatasetId, hyperparameters, noise, nSamples, resolution, runCataloguedLocal]);

  const cancelLocalPreview = useCallback(() => {
    if (localRequestRef.current !== null) {
      resultGenerationRef.current++;
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
    }
    setLocalLoading(false);
    setLocalProgress("Local run canceled.");
  }, [cancelLocalRequest]);

  const runLocalForCurrentConfig = useCallback(() => {
    if (dataSource === "custom" && family === "classification") {
      void runLocalCustomPointsPreview();
    } else if (family === "dim-reduction") {
      void runLocalDimReductionPreview();
    } else if (family === "regression") {
      void runLocalRegressionPreview();
    } else if (family === "clustering") {
      void runLocalKMeansPreview();
    } else if (family === "classification" && isLocalBuiltinClassificationDataset(datasetName)) {
      void runLocalClassificationPreview();
    } else if (family === "classification" && !["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"].includes(algorithm)) {
      void runLocalClassificationPreview();
    } else if (algorithm === "gaussian-nb") {
      void runLocalGaussianNBPreview();
    } else if (algorithm === "decision-tree") {
      void runLocalDecisionTreePreview();
    } else if (algorithm === "knn") {
      void runLocalKNNPreview();
    } else if (algorithm === "random-forest") {
      void runLocalRandomForestPreview();
    } else if (family === "classification" && algorithm === "logistic-regression") {
      void runLocalPreview();
    }
  }, [family, algorithm, datasetName, dataSource, runLocalCustomPointsPreview, runLocalDimReductionPreview, runLocalRegressionPreview, runLocalKMeansPreview, runLocalClassificationPreview, runLocalGaussianNBPreview, runLocalDecisionTreePreview, runLocalKNNPreview, runLocalRandomForestPreview, runLocalPreview]);

  const startLocalFirstRun = useCallback(() => {
    setLocalFirstMode(true);
    setLocalFirstArmed(true);
  }, []);

  const startServerRun = useCallback(() => {
    if (localFirstMode) {
      skipNextAutoRunRef.current = true;
      setLocalFirstMode(false);
    }
    setLocalFirstArmed(false);
    void fetchPrediction();
  }, [fetchPrediction, localFirstMode]);

  useLayoutEffect(() => {
    if (previousPreviewConfigKeyRef.current === previewConfigKey) return;
    previousPreviewConfigKeyRef.current = previewConfigKey;
    // A restored guest configuration bypasses the normal result-clearing path,
    // but it must still invalidate requests started for the previous config.
    legacyMetricsControllerRef.current?.abort();
    legacyMetricsControllerRef.current = null;
    localMetricsGenerationRef.current++;
    elbowAbortRef.current?.abort();
    elbowAbortRef.current = null;
    legacyAnalysisControllerRef.current?.abort();
    legacyAnalysisControllerRef.current = null;
    legacyAnalysisPanelRef.current = null;
    analysisGenerationRef.current++;
    if (analysisRequestRef.current !== null) {
      cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
    }
    if (localMetricsRequestRef.current !== null) {
      cancelLocalRequest(localMetricsRequestRef.current);
      localMetricsRequestRef.current = null;
    }
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
    }
    explainGenerationRef.current++;
    if (explainRequestRef.current !== null) {
      cancelLocalRequest(explainRequestRef.current);
      explainRequestRef.current = null;
    }
    permutationGenerationRef.current++;
    if (permutationRequestRef.current !== null) {
      cancelLocalRequest(permutationRequestRef.current);
      permutationRequestRef.current = null;
    }
    counterfactualGenerationRef.current++;
    if (counterfactualRequestRef.current !== null) {
      cancelLocalRequest(counterfactualRequestRef.current);
      counterfactualRequestRef.current = null;
    }
    multiclassCounterfactualGenerationRef.current++;
    if (multiclassCounterfactualRequestRef.current !== null) {
      cancelLocalRequest(multiclassCounterfactualRequestRef.current);
      multiclassCounterfactualRequestRef.current = null;
    }
    uploadedMulticlassGenerationRef.current++;
    if (uploadedMulticlassRequestRef.current !== null) {
      cancelLocalRequest(uploadedMulticlassRequestRef.current);
      uploadedMulticlassRequestRef.current = null;
    }
    uploadedShapleyGenerationRef.current++;
    if (uploadedShapleyRequestRef.current !== null) {
      cancelLocalRequest(uploadedShapleyRequestRef.current);
      uploadedShapleyRequestRef.current = null;
    }
    uploadedPdpGenerationRef.current++;
    if (uploadedPdpRequestRef.current !== null) {
      cancelLocalRequest(uploadedPdpRequestRef.current);
      uploadedPdpRequestRef.current = null;
    }
    uploadedCfGenerationRef.current++;
    if (uploadedCfRequestRef.current !== null) {
      cancelLocalRequest(uploadedCfRequestRef.current);
      uploadedCfRequestRef.current = null;
    }
    partialDependenceGenerationRef.current++;
    if (partialDependenceRequestRef.current !== null) {
      cancelLocalRequest(partialDependenceRequestRef.current);
      partialDependenceRequestRef.current = null;
    }
    multiclassPdpGenerationRef.current++;
    if (multiclassPdpRequestRef.current !== null) {
      cancelLocalRequest(multiclassPdpRequestRef.current);
      multiclassPdpRequestRef.current = null;
    }
    imbalanceGenerationRef.current++;
    if (imbalanceRequestRef.current !== null) {
      cancelLocalRequest(imbalanceRequestRef.current);
      imbalanceRequestRef.current = null;
    }
    hyperparameterSearchGenerationRef.current++;
    if (hyperparameterSearchRequestRef.current !== null) {
      cancelLocalRequest(hyperparameterSearchRequestRef.current);
      hyperparameterSearchRequestRef.current = null;
    }
    calibrationGenerationRef.current++;
    if (calibrationRequestRef.current !== null) {
      cancelLocalRequest(calibrationRequestRef.current);
      calibrationRequestRef.current = null;
    }
    fairnessGenerationRef.current++;
    if (fairnessRequestRef.current !== null) {
      cancelLocalRequest(fairnessRequestRef.current);
      fairnessRequestRef.current = null;
    }
    robustnessGenerationRef.current++;
    if (robustnessRequestRef.current !== null) {
      cancelLocalRequest(robustnessRequestRef.current);
      robustnessRequestRef.current = null;
    }
    setAnalysisLoading(false);
    setLocalMetricsLoading(false);
    setLocalLoading(false);
    setExplainLoading(false);
    setPermutationLoading(false);
    setCalibrationLoading(false);
    setFairnessLoading(false);
    setRobustnessLoading(false);
    if (replayAutoFetchKeyRef.current === previewConfigKey) return;
    replayAutoFetchKeyRef.current = null;
    resultGenerationRef.current++;
    setResult(null);
    setClassMetrics(null);
    setClassMetricsLocal(false);
    setRegMetrics(null);
    setRegMetricsLocal(false);
    setClustMetrics(null);
    setCvResult(null);
    setLcResult(null);
    setCoefResult(null);
    setCoefLocal(false);
    setAnalysisError("");
    setAnalysisProgress("");
    setExplainResult(null);
    setExplainError("");
    setExplainProgress("");
    setExplainPoint(null);
    setExplainProvenance(null);
    setLocalHeldoutMetrics(null);
    setLocalMetricsError("");
    setLocalMetricsProgress("");
    setPermutationImportance(null);
    setPermutationProvenance(null);
    setPermutationError("");
    setPermutationProgress("");
    setCounterfactualResult(null);
    setCounterfactualProvenance(null);
    setCounterfactualError("");
    setCounterfactualProgress("");
    setMulticlassCounterfactualResult(null);
    setMulticlassCounterfactualProvenance(null);
    setMulticlassCounterfactualError("");
    setMulticlassCounterfactualProgress("");
    setUploadedMulticlassResult(null);
    setUploadedMulticlassProvenance(null);
    setUploadedMulticlassError("");
    setUploadedMulticlassProgress("");
    setUploadedShapleyResult(null);
    setUploadedShapleyProvenance(null);
    setUploadedShapleyError("");
    setUploadedShapleyProgress("");
    setUploadedPdpResult(null);
    setUploadedPdpProvenance(null);
    setUploadedPdpError("");
    setUploadedPdpProgress("");
    setUploadedCfResult(null);
    setUploadedCfProvenance(null);
    setUploadedCfError("");
    setUploadedCfProgress("");
    setPartialDependenceResult(null);
    setPartialDependenceProvenance(null);
    setPartialDependenceError("");
    setPartialDependenceProgress("");
    setMulticlassPdpResult(null);
    setMulticlassPdpProvenance(null);
    setMulticlassPdpError("");
    setMulticlassPdpProgress("");
    setImbalanceResult(null);
    setImbalanceProvenance(null);
    setImbalanceError("");
    setImbalanceProgress("");
    setHyperparameterSearchResult(null);
    setHyperparameterSearchProvenance(null);
    setHyperparameterSearchError("");
    setHyperparameterGridResult(null);
    setHyperparameterGridProvenance(null);
    setHyperparameterGridError("");
    setBiasVarianceResult(null);
    setBiasVarianceProvenance(null);
    setBiasVarianceError("");
    setHyperparameterSearchProgress("");
    setCalibrationResult(null);
    setCalibrationProvenance(null);
    setCalibrationError("");
    setCalibrationProgress("");
    setFairnessResult(null);
    setFairnessProvenance(null);
    setFairnessError("");
    setFairnessProgress("");
    setRobustnessResult(null);
    setRobustnessProvenance(null);
    setRobustnessError("");
    setRobustnessProgress("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalError("");
    setLoading(false);
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
      setLocalLoading(false);
      setLocalProgress("Local preview superseded by updated settings.");
    } else {
      setLocalProgress("");
    }
  }, [previewConfigKey, cancelLocalRequest]);

  useEffect(() => () => {
    if (typeof localRequestRef.current === "string") void localRunCoordinatorRef.current?.cancel(localRequestRef.current);
    localWorkerRef.current?.dispose();
  }, []);

  const runLegacyAnalysis = useCallback(async <T,>(
    panel: AnalysisPanel,
    label: string,
    request: (signal: AbortSignal) => Promise<T>,
    onSuccess: (value: T) => void,
  ) => {
    legacyAnalysisControllerRef.current?.abort();
    const generation = ++analysisGenerationRef.current;
    if (analysisRequestRef.current !== null) {
      cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
    }
    setAnalysisError("");
    setAnalysisProgress(`Running the explicitly selected legacy FastAPI ${label}…`);
    setAnalysisLoading(true);
    const controller = new AbortController();
    legacyAnalysisControllerRef.current = controller;
    legacyAnalysisPanelRef.current = panel;
    setActivePanel(panel);
    try {
      const value = await request(controller.signal);
      if (generation === analysisGenerationRef.current) {
        onSuccess(value);
        setAnalysisProgress(`Legacy FastAPI ${label} completed.`);
      }
    } catch (error) {
      if (!controller.signal.aborted && generation === analysisGenerationRef.current) {
        setAnalysisProgress(`Legacy FastAPI ${label} failed.`);
        setAnalysisError(error instanceof Error ? error.message : `The legacy ${label} request could not be completed.`);
      }
    } finally {
      if (legacyAnalysisControllerRef.current === controller) {
        legacyAnalysisControllerRef.current = null;
        legacyAnalysisPanelRef.current = null;
      }
      if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
    }
  }, [cancelLocalRequest]);

  const fetchClassMetrics = useCallback(async () => {
    const localMetricClassifiers = ["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron"];
    const localMetricDatasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"];
    if (localFirstMode && (!localFirstEligible || !localMetricClassifiers.includes(algorithm) || !localMetricDatasets.includes(datasetName))) {
      setClassMetrics(null);
      setClassMetricsLocal(false);
      setLocalMetricsError("Local classification metrics support the nine seeded synthetic datasets and 13 bounded classifiers. Select Run with server explicitly to use the API for other cases.");
      setActivePanel("metrics");
      return;
    }
    if (localFirstMode && localFirstEligible && localMetricClassifiers.includes(algorithm) && localMetricDatasets.includes(datasetName)) {
      legacyMetricsControllerRef.current?.abort();
      legacyMetricsControllerRef.current = null;
      const generation = ++localMetricsGenerationRef.current;
      let requestId: number | string | null = null;
      const localHyperparameters = localClassificationParameters(algorithm, hyperparameters);
      setClassMetrics(null);
      setClassMetricsLocal(false);
      setLocalMetricsError("");
      setLocalMetricsLoading(true);
      setLocalMetricsProgress("Starting local stratified classification evaluation…");
      setActivePanel("metrics");
      try {
        const run = runCataloguedLocal<ClassificationMetrics>({
          operation: "classification-metrics",
          algorithm: algorithm as LocalClassificationMetricsRequest["algorithm"],
          dataset_name: datasetName as LocalClassificationMetricsRequest["dataset_name"],
          hyperparameters: localHyperparameters,
          noise,
          n_samples: nSamples,
        }, (message) => {
          if (generation === localMetricsGenerationRef.current) setLocalMetricsProgress(message);
        });
        requestId = run.requestId;
        localMetricsRequestRef.current = requestId;
        const output = await run.promise;
        if (generation === localMetricsGenerationRef.current) {
          setClassMetrics(output.result);
          setClassMetricsLocal(true);
          setLocalMetricsProgress(`Local stratified classification metrics completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === localMetricsGenerationRef.current) {
          setLocalMetricsError(error instanceof Error ? error.message : String(error));
          setActivePanel("metrics");
        }
      } finally {
        if (requestId === null || localMetricsRequestRef.current === requestId) {
          localMetricsRequestRef.current = null;
          if (generation === localMetricsGenerationRef.current) setLocalMetricsLoading(false);
        }
      }
      return;
    }
    legacyMetricsControllerRef.current?.abort();
    legacyMetricsControllerRef.current = null;
    const generation = ++localMetricsGenerationRef.current;
    if (localMetricsRequestRef.current !== null) cancelLocalRequest(localMetricsRequestRef.current);
    localMetricsRequestRef.current = null;
    setClassMetrics(null);
    setClassMetricsLocal(false);
    setLocalMetricsError("");
    setLocalMetricsProgress("Running classification metrics through the explicitly selected legacy FastAPI path…");
    setLocalMetricsLoading(true);
    setActivePanel("metrics");
    const controller = new AbortController();
    legacyMetricsControllerRef.current = controller;
    try {
      const data = await getClassificationMetrics({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }, controller.signal);
      if (generation === localMetricsGenerationRef.current) {
        setClassMetrics(data);
        setLocalMetricsProgress("Legacy FastAPI classification metrics completed.");
        setActivePanel("metrics");
      }
    } catch (err) {
      if (!controller.signal.aborted && generation === localMetricsGenerationRef.current) {
        setLocalMetricsProgress("Legacy FastAPI classification metrics failed.");
        setLocalMetricsError(err instanceof Error ? err.message : "The legacy classification metrics request could not be completed.");
      }
    } finally {
      if (legacyMetricsControllerRef.current === controller) legacyMetricsControllerRef.current = null;
      if (generation === localMetricsGenerationRef.current) setLocalMetricsLoading(false);
    }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstEligible, runCataloguedLocal, cancelLocalRequest]);

  const fetchRegMetrics = useCallback(async () => {
    if (localFirstMode && (!localFirstEligible || !["sine", "diabetes", "diabetes-full"].includes(datasetName))) {
      setRegMetrics(null);
      setRegMetricsLocal(false);
      setLocalMetricsError("Local regression metrics support the seeded sine and bundled Diabetes datasets. Select Run with server explicitly for other cases.");
      setActivePanel("metrics");
      return;
    }
    if (localFirstMode && localFirstEligible && ["sine", "diabetes", "diabetes-full"].includes(datasetName)) {
      legacyMetricsControllerRef.current?.abort();
      legacyMetricsControllerRef.current = null;
      const generation = ++localMetricsGenerationRef.current;
      let requestId: number | string | null = null;
      setRegMetrics(null);
      setRegMetricsLocal(false);
      setLocalMetricsError("");
      setLocalMetricsLoading(true);
      setLocalMetricsProgress("Starting local five-fold regression evaluation…");
      try {
        const localHyperparameters: Record<string, number> = algorithm === "ridge" || algorithm === "lasso"
          ? { alpha: hyperparameters.alpha ?? 1 }
          : algorithm === "gaussian-process-regressor" ? { alpha: hyperparameters.alpha ?? 0.01 }
            : algorithm === "mlp-regressor" ? { hidden_layer_sizes: hyperparameters.hidden_layer_sizes ?? 100 }
              : algorithm === "elastic-net" ? { alpha: hyperparameters.alpha ?? 1, l1_ratio: hyperparameters.l1_ratio ?? 0.5 }
                : ["svr-linear", "svr-rbf"].includes(algorithm) ? { C: hyperparameters.C ?? 1 }
                  : algorithm === "svr-poly" ? { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 }
                    : algorithm === "decision-tree-regressor" ? { max_depth: hyperparameters.max_depth ?? 5 }
                      : algorithm === "knn-regressor" ? { n_neighbors: hyperparameters.n_neighbors ?? 5 }
                        : ["random-forest-regressor", "gradient-boosting-regressor"].includes(algorithm) ? { n_estimators: hyperparameters.n_estimators ?? 100 } : {};
        const run = runCataloguedLocal<RegressionMetricsResponse>({
          operation: "regression-metrics",
          algorithm: algorithm as LocalRegressionRequest["algorithm"],
          dataset_name: datasetName as LocalRegressionRequest["dataset_name"],
          hyperparameters: localHyperparameters,
          noise: datasetName === "sine" ? noise : 0,
          n_samples: nSamples,
        }, (message) => {
          if (generation === localMetricsGenerationRef.current) setLocalMetricsProgress(message);
        });
        requestId = run.requestId;
        localMetricsRequestRef.current = requestId;
        const output = await run.promise;
        if (generation === localMetricsGenerationRef.current) {
          setRegMetrics(output.result);
          setRegMetricsLocal(true);
          setLocalMetricsProgress(`Local five-fold regression metrics completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
          setActivePanel("metrics");
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === localMetricsGenerationRef.current) {
          setLocalMetricsError(error instanceof Error ? error.message : String(error));
          setActivePanel("metrics");
        }
      } finally {
        if (requestId === null || localMetricsRequestRef.current === requestId) {
          localMetricsRequestRef.current = null;
          if (generation === localMetricsGenerationRef.current) setLocalMetricsLoading(false);
        }
      }
      return;
    }
    legacyMetricsControllerRef.current?.abort();
    legacyMetricsControllerRef.current = null;
    const generation = ++localMetricsGenerationRef.current;
    if (localMetricsRequestRef.current !== null) cancelLocalRequest(localMetricsRequestRef.current);
    localMetricsRequestRef.current = null;
    setRegMetrics(null);
    setRegMetricsLocal(false);
    setLocalMetricsError("");
    setLocalMetricsProgress("Running regression metrics through the explicitly selected legacy FastAPI path…");
    setLocalMetricsLoading(true);
    setActivePanel("metrics");
    const controller = new AbortController();
    legacyMetricsControllerRef.current = controller;
    try {
      const data = await getRegressionMetrics({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }, controller.signal);
      if (generation === localMetricsGenerationRef.current) {
        setRegMetrics(data);
        setLocalMetricsProgress("Legacy FastAPI regression metrics completed.");
        setActivePanel("metrics");
      }
    } catch (err) {
      if (!controller.signal.aborted && generation === localMetricsGenerationRef.current) {
        setLocalMetricsProgress("Legacy FastAPI regression metrics failed.");
        setLocalMetricsError(err instanceof Error ? err.message : "The legacy regression metrics request could not be completed.");
      }
    } finally {
      if (legacyMetricsControllerRef.current === controller) legacyMetricsControllerRef.current = null;
      if (generation === localMetricsGenerationRef.current) setLocalMetricsLoading(false);
    }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstEligible, runCataloguedLocal, cancelLocalRequest]);

  const fetchClustMetrics = useCallback(async () => {
    if (result && "metrics" in result) {
      setClustMetrics((result as ClusteringResponse).metrics);
      setActivePanel("metrics");
    }
  }, [result]);

  const fetchCV = useCallback(async () => {
    if (localFirstMode) {
      const folds = 5;
      const reason = localClassificationCrossValidationLimitReason(localFirstSelection, folds);
      if (reason) {
        analysisGenerationRef.current++;
        if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
        analysisRequestRef.current = null;
        setCvResult(null);
        setCvLocal(false);
        setAnalysisError(`${reason} Select the server run mode explicitly to use the legacy API.`);
        setAnalysisProgress("");
        setAnalysisLoading(false);
        setActivePanel("cv");
        return;
      }
      const generation = ++analysisGenerationRef.current;
      if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
      let requestId: number | string | null = null;
      setCvResult(null);
      setCvTask("classification");
      setCvLocal(true);
      setAnalysisError("");
      setAnalysisProgress("Starting local stratified cross-validation…");
      setAnalysisLoading(true);
      setActivePanel("cv");
      try {
        const request: LocalClassificationCrossValidationRequest = {
          operation: "classification-cross-validation",
          algorithm: algorithm as LocalClassificationCrossValidationRequest["algorithm"],
          dataset_name: datasetName as LocalClassificationCrossValidationRequest["dataset_name"],
          hyperparameters: localClassificationParameters(algorithm, hyperparameters),
          noise,
          n_samples: nSamples,
          n_folds: folds,
        };
        const run = runCataloguedLocal<ClassificationCrossValidationResponse>(request as unknown as Record<string, unknown>, (message) => {
          if (generation === analysisGenerationRef.current) setAnalysisProgress(message);
        });
        requestId = run.requestId;
        analysisRequestRef.current = requestId;
        const output = await run.promise;
        if (generation === analysisGenerationRef.current) {
          setCvResult(output.result);
          setAnalysisProgress(`Local five-fold classification evaluation completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === analysisGenerationRef.current) {
          setAnalysisProgress("Local classification cross-validation failed.");
          setAnalysisError(error instanceof Error ? error.message : String(error));
        }
      } finally {
        if (analysisRequestRef.current === requestId) analysisRequestRef.current = null;
        if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
      }
      return;
    }
    setCvResult(null);
    setCvTask("classification");
    setCvLocal(false);
    await runLegacyAnalysis("cv", "classification cross-validation", (signal) =>
      getCrossValidation({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }, signal), setCvResult);
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest, runLegacyAnalysis]);

  const fetchCoef = useCallback(async () => {
    if (localFirstMode) {
      const reason = localClassificationCoefficientsLimitReason(localFirstSelection);
      if (reason) {
        analysisGenerationRef.current++;
        if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
        analysisRequestRef.current = null;
        setCoefResult(null);
        setCoefLocal(false);
        setAnalysisError(`${reason} Select the server run mode explicitly to use the legacy API.`);
        setAnalysisProgress("");
        setAnalysisLoading(false);
        setActivePanel("coefficients");
        return;
      }
      const generation = ++analysisGenerationRef.current;
      if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
      let requestId: number | string | null = null;
      setCoefResult(null);
      setCoefLocal(true);
      setAnalysisError("");
      setAnalysisProgress("Starting local classifier coefficient analysis…");
      setAnalysisLoading(true);
      setActivePanel("coefficients");
      try {
        const request: LocalClassificationCoefficientsRequest = {
          operation: "classification-coefficients",
          algorithm: algorithm as LocalClassificationCoefficientsRequest["algorithm"],
          dataset_name: datasetName as LocalClassificationCoefficientsRequest["dataset_name"],
          hyperparameters: localClassificationParameters(algorithm, hyperparameters),
          noise,
          n_samples: nSamples,
        };
        const run = runCataloguedLocal<CoefficientResponse>(request as unknown as Record<string, unknown>, (message) => {
          if (generation === analysisGenerationRef.current) setAnalysisProgress(message);
        });
        requestId = run.requestId;
        analysisRequestRef.current = requestId;
        const output = await run.promise;
        if (generation === analysisGenerationRef.current) {
          setCoefResult(output.result);
          setAnalysisProgress(`Local classifier summary completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === analysisGenerationRef.current) {
          setAnalysisProgress("Local classifier coefficient analysis failed.");
          setAnalysisError(error instanceof Error ? error.message : String(error));
        }
      } finally {
        if (analysisRequestRef.current === requestId) analysisRequestRef.current = null;
        if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
      }
      return;
    }
    setCoefResult(null);
    setCoefLocal(false);
    await runLegacyAnalysis("coefficients", "classification coefficient analysis", (signal) =>
      getCoefficients({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }, signal), setCoefResult);
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest, runLegacyAnalysis]);

  const fetchLC = useCallback(async () => {
    if (localFirstMode) {
      const reason = localClassificationLearningCurveLimitReason(localFirstSelection);
      if (reason) {
        analysisGenerationRef.current++;
        if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
        analysisRequestRef.current = null;
        setLcResult(null);
        setAnalysisError(`${reason} Select the server run mode explicitly to use the legacy API.`);
        setAnalysisProgress("");
        setAnalysisLoading(false);
        setActivePanel("learning");
        return;
      }
      const generation = ++analysisGenerationRef.current;
      if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
      let requestId: number | string | null = null;
      setLcResult(null);
      setAnalysisError("");
      setAnalysisProgress("Starting local classification learning curve…");
      setAnalysisLoading(true);
      setActivePanel("learning");
      try {
        const request: LocalClassificationLearningCurveRequest = {
          operation: "classification-learning-curve",
          algorithm: algorithm as LocalClassificationLearningCurveRequest["algorithm"],
          dataset_name: datasetName as LocalClassificationLearningCurveRequest["dataset_name"],
          hyperparameters: localClassificationParameters(algorithm, hyperparameters),
          noise,
          n_samples: nSamples,
        };
        const run = runCataloguedLocal<LearningCurveResponse>(request as unknown as Record<string, unknown>, (message) => {
          if (generation === analysisGenerationRef.current) setAnalysisProgress(message);
        });
        requestId = run.requestId;
        analysisRequestRef.current = requestId;
        const output = await run.promise;
        if (generation === analysisGenerationRef.current) {
          setLcResult(output.result);
          setAnalysisProgress(`Local classification learning curve completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === analysisGenerationRef.current) {
          setAnalysisError(error instanceof Error ? error.message : String(error));
        }
      } finally {
        if (analysisRequestRef.current === requestId) analysisRequestRef.current = null;
        if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
      }
      return;
    }
    setLcResult(null);
    await runLegacyAnalysis("learning", "classification learning curve", (signal) =>
      getLearningCurve({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }, signal), setLcResult);
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest, runLegacyAnalysis]);

  const fetchRegLC = useCallback(async () => {
    if (localFirstMode) {
      const reason = localRegressionEvaluationLimitReason(localFirstSelection, "learning-curve");
      if (reason) {
        analysisGenerationRef.current++;
        if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
        analysisRequestRef.current = null;
        setLcResult(null);
        setAnalysisError(`${reason} Select the server run mode explicitly to use the legacy API.`);
        setAnalysisProgress("");
        setAnalysisLoading(false);
        setActivePanel("learning");
        return;
      }
      const generation = ++analysisGenerationRef.current;
      if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
      let requestId: number | string | null = null;
      setLcResult(null);
      setAnalysisError("");
      setAnalysisProgress("Starting local regression learning curve…");
      setAnalysisLoading(true);
      setActivePanel("learning");
      try {
        const request: LocalRegressionLearningCurveRequest = {
          operation: "regression-learning-curve",
          algorithm: algorithm as LocalRegressionRequest["algorithm"],
          dataset_name: datasetName as LocalRegressionRequest["dataset_name"],
          hyperparameters: localRegressionParameters(algorithm, hyperparameters),
          noise: datasetName === "sine" ? noise : 0,
          n_samples: nSamples,
        };
        const run = runCataloguedLocal<LearningCurveResponse>(request as unknown as Record<string, unknown>, (message) => {
          if (generation === analysisGenerationRef.current) setAnalysisProgress(message);
        });
        requestId = run.requestId;
        analysisRequestRef.current = requestId;
        const output = await run.promise;
        if (generation === analysisGenerationRef.current) {
          setLcResult(output.result);
          setAnalysisProgress(`Local learning curve completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === analysisGenerationRef.current) {
          setAnalysisError(error instanceof Error ? error.message : String(error));
        }
      } finally {
        if (analysisRequestRef.current === requestId) analysisRequestRef.current = null;
        if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
      }
      return;
    }
    setLcResult(null);
    await runLegacyAnalysis("learning", "regression learning curve", (signal) =>
      getRegressionLearningCurve({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }, signal), setLcResult);
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest, runLegacyAnalysis]);

  const fetchRegCV = useCallback(async () => {
    if (localFirstMode) {
      const reason = localRegressionEvaluationLimitReason(localFirstSelection, "cross-validation", 5);
      if (reason) {
        analysisGenerationRef.current++;
        if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
        analysisRequestRef.current = null;
        setCvResult(null);
        setAnalysisProgress("");
        setAnalysisLoading(false);
        setAnalysisError(`${reason} Select the server run mode explicitly to use the legacy API.`);
        setActivePanel("cv");
        return;
      }
      const generation = ++analysisGenerationRef.current;
      if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
      let requestId: number | string | null = null;
      setCvResult(null);
      setCvTask("regression");
      setCvLocal(true);
      setAnalysisError("");
      setAnalysisProgress("Starting local regression cross-validation…");
      setAnalysisLoading(true);
      setActivePanel("cv");
      try {
        const request: LocalRegressionCrossValidationRequest = {
          operation: "regression-cross-validation",
          algorithm: algorithm as LocalRegressionRequest["algorithm"],
          dataset_name: datasetName as LocalRegressionRequest["dataset_name"],
          hyperparameters: localRegressionParameters(algorithm, hyperparameters),
          noise: datasetName === "sine" ? noise : 0,
          n_samples: nSamples,
          n_folds: 5,
        };
        const run = runCataloguedLocal<RegressionCrossValidationResponse>(request as unknown as Record<string, unknown>, (message) => {
          if (generation === analysisGenerationRef.current) setAnalysisProgress(message);
        });
        requestId = run.requestId;
        analysisRequestRef.current = requestId;
        const output = await run.promise;
        if (generation === analysisGenerationRef.current) {
          setCvResult(output.result);
          setAnalysisProgress(`Local five-fold evaluation completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === analysisGenerationRef.current) {
          setAnalysisError(error instanceof Error ? error.message : String(error));
        }
      } finally {
        if (analysisRequestRef.current === requestId) analysisRequestRef.current = null;
        if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
      }
      return;
    }
    setCvResult(null);
    setCvTask("regression");
    setCvLocal(false);
    await runLegacyAnalysis("cv", "regression cross-validation", (signal) =>
      getRegressionCrossValidation({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }, signal), (data) => {
        setCvResult(data);
        setCvTask("regression");
        setCvLocal(false);
      });
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest, runLegacyAnalysis]);

  const fetchElbow = useCallback(async () => {
    elbowAbortRef.current?.abort();
    elbowAbortRef.current = null;
    if (localFirstMode) {
      const generation = ++analysisGenerationRef.current;
      if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
      setElbowResult(null);
      setAnalysisError("");
      setAnalysisProgress("Starting local K-Means elbow analysis…");
      setAnalysisLoading(true);
      setActivePanel("elbow");
      let requestId: number | string | null = null;
      try {
        const run = runCataloguedLocal<{ k_values: number[]; inertias: number[]; silhouettes: number[] }>({
          operation: "clustering-elbow", algorithm: "kmeans", dataset_name: datasetName,
          hyperparameters: {}, noise, n_samples: nSamples, k_min: 2, k_max: 10,
        }, (message) => {
          if (generation === analysisGenerationRef.current) setAnalysisProgress(message);
        });
        requestId = run.requestId;
        analysisRequestRef.current = requestId;
        const output = await run.promise;
        const values = output.result;
        if (!isValidElbowSeries(values)) {
          throw new Error("The local worker returned an invalid elbow or silhouette series.");
        }
        if (generation === analysisGenerationRef.current) {
          setElbowResult(values);
          setAnalysisProgress(`Local K-Means elbow and silhouette analysis completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === analysisGenerationRef.current) {
          setAnalysisProgress("Local K-Means elbow analysis failed.");
          setAnalysisError(error instanceof Error ? error.message : String(error));
        }
      } finally {
        if (analysisRequestRef.current === requestId) analysisRequestRef.current = null;
        if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
      }
      return;
    }
    const generation = ++analysisGenerationRef.current;
    if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
    analysisRequestRef.current = null;
    setElbowResult(null);
    setAnalysisError("");
    setAnalysisProgress("Running the explicitly selected legacy FastAPI elbow analysis…");
    setAnalysisLoading(true);
    setActivePanel("elbow");
    const controller = new AbortController();
    elbowAbortRef.current = controller;
    try {
      const res = await fetch(`${API_URL}/api/clustering/elbow`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ algorithm: "kmeans", dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(`Legacy elbow analysis failed (HTTP ${res.status}).`);
      const data: unknown = await res.json();
      if (!isValidElbowSeries(data)) throw new Error("The legacy API returned an invalid elbow or silhouette series.");
      if (generation === analysisGenerationRef.current) {
        setElbowResult(data);
        setAnalysisProgress("Legacy FastAPI elbow analysis completed.");
        setActivePanel("elbow");
      }
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError") && generation === analysisGenerationRef.current) {
        setAnalysisProgress("Legacy FastAPI elbow analysis failed.");
        setAnalysisError(err instanceof Error ? err.message : "The legacy elbow analysis could not be completed.");
      }
    } finally {
      if (elbowAbortRef.current === controller) elbowAbortRef.current = null;
      if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
    }
  }, [datasetName, hyperparameters, noise, nSamples, localFirstMode, runCataloguedLocal, cancelLocalRequest]);

  const fetchDecisionPath = useCallback(async (point: number[]) => {
    if (localFirstMode) {
      const generation = ++analysisGenerationRef.current;
      if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current);
      analysisRequestRef.current = null;
      setDpResult(null);
      setAnalysisError("");
      setAnalysisProgress("Starting a local classifier fit and query trace…");
      setAnalysisLoading(true);
      setActivePanel("decision");
      let requestId: number | string | null = null;
      try {
        if (dataSource !== "synthetic" || uploadedDatasetId || customDatasetId) {
          throw new Error("Local decision paths currently require a seeded built-in synthetic dataset; choose explicit server mode for this data source.");
        }
        const run = runCataloguedLocal<DecisionPathResponse>({
          operation: "decision-path", algorithm, dataset_name: datasetName,
          hyperparameters: localClassificationParameters(algorithm, hyperparameters),
          point, noise, n_samples: nSamples,
        }, (message) => {
          if (generation === analysisGenerationRef.current) setAnalysisProgress(message);
        });
        requestId = run.requestId;
        analysisRequestRef.current = requestId;
        const output = await run.promise;
        const value = output.result;
        if (!Array.isArray(value.path) || value.path.length < 1 || value.path.length > 64
          || value.path.some((item) => typeof item !== "string" || item.length < 1 || item.length > 512)
          || !Number.isInteger(value.prediction) || value.prediction < 0 || value.prediction > 3
          || !["tree", "ensemble", "linear", "other"].includes(value.model_type)) {
          throw new Error("The local worker returned an invalid decision-path result.");
        }
        if (generation === analysisGenerationRef.current) {
          setDpResult(value);
          setAnalysisProgress(`Local query fit completed with scikit-learn ${output.provenance.scikit_learn_version}.`);
        }
      } catch (error) {
        if (!(error instanceof DOMException && error.name === "AbortError") && generation === analysisGenerationRef.current) {
          setAnalysisError(error instanceof Error ? error.message : String(error));
        }
      } finally {
        if (analysisRequestRef.current === requestId) analysisRequestRef.current = null;
        if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
      }
      return;
    }
    setDpResult(null);
    await runLegacyAnalysis("decision", "decision path", (signal) =>
      getDecisionPath({ algorithm, dataset_name: datasetName, hyperparameters, point, noise, n_samples: nSamples }, signal), setDpResult);
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, dataSource, uploadedDatasetId, customDatasetId, localFirstMode, runCataloguedLocal, cancelLocalRequest, runLegacyAnalysis]);

  useEffect(() => {
    if (replayAutoFetchKeyRef.current) {
      if (replayAutoFetchKeyRef.current === previewConfigKey) {
        replayAutoFetchKeyRef.current = null;
        return;
      }
      replayAutoFetchKeyRef.current = null;
    }
    if (skipNextAutoRunRef.current) {
      skipNextAutoRunRef.current = false;
      return;
    }
    if (dataSource === "upload" && localCsvInput) {
      if (!localCsvMode) {
        setLocalProgress("Mapped CSV values are ready and remain in this browser. Choose Run locally to start the worker; no computation or runtime download has started.");
        return;
      }
      if (!localCsvRunEligible) {
        setLocalProgress(`${localCsvRunReason ?? "This CSV selection is outside the reviewed local limits."} CSV values remain in this browser.`);
        return;
      }
      const timer = setTimeout(() => { void runLocalCsvPreview(); }, 300);
      return () => clearTimeout(timer);
    }
    if (dataSource === "custom") {
      if (family !== "classification") {
        setLocalProgress("Hand-drawn points currently support classification only. Choose a supported classifier or submit the points through the explicit legacy server action.");
        return;
      }
      if (!localFirstArmed) {
        setLocalProgress("Hand-drawn points remain in this browser. Choose Run locally to start the classifier; no API request or runtime download has started.");
        return;
      }
      if (!localCustomPointsRunEligible) {
        setLocalProgress(`${localCustomPointsRunReason} The points remain in this browser until you choose the legacy server action.`);
        return;
      }
      const timer = setTimeout(() => { void runLocalCustomPointsPreview(); }, 300);
      return () => clearTimeout(timer);
    }
    if (localFirstMode && !localFirstArmed) {
      setLocalProgress("Local-first mode is selected. Choose Run locally to download the pinned runtime and start computation; configuration changes will then recompute on-device.");
      return;
    }
    if (localFirstMode) {
      if (!localFirstEligible) {
        setLocalProgress("Local-first mode is active, but this selection is outside the supported Pyodide preview limits. Choose a supported preset or run it explicitly through the server.");
        return;
      }
      const timer = setTimeout(() => { runLocalForCurrentConfig(); }, 300);
      return () => clearTimeout(timer);
    }
    if (localFirstCandidate) {
      setLocalProgress(localFirstEligible
        ? "This preset can run locally. Choose Run locally to initialize the browser runtime; configuration changes will then stay on-device."
        : "This local preset exceeds the worker's current input or compute limits. Reduce the settings or choose Use server explicitly.");
      return;
    }
    const timer = setTimeout(() => { fetchPrediction(); }, 300);
    return () => clearTimeout(timer);
  }, [fetchPrediction, previewConfigKey, localFirstCandidate, localFirstEligible, localFirstMode, localFirstArmed, runLocalForCurrentConfig, dataSource, family, localCsvInput, localCsvMode, localCsvRunEligible, localCsvRunReason, runLocalCsvPreview, localCustomPointsRunEligible, localCustomPointsRunReason, runLocalCustomPointsPreview]);

  const isClass = (r: unknown): r is PredictionResponse => r !== null && "contour_lines" in (r as Record<string, unknown>);
  const isReg = (r: unknown): r is RegressionResponse => r !== null && "uncertainty_grid" in (r as Record<string, unknown>);
  const isClust = (r: unknown): r is ClusteringResponse => r !== null && "label_grid" in (r as Record<string, unknown>);
  const asGuestClusteringResult = (value: ClusteringResponse): GuestClusteringRunResult | null => {
    const metrics = value.metrics as Record<string, unknown>;
    const labels = metrics.sample_cluster_labels;
    if (!["kmeans", "dbscan", "agglomerative", "gmm", "spectral"].includes(value.algorithm) || typeof metrics.grid_assignment !== "string"
      || !Array.isArray(labels) || labels.some((label) => !Number.isInteger(label))) return null;
    return {
      label_grid: value.label_grid,
      algorithm: value.algorithm as GuestClusteringRunResult["algorithm"],
      cache_hit: value.cache_hit,
      points: value.points,
      metrics: {
        grid_assignment: metrics.grid_assignment as GuestClusteringRunResult["metrics"]["grid_assignment"],
        sample_cluster_labels: labels as number[],
        ...(typeof metrics.silhouette === "number" ? { silhouette: metrics.silhouette } : {}),
        ...(typeof metrics.davies_bouldin === "number" ? { davies_bouldin: metrics.davies_bouldin } : {}),
        ...(typeof metrics.calinski_harabasz === "number" ? { calinski_harabasz: metrics.calinski_harabasz } : {}),
        ...(typeof metrics.inertia === "number" ? { inertia: metrics.inertia } : {}),
      },
      grid_bounds: value.grid_bounds,
      viz_metadata: value.viz_metadata as GuestClusteringRunResult["viz_metadata"],
    };
  };
  const algorithmInfo = ALGORITHMS.find((item) => item.name === algorithm);
  const researchOutput = !result
    ? { state: "No computed result is available in this view." }
    : isClass(result)
      ? {
          kind: "classification probability surface",
          algorithm: result.algorithm,
          cache_hit: result.cache_hit,
          grid_shape: [result.grid.length, result.grid[0]?.length ?? 0],
          first_values: result.grid.slice(0, 2).map((row) => row.slice(0, 4)),
          grid_bounds: result.grid_bounds,
          class_names: result.viz_metadata?.class_names ?? "Not included in this response",
        }
      : isReg(result)
        ? {
            kind: "regression surface",
            algorithm: result.algorithm,
            cache_hit: result.cache_hit,
            grid_shape: [result.grid.length, result.grid[0]?.length ?? 0],
            first_values: result.grid.slice(0, 2).map((row) => row.slice(0, 4)),
            uncertainty_grid_included: Boolean(result.uncertainty_grid),
            grid_bounds: result.grid_bounds,
          }
        : isClust(result)
          ? {
              kind: "cluster label surface",
              algorithm: result.algorithm,
              cache_hit: result.cache_hit,
              grid_shape: [result.label_grid.length, result.label_grid[0]?.length ?? 0],
              first_values: result.label_grid.slice(0, 2).map((row) => row.slice(0, 4)),
              metrics: result.metrics,
              grid_bounds: result.grid_bounds,
            }
          : {
              kind: "dimensionality-reduction embedding",
              algorithm: result.algorithm,
              cache_hit: result.cache_hit,
              embedding_shape: [result.embedding.length, result.embedding[0]?.length ?? 0],
              first_values: result.embedding.slice(0, 4),
              info: result.info,
            };

  const audienceModeIntro = audienceMode === "learn"
    ? "Start with the idea, then make one change and see what this experiment computes."
    : audienceMode === "explore"
      ? "Change the data or model, run it, then compare the computed output."
      : "Inspect the selected inputs, a bounded sample of actual output values, and the provenance the response provides.";

  const replayGuestRun = (run: GuestRunSnapshot) => {
    const config = run.config;
    const uploadedCsv = config.family === "classification" && config.dataset_name === "uploaded-csv" ? config : null;
    const customPoints = config.family === "classification" && config.dataset_name === "custom-points" ? config : null;
    const customPointRows = customPoints?.source_X.map((point, index) => ({ x: point[0], y: point[1], label: customPoints.source_y[index] })) ?? [];
    const nextKey = JSON.stringify([
      config.family, config.algorithm, config.hyperparameters, uploadedCsv ? "uploaded" : config.dataset_name,
      config.noise, config.n_samples, config.resolution, uploadedCsv ? "upload" : customPoints ? "custom" : "synthetic", null, null,
      customPoints ? customPointRows : null,
    ]);
    const changed = nextKey !== previewConfigKey;
    replayAutoFetchKeyRef.current = changed ? nextKey : null;
    resultGenerationRef.current++;
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
      setLocalLoading(false);
    }
    setDataSource(uploadedCsv ? "upload" : customPoints ? "custom" : "synthetic");
    setCustomPoints(customPointRows);
    setLocalFirstArmed(false);
    setLocalCsvMode(false);
    setLocalCsvInput(uploadedCsv && run.source_data ? {
      source: "local-csv", fileName: "Saved local dataset", sha256: uploadedCsv.source_sha256,
      featureNames: uploadedCsv.feature_names, targetName: uploadedCsv.target_name, classNames: uploadedCsv.class_names,
      X: run.source_data.X, y: run.source_data.y, rowIds: run.source_data.row_ids,
      sourceRowCount: uploadedCsv.source_row_count, excludedRows: uploadedCsv.excluded_row_count,
    } : null);
    useAppStore.setState({
      family: config.family,
      algorithm: config.algorithm,
      hyperparameters: config.hyperparameters,
      datasetName: uploadedCsv ? "uploaded" : config.dataset_name,
      noise: config.noise,
      nSamples: config.n_samples,
      resolution: config.resolution,
      uploadedDatasetId: null,
      customDatasetId: null,
    });
    setLoading(false);
    setResult(("viz_metadata" in run.result ? { ...run.result, viz_metadata: run.result.viz_metadata ?? undefined } : run.result) as unknown as typeof result);
    setLocalError("");
    setLocalProvenance(run.provenance);
    setResultProvenance({
      mode: "saved-replay",
      observedAt: new Date().toISOString(),
      createdAt: run.created_at,
      runId: run.id,
      algorithm: run.config.algorithm,
      dataset: uploadedCsv ? guestUploadedCsvEvidenceDataset(uploadedCsv) : customPoints ? guestCustomPointsEvidenceDataset(customPoints) : run.config.family === "dim-reduction" ? `built-in ${run.config.dataset_name}` : `synthetic ${run.config.dataset_name}`,
      request: {
        hyperparameters: run.config.hyperparameters,
        noise: run.config.noise,
        n_samples: run.config.n_samples,
        resolution: run.config.resolution,
        ...(run.config.family === "dim-reduction" ? { n_components: run.config.n_components } : {}),
      },
      runtime: run.provenance,
    });
    setLocalProgress(uploadedCsv
      ? `Replayed ${uploadedCsv.n_samples} complete mapped rows; ${uploadedCsv.excluded_row_count} incomplete rows were excluded. Metrics were not recomputed.`
      : customPoints ? `Replayed ${customPoints.n_samples} hand-drawn points. The classifier was not recomputed.`
      : "Replayed the saved local result. Metrics were not recomputed.");
  };

  const restoreGuestConfig = (config: GuestRunConfig) => {
    const uploadedCsv = config.family === "classification" && config.dataset_name === "uploaded-csv" ? config : null;
    const customPoints = config.family === "classification" && config.dataset_name === "custom-points" ? config : null;
    const customPointRows = customPoints?.source_X.map((point, index) => ({ x: point[0], y: point[1], label: customPoints.source_y[index] })) ?? [];
    const nextKey = JSON.stringify([
      config.family, config.algorithm, config.hyperparameters, uploadedCsv ? "uploaded" : config.dataset_name,
      config.noise, config.n_samples, config.resolution, uploadedCsv ? "upload" : customPoints ? "custom" : "synthetic", null, null,
      customPoints ? customPointRows : null,
    ]);
    replayAutoFetchKeyRef.current = nextKey;
    resultGenerationRef.current++;
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
    }
    setLocalLoading(false);
    setDataSource(uploadedCsv ? "upload" : customPoints ? "custom" : "synthetic");
    setCustomPoints(customPointRows);
    setLocalFirstArmed(false);
    setLocalCsvMode(false);
    const hasMatchingUploadedCsv = Boolean(uploadedCsv && localCsvInput && localCsvInput.sha256 === uploadedCsv.source_sha256
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(uploadedCsv.feature_names)
      && localCsvInput.targetName === uploadedCsv.target_name
      && localCsvInput.sourceRowCount === uploadedCsv.source_row_count
      && localCsvInput.excludedRows === uploadedCsv.excluded_row_count);
    if (uploadedCsv && !hasMatchingUploadedCsv) setLocalCsvInput(null);
    useAppStore.setState({
      family: config.family,
      algorithm: config.algorithm,
      hyperparameters: config.hyperparameters,
      datasetName: uploadedCsv ? "uploaded" : customPoints ? "custom-points" : config.dataset_name,
      noise: config.noise,
      nSamples: config.n_samples,
      resolution: config.resolution,
      uploadedDatasetId: null,
      customDatasetId: null,
    });
    setLoading(false);
    setResult(null);
    setClassMetrics(null);
    setClassMetricsLocal(false);
    setRegMetrics(null);
    setRegMetricsLocal(false);
    setClustMetrics(null);
    setCvResult(null);
    setLcResult(null);
    setCoefResult(null);
    setCoefLocal(false);
    setDpResult(null);
    setElbowResult(null);
    setLocalHeldoutMetrics(null);
    setExplainResult(null);
    setExplainProvenance(null);
    setExplainPoint(null);
    setPermutationImportance(null);
    setPermutationProvenance(null);
    setCounterfactualResult(null);
    setCounterfactualProvenance(null);
    setPartialDependenceResult(null);
    setPartialDependenceProvenance(null);
    setImbalanceResult(null);
    setImbalanceProvenance(null);
    setHyperparameterSearchResult(null);
    setHyperparameterSearchProvenance(null);
    setHyperparameterGridResult(null);
    setHyperparameterGridProvenance(null);
    setBiasVarianceResult(null);
    setBiasVarianceProvenance(null);
    setCalibrationResult(null);
    setCalibrationProvenance(null);
    setFairnessResult(null);
    setFairnessProvenance(null);
    setRobustnessResult(null);
    setRobustnessProvenance(null);
    setLocalComputeEstimate(null);
    setAnalysisError("");
    setAnalysisProgress("");
    setLocalMetricsError("");
    setLocalMetricsProgress("");
    setExplainError("");
    setExplainProgress("");
    setPermutationError("");
    setPermutationProgress("");
    setCounterfactualError("");
    setCounterfactualProgress("");
    setPartialDependenceError("");
    setPartialDependenceProgress("");
    setImbalanceError("");
    setImbalanceProgress("");
    setHyperparameterSearchError("");
    setHyperparameterSearchProgress("");
    setCalibrationError("");
    setCalibrationProgress("");
    setFairnessError("");
    setFairnessProgress("");
    setRobustnessError("");
    setRobustnessProgress("");
    setLocalError("");
    setServerError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalProgress(uploadedCsv && !hasMatchingUploadedCsv
      ? "Draft settings restored. Re-select the same CSV and mapping to run this local experiment again."
      : customPoints ? "Draft settings restored with the exact hand-drawn points. Choose Run locally to compute a new result."
      : "Draft settings restored. Run locally to compute a new result.");
  };

  const guestRunConfig: GuestRunConfig | null = useMemo(() => {
    const uploadedClassifierHyperparameters: Record<string, Record<string, number>> = {
      "logistic-regression": { C: hyperparameters.C ?? 1 },
      knn: { n_neighbors: hyperparameters.n_neighbors ?? 5 },
      "decision-tree": { max_depth: hyperparameters.max_depth ?? 5 },
      "rbf-svm": { C: hyperparameters.C ?? 1 },
      "linear-svm": { C: hyperparameters.C ?? 1 },
      "poly-svm": { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 },
      "random-forest": { n_estimators: hyperparameters.n_estimators ?? 100 },
      "extra-trees": { n_estimators: hyperparameters.n_estimators ?? 100 },
      adaboost: { n_estimators: hyperparameters.n_estimators ?? 50 },
      "gradient-boosting": { n_estimators: hyperparameters.n_estimators ?? 100 },
      "gaussian-nb": { var_smoothing: hyperparameters.var_smoothing ?? 1e-9 },
      qda: { reg_param: hyperparameters.reg_param ?? 0.01 },
      "gp-classifier": { length_scale: hyperparameters.length_scale ?? 1 },
      perceptron: { alpha: hyperparameters.alpha ?? 0.0001 },
      mlp: { hidden_layer_sizes: hyperparameters.hidden_layer_sizes ?? 100 },
    };
    if (family === "classification" && dataSource === "upload" && localCsvInput
      && localCsvRunEligible && uploadedClassifierHyperparameters[algorithm]) {
      return {
        family: "classification",
        algorithm: algorithm as GuestUploadedClassificationRunConfig["algorithm"],
        dataset_name: "uploaded-csv",
          hyperparameters: uploadedClassifierHyperparameters[algorithm] as GuestClassificationRunConfig["hyperparameters"],
        noise: 0, n_samples: localCsvInput.X.length, resolution: Math.max(20, Math.min(120, resolution)), seed: 42,
        source_sha256: localCsvInput.sha256, feature_names: localCsvInput.featureNames,
        target_name: localCsvInput.targetName, class_names: localCsvInput.classNames,
        source_row_count: localCsvInput.sourceRowCount, excluded_row_count: localCsvInput.excludedRows,
      };
    }
    if (family === "classification" && dataSource === "custom" && localCustomPointsRunEligible && uploadedClassifierHyperparameters[algorithm]) {
      return {
        family: "classification",
        algorithm: algorithm as GuestCustomPointsClassificationRunConfig["algorithm"],
        dataset_name: "custom-points",
        hyperparameters: uploadedClassifierHyperparameters[algorithm] as GuestClassificationRunConfig["hyperparameters"],
        noise: 0, n_samples: customPoints.length, resolution: Math.max(20, Math.min(120, resolution)), seed: 42,
        source_X: customPoints.map(({ x, y }) => [x, y]), source_y: customPoints.map(({ label }) => label),
        feature_names: ["Feature 1", "Feature 2"], class_names: ["Blue class", "Red class"],
      };
    }
    return family === "regression"
    ? ["sine", "diabetes", "diabetes-full"].includes(datasetName) && dataSource === "synthetic" && !uploadedDatasetId && !customDatasetId
      && ["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"].includes(algorithm)
      ? {
          family: "regression",
          algorithm: algorithm as Extract<GuestRunConfig, { family: "regression" }>["algorithm"],
          dataset_name: datasetName as "sine" | "diabetes" | "diabetes-full",
          hyperparameters: ["ridge", "lasso"].includes(algorithm) ? { alpha: hyperparameters.alpha ?? 1 }
                    : algorithm === "gaussian-process-regressor" ? { alpha: hyperparameters.alpha ?? 0.01 }
                    : algorithm === "mlp-regressor" ? { hidden_layer_sizes: hyperparameters.hidden_layer_sizes ?? 100 }
                    : algorithm === "elastic-net" ? { alpha: hyperparameters.alpha ?? 1, l1_ratio: hyperparameters.l1_ratio ?? 0.5 }
              : ["svr-linear", "svr-rbf"].includes(algorithm) ? { C: hyperparameters.C ?? 1 }
                : algorithm === "svr-poly" ? { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 }
                  : algorithm === "decision-tree-regressor" ? { max_depth: hyperparameters.max_depth ?? 5 }
                    : algorithm === "knn-regressor" ? { n_neighbors: hyperparameters.n_neighbors ?? 5 }
                      : ["random-forest-regressor", "gradient-boosting-regressor"].includes(algorithm) ? { n_estimators: hyperparameters.n_estimators ?? 100 } : {},
          noise: datasetName === "sine" ? noise : 0, n_samples: nSamples, resolution, seed: 42,
        }
      : null
              : (isLocalSyntheticClassificationDataset(datasetName) || isLocalBuiltinClassificationDataset(datasetName)) && dataSource === "synthetic" && !uploadedDatasetId && !customDatasetId
      && uploadedClassifierHyperparameters[algorithm]
      ? {
          family: "classification",
          algorithm: algorithm as Extract<GuestRunConfig, { family: "classification" }>["algorithm"],
          dataset_name: datasetName as GuestClassificationRunConfig["dataset_name"],
          hyperparameters: uploadedClassifierHyperparameters[algorithm] as GuestClassificationRunConfig["hyperparameters"],
          noise: isLocalBuiltinClassificationDataset(datasetName) ? 0 : noise, n_samples: nSamples, resolution, seed: 42,
        }
      : null;
  }, [family, algorithm, hyperparameters, datasetName, noise, nSamples, resolution, dataSource, uploadedDatasetId, customDatasetId, localCsvInput, localCsvRunEligible, customPoints, localCustomPointsRunEligible]);

  const guestRunRequestMatchesDisplayedResult = resultProvenance?.mode === "local-computation"
    && guestRunRequestMatchesConfig(guestRunConfig, resultProvenance);
  const localHeldoutBuiltinCapability = guestRunConfig?.family === "classification"
    ? localBuiltinClassificationCapability(guestRunConfig.dataset_name)
    : null;
  const localHeldoutClassNames = guestRunConfig?.family === "classification"
    ? guestRunConfig.dataset_name === "uploaded-csv" ? guestRunConfig.class_names : localHeldoutBuiltinCapability?.classNames
    : undefined;
  const localHeldoutDataDescription = guestRunConfig?.family === "classification"
    ? guestRunConfig.dataset_name === "uploaded-csv"
      ? `the ${guestRunConfig.n_samples} complete mapped CSV rows`
      : localHeldoutBuiltinCapability
        ? `the bundled scikit-learn ${guestRunConfig.dataset_name} rows (${localHeldoutBuiltinCapability.featureNames.join(" and ")})`
        : `the seeded synthetic ${guestRunConfig.dataset_name} data`
    : undefined;
  const localHeldoutPreprocessingNote = guestRunConfig?.family === "classification"
    ? guestRunConfig.dataset_name === "uploaded-csv"
      ? "StandardScaler is fit on training rows only; the visualization PCA projection is not reused. Rows remain in this browser."
      : localHeldoutBuiltinCapability
        ? localAutopsyUsesStandardScaling(guestRunConfig.algorithm)
          ? "Registered source rows are unchanged. StandardScaler is fitted on the training split and applied to its holdout; the FastAPI fallback currently uses raw feature scales, so its metrics can differ. The visualization PCA projection is not reused."
          : "Registered source rows are unchanged and this classifier uses their original feature scales. The visualization PCA projection is not reused."
        : "No uploaded source rows are used; the visualization fit is not reused."
    : undefined;

  const fetchLocalHeldoutMetrics = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    const localHyperparameters: Record<string, number> = Object.fromEntries(
      Object.entries(guestRunConfig.hyperparameters)
        .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
    );
    const canRun = uploadedCsv
      ? supportsLocalUploadedHoldout({ algorithm: guestRunConfig.algorithm, hyperparameters: localHyperparameters, X: uploadedCsv.X, y: uploadedCsv.y })
      : supportsLocalHeldoutMetrics(localFirstSelection);
    if (!canRun) {
      const trainRows = Math.floor(guestRunConfig.n_samples * 0.75);
      const message = guestRunConfig.dataset_name === "uploaded-csv" && !uploadedCsv
        ? "The mapped CSV no longer matches the displayed result. Re-select the original file and mapping before evaluating."
        : uploadedCsv
          ? "The mapped CSV does not have enough rows per class for a stratified 75/25 split, or the selected classifier exceeds local limits."
          : `This configuration exceeds the local held-out evaluation limits. For KNN, use fewer than ${trainRows} neighbors for the 75/25 split; otherwise reduce the sample or grid workload.`;
      setLocalMetricsError(message);
      setActivePanel("metrics");
      return;
    }

    const generation = ++localMetricsGenerationRef.current;
    setLocalHeldoutMetrics(null);
    setClassMetrics(null);
    setClassMetricsLocal(false);
    setLocalMetricsError("");
    setLocalMetricsProgress("Starting local held-out evaluation…");
    setLocalMetricsLoading(true);
    setActivePanel("metrics");
    let requestId: number | string | null = null;
    try {
      const run = runCataloguedLocal<ModelAutopsyResponse>((uploadedCsv ? {
        operation: "uploaded-autopsy",
        algorithm: guestRunConfig.algorithm as LocalUploadedAutopsyRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        test_fraction: 0.25,
        random_state: 42,
        max_cases: 1,
        neighbor_count: 1,
      } : {
        operation: "autopsy",
        algorithm: guestRunConfig.algorithm,
        dataset_name: guestRunConfig.dataset_name,
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        test_fraction: 0.25,
        random_state: 42,
        max_cases: 1,
        neighbor_count: 1,
      }) as unknown as Record<string, unknown>, (message) => {
        if (generation === localMetricsGenerationRef.current) setLocalMetricsProgress(message);
      });
      requestId = run.requestId;
      localMetricsRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === localMetricsGenerationRef.current) {
        setLocalHeldoutMetrics(output.result);
        setLocalMetricsProgress("Local held-out evaluation completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === localMetricsGenerationRef.current) {
        setLocalMetricsError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || localMetricsRequestRef.current === requestId) {
        localMetricsRequestRef.current = null;
        if (generation === localMetricsGenerationRef.current) setLocalMetricsLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, localCsvInput, runCataloguedLocal]);

  const fetchLocalPermutationImportance = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    const localHyperparameters: Record<string, number> = Object.fromEntries(
      Object.entries(guestRunConfig.hyperparameters)
        .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
    );
    const canRun = guestRunConfig.dataset_name === "uploaded-csv"
      ? Boolean(uploadedCsv && supportsLocalUploadedPermutationImportance({
        algorithm: guestRunConfig.algorithm, hyperparameters: localHyperparameters,
        X: uploadedCsv.X, y: uploadedCsv.y, repeats: permutationRepeats,
      }))
      : supportsLocalPermutationImportance(localFirstSelection);
    if (!canRun) {
      const message = guestRunConfig.n_samples < 12
        ? "Local permutation importance needs at least 12 samples for its stratified held-out split. Increase the sample count and rerun locally."
        : guestRunConfig.dataset_name === "uploaded-csv" && !uploadedCsv
          ? "The mapped CSV no longer matches the displayed result. Re-select the original file and mapping before computing importance."
          : guestRunConfig.dataset_name === "uploaded-csv"
            ? "The mapped CSV needs at least three rows per class, valid mapped features and classifier settings within the local permutation budget."
            : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local permutation-importance limits.";
      setPermutationError(message);
      setActivePanel("importance");
      return;
    }

    const generation = ++permutationGenerationRef.current;
    setPermutationImportance(null);
    setPermutationProvenance(null);
    setPermutationError("");
    setPermutationProgress("Starting local held-out permutation importance…");
    setPermutationLoading(true);
    setActivePanel("importance");
    let requestId: number | string | null = null;
    try {
      const request: LocalPermutationImportanceRequest | LocalUploadedPermutationImportanceRequest = uploadedCsv ? {
        operation: "uploaded-permutation",
        algorithm: guestRunConfig.algorithm as LocalUploadedPermutationImportanceRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        scoring: permutationScoring,
        n_repeats: permutationRepeats,
        random_state: 42,
      } : {
        operation: "permutation",
        algorithm: guestRunConfig.algorithm as LocalPermutationImportanceRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name,
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        scoring: permutationScoring,
        n_repeats: permutationRepeats,
        random_state: 42,
      } as LocalPermutationImportanceRequest;
      const run = runCataloguedLocal<PermutationImportanceResponse>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === permutationGenerationRef.current) setPermutationProgress(message);
      });
      requestId = run.requestId;
      permutationRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === permutationGenerationRef.current) {
        setPermutationImportance(output.result);
        setPermutationProvenance(output.provenance);
        setPermutationProgress("Local permutation importance completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === permutationGenerationRef.current) {
        setPermutationError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || permutationRequestRef.current === requestId) {
        permutationRequestRef.current = null;
        if (generation === permutationGenerationRef.current) setPermutationLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, localCsvInput, permutationScoring, permutationRepeats, runCataloguedLocal]);

  const cancelLocalPermutationImportance = useCallback(() => {
    permutationGenerationRef.current++;
    if (permutationRequestRef.current !== null) cancelLocalRequest(permutationRequestRef.current);
    permutationRequestRef.current = null;
    setPermutationLoading(false);
    setPermutationProgress("Local permutation importance canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalCounterfactual = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setCounterfactualError("Counterfactual search currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass data sources are not eligible yet.");
      setActivePanel("counterfactual");
      return;
    }
    if (!supportsLocalCounterfactual(localFirstSelection)) {
      setCounterfactualError(guestRunConfig.n_samples < 12
        ? "Local counterfactual search needs at least 12 samples for its stratified held-out split. Increase the sample count and rerun locally."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local counterfactual-search limits.");
      setActivePanel("counterfactual");
      return;
    }
    const generation = ++counterfactualGenerationRef.current;
    setCounterfactualResult(null);
    setCounterfactualProvenance(null);
    setCounterfactualError("");
    setCounterfactualProgress("Starting local counterfactual search…");
    setCounterfactualLoading(true);
    setActivePanel("counterfactual");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalCounterfactualRequest = {
        operation: "counterfactual",
        algorithm: guestRunConfig.algorithm as LocalCounterfactualRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalCounterfactualRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        immutable_feature_index: counterfactualImmutable,
        random_state: 42,
      };
      const run = runCataloguedLocal<CounterfactualResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === counterfactualGenerationRef.current) setCounterfactualProgress(message);
      });
      requestId = run.requestId;
      counterfactualRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === counterfactualGenerationRef.current) {
        setCounterfactualResult(output.result);
        setCounterfactualProvenance(output.provenance);
        setCounterfactualProgress("Local counterfactual search completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === counterfactualGenerationRef.current) {
        setCounterfactualError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || counterfactualRequestRef.current === requestId) {
        counterfactualRequestRef.current = null;
        if (generation === counterfactualGenerationRef.current) setCounterfactualLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, counterfactualImmutable, runCataloguedLocal]);

  const cancelLocalCounterfactual = useCallback(() => {
    counterfactualGenerationRef.current++;
    if (counterfactualRequestRef.current !== null) cancelLocalRequest(counterfactualRequestRef.current);
    counterfactualRequestRef.current = null;
    setCounterfactualLoading(false);
    setCounterfactualProgress("Local counterfactual search canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalMulticlassCounterfactual = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setMulticlassCounterfactualError("Multiclass counterfactual search currently supports the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use counterfactual search above; mapped CSV is not eligible yet.");
      setActivePanel("multiclass-counterfactual");
      return;
    }
    if (guestRunConfig.n_samples < 120) {
      setMulticlassCounterfactualError("Multiclass counterfactual search needs at least 120 samples for its stratified held-out split. Increase the sample count and rerun locally.");
      setActivePanel("multiclass-counterfactual");
      return;
    }
    const generation = ++multiclassCounterfactualGenerationRef.current;
    setMulticlassCounterfactualResult(null);
    setMulticlassCounterfactualProvenance(null);
    setMulticlassCounterfactualError("");
    setMulticlassCounterfactualProgress("Starting local multiclass counterfactual search…");
    setMulticlassCounterfactualLoading(true);
    setActivePanel("multiclass-counterfactual");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalMulticlassCounterfactualRequest = {
        operation: "multiclass-counterfactual",
        algorithm: guestRunConfig.algorithm as LocalMulticlassCounterfactualRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalMulticlassCounterfactualRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        immutable_feature_index: multiclassCounterfactualImmutable,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassCounterfactualResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === multiclassCounterfactualGenerationRef.current) setMulticlassCounterfactualProgress(message);
      });
      requestId = run.requestId;
      multiclassCounterfactualRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === multiclassCounterfactualGenerationRef.current) {
        setMulticlassCounterfactualResult(output.result);
        setMulticlassCounterfactualProvenance(output.provenance);
        setMulticlassCounterfactualProgress("Local multiclass counterfactual search completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === multiclassCounterfactualGenerationRef.current) {
        setMulticlassCounterfactualError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || multiclassCounterfactualRequestRef.current === requestId) {
        multiclassCounterfactualRequestRef.current = null;
        if (generation === multiclassCounterfactualGenerationRef.current) setMulticlassCounterfactualLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, multiclassCounterfactualImmutable, runCataloguedLocal]);

  const cancelLocalMulticlassCounterfactual = useCallback(() => {
    multiclassCounterfactualGenerationRef.current++;
    if (multiclassCounterfactualRequestRef.current !== null) cancelLocalRequest(multiclassCounterfactualRequestRef.current);
    multiclassCounterfactualRequestRef.current = null;
    setMulticlassCounterfactualLoading(false);
    setMulticlassCounterfactualProgress("Local multiclass counterfactual search canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalPartialDependence = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setPartialDependenceError("Partial dependence currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass data sources are not eligible yet.");
      setActivePanel("partial-dependence");
      return;
    }
    if (!supportsLocalPartialDependence(localFirstSelection)) {
      setPartialDependenceError(guestRunConfig.n_samples < 12
        ? "Local partial dependence needs at least 12 samples for its stratified held-out split. Increase the sample count and rerun locally."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local partial-dependence limits.");
      setActivePanel("partial-dependence");
      return;
    }
    const generation = ++partialDependenceGenerationRef.current;
    setPartialDependenceResult(null);
    setPartialDependenceProvenance(null);
    setPartialDependenceError("");
    setPartialDependenceProgress("Starting local partial dependence…");
    setPartialDependenceLoading(true);
    setActivePanel("partial-dependence");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalPartialDependenceRequest = {
        operation: "partial-dependence",
        algorithm: guestRunConfig.algorithm as LocalPartialDependenceRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalPartialDependenceRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        feature_index: partialDependenceFeature,
        grid_points: partialDependenceGridPoints,
        random_state: 42,
      };
      const run = runCataloguedLocal<PartialDependenceResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === partialDependenceGenerationRef.current) setPartialDependenceProgress(message);
      });
      requestId = run.requestId;
      partialDependenceRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === partialDependenceGenerationRef.current) {
        setPartialDependenceResult(output.result);
        setPartialDependenceProvenance(output.provenance);
        setPartialDependenceProgress("Local partial dependence completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === partialDependenceGenerationRef.current) {
        setPartialDependenceError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || partialDependenceRequestRef.current === requestId) {
        partialDependenceRequestRef.current = null;
        if (generation === partialDependenceGenerationRef.current) setPartialDependenceLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, partialDependenceFeature, partialDependenceGridPoints, runCataloguedLocal]);

  const cancelLocalPartialDependence = useCallback(() => {
    partialDependenceGenerationRef.current++;
    if (partialDependenceRequestRef.current !== null) cancelLocalRequest(partialDependenceRequestRef.current);
    partialDependenceRequestRef.current = null;
    setPartialDependenceLoading(false);
    setPartialDependenceProgress("Local partial dependence canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalMulticlassPartialDependence = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setMulticlassPdpError("Multiclass partial dependence currently supports the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use PDP above; mapped CSV is not eligible yet.");
      setActivePanel("multiclass-partial-dependence");
      return;
    }
    if (guestRunConfig.n_samples < 120) {
      setMulticlassPdpError("Multiclass partial dependence needs at least 120 samples for its stratified held-out split. Increase the sample count and rerun locally.");
      setActivePanel("multiclass-partial-dependence");
      return;
    }
    const generation = ++multiclassPdpGenerationRef.current;
    setMulticlassPdpResult(null);
    setMulticlassPdpProvenance(null);
    setMulticlassPdpError("");
    setMulticlassPdpProgress("Starting local multiclass partial dependence…");
    setMulticlassPdpLoading(true);
    setActivePanel("multiclass-partial-dependence");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalMulticlassPartialDependenceRequest = {
        operation: "multiclass-partial-dependence",
        algorithm: guestRunConfig.algorithm as LocalMulticlassPartialDependenceRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalMulticlassPartialDependenceRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        feature_index: multiclassPdpFeature,
        grid_points: multiclassPdpGridPoints,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassPartialDependenceResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === multiclassPdpGenerationRef.current) setMulticlassPdpProgress(message);
      });
      requestId = run.requestId;
      multiclassPdpRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === multiclassPdpGenerationRef.current) {
        setMulticlassPdpResult(output.result);
        setMulticlassPdpProvenance(output.provenance);
        setMulticlassPdpProgress("Local multiclass partial dependence completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === multiclassPdpGenerationRef.current) {
        setMulticlassPdpError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || multiclassPdpRequestRef.current === requestId) {
        multiclassPdpRequestRef.current = null;
        if (generation === multiclassPdpGenerationRef.current) setMulticlassPdpLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, multiclassPdpFeature, multiclassPdpGridPoints, runCataloguedLocal]);

  const cancelLocalMulticlassPartialDependence = useCallback(() => {
    multiclassPdpGenerationRef.current++;
    if (multiclassPdpRequestRef.current !== null) cancelLocalRequest(multiclassPdpRequestRef.current);
    multiclassPdpRequestRef.current = null;
    setMulticlassPdpLoading(false);
    setMulticlassPdpProgress("Local multiclass partial dependence canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalImbalance = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setImbalanceError("Imbalance diagnostics currently support the seven seeded binary synthetic fixtures. Mapped CSV and multiclass data sources are not eligible yet.");
      setActivePanel("imbalance");
      return;
    }
    if (!supportsLocalImbalance(localFirstSelection)) {
      setImbalanceError(guestRunConfig.n_samples < 12
        ? "Local imbalance diagnostics need at least 12 samples for its stratified held-out split. Increase the sample count and rerun locally."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local imbalance-diagnostic limits.");
      setActivePanel("imbalance");
      return;
    }
    const generation = ++imbalanceGenerationRef.current;
    setImbalanceResult(null);
    setImbalanceProvenance(null);
    setImbalanceError("");
    setImbalanceProgress("Starting local imbalance diagnostics…");
    setImbalanceLoading(true);
    setActivePanel("imbalance");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalImbalanceRequest = {
        operation: "imbalance",
        algorithm: guestRunConfig.algorithm as LocalImbalanceRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalImbalanceRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        target_prevalence: imbalancePrevalence,
        resampling: imbalanceResampling,
        class_weight: imbalanceClassWeight,
        threshold: imbalanceThreshold,
        cost_false_positive: imbalanceCostFp,
        cost_false_negative: imbalanceCostFn,
        random_state: 42,
      };
      const run = runCataloguedLocal<ImbalanceResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === imbalanceGenerationRef.current) setImbalanceProgress(message);
      });
      requestId = run.requestId;
      imbalanceRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === imbalanceGenerationRef.current) {
        setImbalanceResult(output.result);
        setImbalanceProvenance(output.provenance);
        setImbalanceProgress("Local imbalance diagnostics completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === imbalanceGenerationRef.current) {
        setImbalanceError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || imbalanceRequestRef.current === requestId) {
        imbalanceRequestRef.current = null;
        if (generation === imbalanceGenerationRef.current) setImbalanceLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, imbalancePrevalence, imbalanceResampling, imbalanceClassWeight, imbalanceThreshold, imbalanceCostFp, imbalanceCostFn, runCataloguedLocal]);

  const cancelLocalImbalance = useCallback(() => {
    imbalanceGenerationRef.current++;
    if (imbalanceRequestRef.current !== null) cancelLocalRequest(imbalanceRequestRef.current);
    imbalanceRequestRef.current = null;
    setImbalanceLoading(false);
    setImbalanceProgress("Local imbalance diagnostics canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalAnomaly = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig) return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setAnomalyError("Anomaly diagnostics currently support the seeded synthetic fixtures (features only). Mapped CSV and custom-point sources are not eligible yet.");
      setActivePanel("anomaly");
      return;
    }
    if (guestRunConfig.n_samples < 80) {
      setAnomalyError("Anomaly diagnostics need at least 80 samples for a clean train split plus holdout. Increase the sample count and rerun locally.");
      setActivePanel("anomaly");
      return;
    }
    const generation = ++anomalyGenerationRef.current;
    setAnomalyResult(null);
    setAnomalyProvenance(null);
    setAnomalyError("");
    setAnomalyProgress("Starting local anomaly diagnostics…");
    setAnomalyLoading(true);
    setActivePanel("anomaly");
    let requestId: number | string | null = null;
    try {
      const request: LocalAnomalyRequest = {
        operation: "anomaly",
        dataset_name: guestRunConfig.dataset_name as LocalAnomalyRequest["dataset_name"],
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        detector: anomalyDetector,
        contamination: anomalyContamination,
        n_anomalies: anomalyCount,
        random_state: 42,
      };
      const run = runCataloguedLocal<AnomalyResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === anomalyGenerationRef.current) setAnomalyProgress(message);
      });
      requestId = run.requestId;
      anomalyRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === anomalyGenerationRef.current) {
        setAnomalyResult(output.result);
        setAnomalyProvenance(output.provenance);
        setAnomalyProgress("Local anomaly diagnostics completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === anomalyGenerationRef.current) {
        setAnomalyError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || anomalyRequestRef.current === requestId) {
        anomalyRequestRef.current = null;
        if (generation === anomalyGenerationRef.current) setAnomalyLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, anomalyDetector, anomalyContamination, anomalyCount, runCataloguedLocal]);

  const cancelLocalAnomaly = useCallback(() => {
    anomalyGenerationRef.current++;
    if (anomalyRequestRef.current !== null) cancelLocalRequest(anomalyRequestRef.current);
    anomalyRequestRef.current = null;
    setAnomalyLoading(false);
    setAnomalyProgress("Local anomaly diagnostics canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalActiveLearning = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setActiveLearningError("Active learning currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass data sources are not eligible yet.");
      setActivePanel("active-learning");
      return;
    }
    if (guestRunConfig.n_samples < 80) {
      setActiveLearningError("Active learning needs at least 80 samples for pool plus holdout. Increase the sample count and rerun locally.");
      setActivePanel("active-learning");
      return;
    }
    const generation = ++activeLearningGenerationRef.current;
    setActiveLearningResult(null);
    setActiveLearningProvenance(null);
    setActiveLearningError("");
    setActiveLearningProgress("Starting local active-learning curves…");
    setActiveLearningLoading(true);
    setActivePanel("active-learning");
    let requestId: number | string | null = null;
    try {
      const request: LocalActiveLearningRequest = {
        operation: "active-learning",
        dataset_name: guestRunConfig.dataset_name as LocalActiveLearningRequest["dataset_name"],
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        initial_labeled: activeLearningInitial,
        batch_size: activeLearningBatch,
        rounds: activeLearningRounds,
        random_state: 42,
      };
      const run = runCataloguedLocal<ActiveLearningResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === activeLearningGenerationRef.current) setActiveLearningProgress(message);
      });
      requestId = run.requestId;
      activeLearningRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === activeLearningGenerationRef.current) {
        setActiveLearningResult(output.result);
        setActiveLearningProvenance(output.provenance);
        setActiveLearningProgress("Local active-learning curves completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === activeLearningGenerationRef.current) {
        setActiveLearningError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || activeLearningRequestRef.current === requestId) {
        activeLearningRequestRef.current = null;
        if (generation === activeLearningGenerationRef.current) setActiveLearningLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, activeLearningInitial, activeLearningBatch, activeLearningRounds, runCataloguedLocal]);

  const cancelLocalActiveLearning = useCallback(() => {
    activeLearningGenerationRef.current++;
    if (activeLearningRequestRef.current !== null) cancelLocalRequest(activeLearningRequestRef.current);
    activeLearningRequestRef.current = null;
    setActiveLearningLoading(false);
    setActiveLearningProgress("Local active-learning curves canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalShapley = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setShapleyError("SHAP diagnostics currently support the seven seeded binary synthetic fixtures. Mapped CSV and multiclass data sources are not eligible yet.");
      setActivePanel("shapley");
      return;
    }
    if (guestRunConfig.n_samples < 40) {
      setShapleyError("SHAP diagnostics need at least 40 samples for a train/holdout split. Increase the sample count and rerun locally.");
      setActivePanel("shapley");
      return;
    }
    const generation = ++shapleyGenerationRef.current;
    setShapleyResult(null);
    setShapleyProvenance(null);
    setShapleyError("");
    setShapleyProgress("Starting local SHAP attributions…");
    setShapleyLoading(true);
    setActivePanel("shapley");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalShapleyRequest = {
        operation: "shapley",
        algorithm: guestRunConfig.algorithm as LocalShapleyRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalShapleyRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        sample_index: shapleySampleIndex,
        background_size: shapleyBackgroundSize,
        random_state: 42,
      };
      const run = runCataloguedLocal<ShapleyResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === shapleyGenerationRef.current) setShapleyProgress(message);
      });
      requestId = run.requestId;
      shapleyRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === shapleyGenerationRef.current) {
        setShapleyResult(output.result);
        setShapleyProvenance(output.provenance);
        setShapleyProgress("Local SHAP attributions completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === shapleyGenerationRef.current) {
        setShapleyError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || shapleyRequestRef.current === requestId) {
        shapleyRequestRef.current = null;
        if (generation === shapleyGenerationRef.current) setShapleyLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, shapleySampleIndex, shapleyBackgroundSize, runCataloguedLocal]);

  const cancelLocalShapley = useCallback(() => {
    shapleyGenerationRef.current++;
    if (shapleyRequestRef.current !== null) cancelLocalRequest(shapleyRequestRef.current);
    shapleyRequestRef.current = null;
    setShapleyLoading(false);
    setShapleyProgress("Local SHAP attributions canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalMulticlassShapley = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setMulticlassShapleyError("Multiclass SHAP diagnostics currently support the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use SHAP above; mapped CSV is not eligible yet.");
      setActivePanel("multiclass-shapley");
      return;
    }
    if (guestRunConfig.n_samples < 120) {
      setMulticlassShapleyError("Multiclass SHAP diagnostics need at least 120 samples for a train/holdout split. Increase the sample count and rerun locally.");
      setActivePanel("multiclass-shapley");
      return;
    }
    const generation = ++multiclassShapleyGenerationRef.current;
    setMulticlassShapleyResult(null);
    setMulticlassShapleyProvenance(null);
    setMulticlassShapleyError("");
    setMulticlassShapleyProgress("Starting local multiclass SHAP attributions…");
    setMulticlassShapleyLoading(true);
    setActivePanel("multiclass-shapley");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalMulticlassShapleyRequest = {
        operation: "multiclass-shapley",
        algorithm: guestRunConfig.algorithm as LocalMulticlassShapleyRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalMulticlassShapleyRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        sample_index: multiclassShapleySampleIndex,
        background_size: multiclassShapleyBackgroundSize,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassShapleyResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === multiclassShapleyGenerationRef.current) setMulticlassShapleyProgress(message);
      });
      requestId = run.requestId;
      multiclassShapleyRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === multiclassShapleyGenerationRef.current) {
        setMulticlassShapleyResult(output.result);
        setMulticlassShapleyProvenance(output.provenance);
        setMulticlassShapleyProgress("Local multiclass SHAP attributions completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === multiclassShapleyGenerationRef.current) {
        setMulticlassShapleyError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || multiclassShapleyRequestRef.current === requestId) {
        multiclassShapleyRequestRef.current = null;
        if (generation === multiclassShapleyGenerationRef.current) setMulticlassShapleyLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, multiclassShapleySampleIndex, multiclassShapleyBackgroundSize, runCataloguedLocal]);

  const cancelLocalMulticlassShapley = useCallback(() => {
    multiclassShapleyGenerationRef.current++;
    if (multiclassShapleyRequestRef.current !== null) cancelLocalRequest(multiclassShapleyRequestRef.current);
    multiclassShapleyRequestRef.current = null;
    setMulticlassShapleyLoading(false);
    setMulticlassShapleyProgress("Local multiclass SHAP attributions canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalFittedCalibration = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setFittedCalibrationError("Fitted calibration currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass data sources are not eligible yet.");
      setActivePanel("fitted-calibration");
      return;
    }
    if (guestRunConfig.n_samples < 100) {
      setFittedCalibrationError("Fitted calibration needs at least 100 samples for 60/20/20 train/calibration/test splits. Increase the sample count and rerun locally.");
      setActivePanel("fitted-calibration");
      return;
    }
    const generation = ++fittedCalibrationGenerationRef.current;
    setFittedCalibrationResult(null);
    setFittedCalibrationProvenance(null);
    setFittedCalibrationError("");
    setFittedCalibrationProgress("Starting local fitted calibration…");
    setFittedCalibrationLoading(true);
    setActivePanel("fitted-calibration");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalFittedCalibrationRequest = {
        operation: "fitted-calibration",
        algorithm: guestRunConfig.algorithm as LocalFittedCalibrationRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalFittedCalibrationRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        method: fittedCalibrationMethod,
        n_bins: fittedCalibrationBins,
        random_state: 42,
      };
      const run = runCataloguedLocal<FittedCalibrationResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === fittedCalibrationGenerationRef.current) setFittedCalibrationProgress(message);
      });
      requestId = run.requestId;
      fittedCalibrationRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === fittedCalibrationGenerationRef.current) {
        setFittedCalibrationResult(output.result);
        setFittedCalibrationProvenance(output.provenance);
        setFittedCalibrationProgress("Local fitted calibration completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === fittedCalibrationGenerationRef.current) {
        setFittedCalibrationError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || fittedCalibrationRequestRef.current === requestId) {
        fittedCalibrationRequestRef.current = null;
        if (generation === fittedCalibrationGenerationRef.current) setFittedCalibrationLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, fittedCalibrationMethod, fittedCalibrationBins, runCataloguedLocal]);

  const cancelLocalFittedCalibration = useCallback(() => {
    fittedCalibrationGenerationRef.current++;
    if (fittedCalibrationRequestRef.current !== null) cancelLocalRequest(fittedCalibrationRequestRef.current);
    fittedCalibrationRequestRef.current = null;
    setFittedCalibrationLoading(false);
    setFittedCalibrationProgress("Local fitted calibration canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalMulticlassTemperatureCalibration = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setMulticlassCalibrationError("Multiclass temperature calibration currently supports the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use fitted calibration above; mapped CSV is not eligible yet.");
      setActivePanel("multiclass-temperature-calibration");
      return;
    }
    if (guestRunConfig.n_samples < 150) {
      setMulticlassCalibrationError("Multiclass temperature calibration needs at least 150 samples for 60/20/20 train/calibration/test splits. Increase the sample count and rerun locally.");
      setActivePanel("multiclass-temperature-calibration");
      return;
    }
    const generation = ++multiclassCalibrationGenerationRef.current;
    setMulticlassCalibrationResult(null);
    setMulticlassCalibrationProvenance(null);
    setMulticlassCalibrationError("");
    setMulticlassCalibrationProgress("Starting local multiclass temperature calibration…");
    setMulticlassCalibrationLoading(true);
    setActivePanel("multiclass-temperature-calibration");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalMulticlassTemperatureCalibrationRequest = {
        operation: "multiclass-temperature-calibration",
        algorithm: guestRunConfig.algorithm as LocalMulticlassTemperatureCalibrationRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalMulticlassTemperatureCalibrationRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        n_bins: multiclassCalibrationBins,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassTemperatureCalibrationResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === multiclassCalibrationGenerationRef.current) setMulticlassCalibrationProgress(message);
      });
      requestId = run.requestId;
      multiclassCalibrationRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === multiclassCalibrationGenerationRef.current) {
        setMulticlassCalibrationResult(output.result);
        setMulticlassCalibrationProvenance(output.provenance);
        setMulticlassCalibrationProgress("Local multiclass temperature calibration completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === multiclassCalibrationGenerationRef.current) {
        setMulticlassCalibrationError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || multiclassCalibrationRequestRef.current === requestId) {
        multiclassCalibrationRequestRef.current = null;
        if (generation === multiclassCalibrationGenerationRef.current) setMulticlassCalibrationLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, multiclassCalibrationBins, runCataloguedLocal]);

  const cancelLocalMulticlassTemperatureCalibration = useCallback(() => {
    multiclassCalibrationGenerationRef.current++;
    if (multiclassCalibrationRequestRef.current !== null) cancelLocalRequest(multiclassCalibrationRequestRef.current);
    multiclassCalibrationRequestRef.current = null;
    setMulticlassCalibrationLoading(false);
    setMulticlassCalibrationProgress("Local multiclass temperature calibration canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalUploadedMulticlassTemperatureCalibration = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    if (!uploadedCsv) {
      setUploadedMulticlassError("Mapped-CSV multiclass calibration needs the original mapped CSV (matching sha, target, features, classes, and row counts). Re-select the file and mapping, then rerun locally.");
      setActivePanel("uploaded-multiclass-temperature-calibration");
      return;
    }
    if (uploadedCsv.classNames.length < 3) {
      setUploadedMulticlassError("Multiclass temperature calibration needs a mapped target with at least three classes. Binary mapped CSV uses fitted calibration / reliability diagnostics instead.");
      setActivePanel("uploaded-multiclass-temperature-calibration");
      return;
    }
    if (uploadedCsv.X.length < 150) {
      setUploadedMulticlassError("Mapped-CSV multiclass temperature calibration needs at least 150 complete rows for 60/20/20 train/calibration/test splits. Add rows and rerun locally.");
      setActivePanel("uploaded-multiclass-temperature-calibration");
      return;
    }
    const generation = ++uploadedMulticlassGenerationRef.current;
    setUploadedMulticlassResult(null);
    setUploadedMulticlassProvenance(null);
    setUploadedMulticlassError("");
    setUploadedMulticlassProgress("Starting mapped-CSV multiclass temperature calibration…");
    setUploadedMulticlassLoading(true);
    setActivePanel("uploaded-multiclass-temperature-calibration");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalUploadedMulticlassTemperatureCalibrationRequest = {
        operation: "uploaded-multiclass-temperature-calibration",
        algorithm: guestRunConfig.algorithm as LocalUploadedMulticlassTemperatureCalibrationRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        n_bins: uploadedMulticlassBins,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassTemperatureCalibrationResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === uploadedMulticlassGenerationRef.current) setUploadedMulticlassProgress(message);
      });
      requestId = run.requestId;
      uploadedMulticlassRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === uploadedMulticlassGenerationRef.current) {
        setUploadedMulticlassResult(output.result);
        setUploadedMulticlassProvenance(output.provenance);
        setUploadedMulticlassProgress("Local mapped-CSV multiclass temperature calibration completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === uploadedMulticlassGenerationRef.current) {
        setUploadedMulticlassError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || uploadedMulticlassRequestRef.current === requestId) {
        uploadedMulticlassRequestRef.current = null;
        if (generation === uploadedMulticlassGenerationRef.current) setUploadedMulticlassLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localCsvInput, uploadedMulticlassBins, runCataloguedLocal]);

  const cancelLocalUploadedMulticlassTemperatureCalibration = useCallback(() => {
    uploadedMulticlassGenerationRef.current++;
    if (uploadedMulticlassRequestRef.current !== null) cancelLocalRequest(uploadedMulticlassRequestRef.current);
    uploadedMulticlassRequestRef.current = null;
    setUploadedMulticlassLoading(false);
    setUploadedMulticlassProgress("Local mapped-CSV multiclass temperature calibration canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalUploadedMulticlassShapley = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    if (!uploadedCsv) {
      setUploadedShapleyError("Mapped-CSV multiclass SHAP needs the original mapped CSV (matching sha, target, features, classes, and row counts). Re-select the file and mapping, then rerun locally.");
      setActivePanel("uploaded-multiclass-shapley");
      return;
    }
    if (uploadedCsv.classNames.length < 3) {
      setUploadedShapleyError("Multiclass SHAP needs a mapped target with at least three classes. Binary mapped CSV uses the binary SHAP diagnostic instead.");
      setActivePanel("uploaded-multiclass-shapley");
      return;
    }
    if (uploadedCsv.X.length < 150) {
      setUploadedShapleyError("Mapped-CSV multiclass SHAP needs at least 150 complete rows for a stratified holdout. Add rows and rerun locally.");
      setActivePanel("uploaded-multiclass-shapley");
      return;
    }
    const generation = ++uploadedShapleyGenerationRef.current;
    setUploadedShapleyResult(null);
    setUploadedShapleyProvenance(null);
    setUploadedShapleyError("");
    setUploadedShapleyProgress("Starting mapped-CSV multiclass SHAP attributions…");
    setUploadedShapleyLoading(true);
    setActivePanel("uploaded-multiclass-shapley");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalUploadedMulticlassShapleyRequest = {
        operation: "uploaded-multiclass-shapley",
        algorithm: guestRunConfig.algorithm as LocalUploadedMulticlassShapleyRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        sample_index: uploadedShapleySampleIndex,
        background_size: uploadedShapleyBackgroundSize,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassShapleyResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === uploadedShapleyGenerationRef.current) setUploadedShapleyProgress(message);
      });
      requestId = run.requestId;
      uploadedShapleyRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === uploadedShapleyGenerationRef.current) {
        setUploadedShapleyResult(output.result);
        setUploadedShapleyProvenance(output.provenance);
        setUploadedShapleyProgress("Local mapped-CSV multiclass SHAP attributions completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === uploadedShapleyGenerationRef.current) {
        setUploadedShapleyError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || uploadedShapleyRequestRef.current === requestId) {
        uploadedShapleyRequestRef.current = null;
        if (generation === uploadedShapleyGenerationRef.current) setUploadedShapleyLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localCsvInput, uploadedShapleySampleIndex, uploadedShapleyBackgroundSize, runCataloguedLocal]);

  const cancelLocalUploadedMulticlassShapley = useCallback(() => {
    uploadedShapleyGenerationRef.current++;
    if (uploadedShapleyRequestRef.current !== null) cancelLocalRequest(uploadedShapleyRequestRef.current);
    uploadedShapleyRequestRef.current = null;
    setUploadedShapleyLoading(false);
    setUploadedShapleyProgress("Local mapped-CSV multiclass SHAP attributions canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalUploadedMulticlassPartialDependence = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    if (!uploadedCsv) {
      setUploadedPdpError("Mapped-CSV multiclass partial dependence needs the original mapped CSV (matching sha, target, features, classes, and row counts). Re-select the file and mapping, then rerun locally.");
      setActivePanel("uploaded-multiclass-partial-dependence");
      return;
    }
    if (uploadedCsv.classNames.length < 3) {
      setUploadedPdpError("Multiclass partial dependence needs a mapped target with at least three classes. Binary mapped CSV uses the binary PDP diagnostic instead.");
      setActivePanel("uploaded-multiclass-partial-dependence");
      return;
    }
    if (uploadedCsv.X.length < 150) {
      setUploadedPdpError("Mapped-CSV multiclass partial dependence needs at least 150 complete rows for a stratified held-out split. Add rows and rerun locally.");
      setActivePanel("uploaded-multiclass-partial-dependence");
      return;
    }
    const generation = ++uploadedPdpGenerationRef.current;
    setUploadedPdpResult(null);
    setUploadedPdpProvenance(null);
    setUploadedPdpError("");
    setUploadedPdpProgress("Starting mapped-CSV multiclass partial dependence…");
    setUploadedPdpLoading(true);
    setActivePanel("uploaded-multiclass-partial-dependence");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalUploadedMulticlassPartialDependenceRequest = {
        operation: "uploaded-multiclass-partial-dependence",
        algorithm: guestRunConfig.algorithm as LocalUploadedMulticlassPartialDependenceRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        feature_index: uploadedPdpFeature,
        grid_points: uploadedPdpGridPoints,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassPartialDependenceResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === uploadedPdpGenerationRef.current) setUploadedPdpProgress(message);
      });
      requestId = run.requestId;
      uploadedPdpRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === uploadedPdpGenerationRef.current) {
        setUploadedPdpResult(output.result);
        setUploadedPdpProvenance(output.provenance);
        setUploadedPdpProgress("Local mapped-CSV multiclass partial dependence completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === uploadedPdpGenerationRef.current) {
        setUploadedPdpError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || uploadedPdpRequestRef.current === requestId) {
        uploadedPdpRequestRef.current = null;
        if (generation === uploadedPdpGenerationRef.current) setUploadedPdpLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localCsvInput, uploadedPdpFeature, uploadedPdpGridPoints, runCataloguedLocal]);

  const cancelLocalUploadedMulticlassPartialDependence = useCallback(() => {
    uploadedPdpGenerationRef.current++;
    if (uploadedPdpRequestRef.current !== null) cancelLocalRequest(uploadedPdpRequestRef.current);
    uploadedPdpRequestRef.current = null;
    setUploadedPdpLoading(false);
    setUploadedPdpProgress("Local mapped-CSV multiclass partial dependence canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalUploadedMulticlassCounterfactual = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    if (!uploadedCsv) {
      setUploadedCfError("Mapped-CSV multiclass counterfactual search needs the original mapped CSV (matching sha, target, features, classes, and row counts). Re-select the file and mapping, then rerun locally.");
      setActivePanel("uploaded-multiclass-counterfactual");
      return;
    }
    if (uploadedCsv.classNames.length < 3) {
      setUploadedCfError("Multiclass counterfactual search needs a mapped target with at least three classes. Binary mapped CSV uses the binary counterfactual diagnostic instead.");
      setActivePanel("uploaded-multiclass-counterfactual");
      return;
    }
    if (uploadedCsv.X.length < 150) {
      setUploadedCfError("Mapped-CSV multiclass counterfactual search needs at least 150 complete rows for a stratified held-out split. Add rows and rerun locally.");
      setActivePanel("uploaded-multiclass-counterfactual");
      return;
    }
    const generation = ++uploadedCfGenerationRef.current;
    setUploadedCfResult(null);
    setUploadedCfProvenance(null);
    setUploadedCfError("");
    setUploadedCfProgress("Starting mapped-CSV multiclass counterfactual search…");
    setUploadedCfLoading(true);
    setActivePanel("uploaded-multiclass-counterfactual");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalUploadedMulticlassCounterfactualRequest = {
        operation: "uploaded-multiclass-counterfactual",
        algorithm: guestRunConfig.algorithm as LocalUploadedMulticlassCounterfactualRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        immutable_feature_index: uploadedCfImmutable,
        random_state: 42,
      };
      const run = runCataloguedLocal<MulticlassCounterfactualResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === uploadedCfGenerationRef.current) setUploadedCfProgress(message);
      });
      requestId = run.requestId;
      uploadedCfRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === uploadedCfGenerationRef.current) {
        setUploadedCfResult(output.result);
        setUploadedCfProvenance(output.provenance);
        setUploadedCfProgress("Local mapped-CSV multiclass counterfactual search completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === uploadedCfGenerationRef.current) {
        setUploadedCfError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || uploadedCfRequestRef.current === requestId) {
        uploadedCfRequestRef.current = null;
        if (generation === uploadedCfGenerationRef.current) setUploadedCfLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localCsvInput, uploadedCfImmutable, runCataloguedLocal]);

  const cancelLocalUploadedMulticlassCounterfactual = useCallback(() => {
    uploadedCfGenerationRef.current++;
    if (uploadedCfRequestRef.current !== null) cancelLocalRequest(uploadedCfRequestRef.current);
    uploadedCfRequestRef.current = null;
    setUploadedCfLoading(false);
    setUploadedCfProgress("Local mapped-CSV multiclass counterfactual search canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalHyperparameterSearch = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const tunableParams = [...(localClassifierParameterKeys(guestRunConfig.algorithm) ?? [])];
    const paramValues = hyperparameterCandidatesText.split(",").map((part) => Number(part.trim())).filter((value) => Number.isFinite(value));
    if (!tunableParams.includes(hyperparameterParamName)) {
      setHyperparameterSearchError(`${hyperparameterParamName} is not a tunable parameter for ${guestRunConfig.algorithm}. Choose one of: ${tunableParams.join(", ") || "none available"}.`);
      setActivePanel("hyperparameter-search");
      return;
    }
    if (paramValues.length < 2 || paramValues.length > 12 || new Set(paramValues).size !== paramValues.length) {
      setHyperparameterSearchError("Enter 2 to 12 distinct finite candidate values separated by commas.");
      setActivePanel("hyperparameter-search");
      return;
    }
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setHyperparameterSearchError("Hyperparameter search currently supports the seeded synthetic classification fixtures. Mapped CSV and custom-point sources are not eligible yet.");
      setActivePanel("hyperparameter-search");
      return;
    }
    if (!supportsLocalHyperparameterSearch(localFirstSelection)) {
      setHyperparameterSearchError(guestRunConfig.n_samples < 20
        ? "Local hyperparameter search needs at least 20 samples for its train/validation/test splits. Increase the sample count and rerun locally."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.6)} neighbors for this search training split.`
          : "This configuration exceeds the supported local hyperparameter-search limits.");
      setActivePanel("hyperparameter-search");
      return;
    }
    const generation = ++hyperparameterSearchGenerationRef.current;
    setHyperparameterSearchResult(null);
    setHyperparameterSearchProvenance(null);
    setHyperparameterSearchError("");
    setHyperparameterSearchProgress("Starting local hyperparameter search…");
    setHyperparameterSearchLoading(true);
    setActivePanel("hyperparameter-search");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalHyperparameterSearchRequest = {
        operation: "hyperparameter-search",
        algorithm: guestRunConfig.algorithm as LocalHyperparameterSearchRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalHyperparameterSearchRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        param_name: hyperparameterParamName,
        param_values: paramValues,
        scoring: hyperparameterScoring,
        random_state: 42,
      };
      const run = runCataloguedLocal<HyperparameterSearchResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === hyperparameterSearchGenerationRef.current) setHyperparameterSearchProgress(message);
      });
      requestId = run.requestId;
      hyperparameterSearchRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === hyperparameterSearchGenerationRef.current) {
        setHyperparameterSearchResult(output.result);
        setHyperparameterSearchProvenance(output.provenance);
        setHyperparameterSearchProgress("Local hyperparameter search completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === hyperparameterSearchGenerationRef.current) {
        setHyperparameterSearchError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || hyperparameterSearchRequestRef.current === requestId) {
        hyperparameterSearchRequestRef.current = null;
        if (generation === hyperparameterSearchGenerationRef.current) setHyperparameterSearchLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, hyperparameterParamName, hyperparameterCandidatesText, hyperparameterScoring, runCataloguedLocal]);

  const cancelLocalHyperparameterSearch = useCallback(() => {
    hyperparameterSearchGenerationRef.current++;
    if (hyperparameterSearchRequestRef.current !== null) cancelLocalRequest(hyperparameterSearchRequestRef.current);
    hyperparameterSearchRequestRef.current = null;
    setHyperparameterSearchLoading(false);
    setHyperparameterSearchProgress("Local hyperparameter search canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalHyperparameterGridSearch = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const tunableParams = [...(localClassifierParameterKeys(guestRunConfig.algorithm) ?? [])];
    const parseCandidates = (text: string) => text.split(",").map((part) => Number(part.trim())).filter((value) => Number.isFinite(value));
    const valuesA = parseCandidates(hyperparameterGridCandidatesAText);
    const valuesB = parseCandidates(hyperparameterGridCandidatesBText);
    const validList = (values: number[]) => values.length >= 2 && values.length <= 8 && new Set(values).size === values.length;
    if (!tunableParams.includes(hyperparameterGridParamA) || !tunableParams.includes(hyperparameterGridParamB) || hyperparameterGridParamA === hyperparameterGridParamB) {
      setHyperparameterGridError(`Choose two different tunable parameters for ${guestRunConfig.algorithm}. Available: ${tunableParams.join(", ") || "none available"}.`);
      setActivePanel("hyperparameter-grid-search");
      return;
    }
    if (!validList(valuesA) || !validList(valuesB)) {
      setHyperparameterGridError("Enter 2 to 8 distinct finite candidate values for each parameter, separated by commas.");
      setActivePanel("hyperparameter-grid-search");
      return;
    }
    if (valuesA.length * valuesB.length > 24) {
      setHyperparameterGridError(`That grid expands to ${valuesA.length * valuesB.length} fits; the limit is 24. Reduce the candidate lists.`);
      setActivePanel("hyperparameter-grid-search");
      return;
    }
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setHyperparameterGridError("Hyperparameter grid search currently supports the seeded synthetic classification fixtures. Mapped CSV and custom-point sources are not eligible yet.");
      setActivePanel("hyperparameter-grid-search");
      return;
    }
    if (!supportsLocalHyperparameterSearch(localFirstSelection)) {
      setHyperparameterGridError(guestRunConfig.n_samples < 20
        ? "Local hyperparameter grid search needs at least 20 samples for its train/validation/test splits. Increase the sample count and rerun locally."
        : "This configuration exceeds the supported local hyperparameter-grid-search limits.");
      setActivePanel("hyperparameter-grid-search");
      return;
    }
    const generation = ++hyperparameterGridGenerationRef.current;
    setHyperparameterGridResult(null);
    setHyperparameterGridProvenance(null);
    setHyperparameterGridError("");
    setHyperparameterGridProgress("Starting local hyperparameter grid search…");
    setHyperparameterGridLoading(true);
    setActivePanel("hyperparameter-grid-search");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalHyperparameterGridSearchRequest = {
        operation: "hyperparameter-grid-search",
        algorithm: guestRunConfig.algorithm as LocalHyperparameterGridSearchRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalHyperparameterGridSearchRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        param_grid: { [hyperparameterGridParamA]: valuesA, [hyperparameterGridParamB]: valuesB },
        scoring: hyperparameterGridScoring,
        random_state: 42,
      };
      const run = runCataloguedLocal<HyperparameterGridResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === hyperparameterGridGenerationRef.current) setHyperparameterGridProgress(message);
      });
      requestId = run.requestId;
      hyperparameterGridRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === hyperparameterGridGenerationRef.current) {
        setHyperparameterGridResult(output.result);
        setHyperparameterGridProvenance(output.provenance);
        setHyperparameterGridProgress("Local hyperparameter grid search completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === hyperparameterGridGenerationRef.current) {
        setHyperparameterGridError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || hyperparameterGridRequestRef.current === requestId) {
        hyperparameterGridRequestRef.current = null;
        if (generation === hyperparameterGridGenerationRef.current) setHyperparameterGridLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, hyperparameterGridParamA, hyperparameterGridParamB, hyperparameterGridCandidatesAText, hyperparameterGridCandidatesBText, hyperparameterGridScoring, runCataloguedLocal]);

  const cancelLocalHyperparameterGridSearch = useCallback(() => {
    hyperparameterGridGenerationRef.current++;
    if (hyperparameterGridRequestRef.current !== null) cancelLocalRequest(hyperparameterGridRequestRef.current);
    hyperparameterGridRequestRef.current = null;
    setHyperparameterGridLoading(false);
    setHyperparameterGridProgress("Local hyperparameter grid search canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalBiasVariance = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setBiasVarianceError("Bias–variance decomposition currently supports the seeded synthetic classification fixtures. Mapped CSV and custom-point sources are not eligible yet.");
      setActivePanel("bias-variance");
      return;
    }
    if (!supportsLocalHyperparameterSearch(localFirstSelection)) {
      setBiasVarianceError(guestRunConfig.n_samples < 50
        ? "Local bias–variance decomposition needs at least 50 samples (each class needs at least ten for its bootstrap splits). Increase the sample count and rerun locally."
        : "This configuration exceeds the supported local bias–variance limits.");
      setActivePanel("bias-variance");
      return;
    }
    const generation = ++biasVarianceGenerationRef.current;
    setBiasVarianceResult(null);
    setBiasVarianceProvenance(null);
    setBiasVarianceError("");
    setBiasVarianceProgress("Starting local bias–variance decomposition…");
    setBiasVarianceLoading(true);
    setActivePanel("bias-variance");
    let requestId: number | string | null = null;
    try {
      const localHyperparameters: Record<string, number> = Object.fromEntries(
        Object.entries(guestRunConfig.hyperparameters)
          .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
      );
      const request: LocalBiasVarianceRequest = {
        operation: "bias-variance",
        algorithm: guestRunConfig.algorithm as LocalBiasVarianceRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalBiasVarianceRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        n_bootstrap: biasVarianceBootstrap,
        random_state: 42,
      };
      const run = runCataloguedLocal<BiasVarianceResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === biasVarianceGenerationRef.current) setBiasVarianceProgress(message);
      });
      requestId = run.requestId;
      biasVarianceRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === biasVarianceGenerationRef.current) {
        setBiasVarianceResult(output.result);
        setBiasVarianceProvenance(output.provenance);
        setBiasVarianceProgress("Local bias–variance decomposition completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === biasVarianceGenerationRef.current) {
        setBiasVarianceError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || biasVarianceRequestRef.current === requestId) {
        biasVarianceRequestRef.current = null;
        if (generation === biasVarianceGenerationRef.current) setBiasVarianceLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, biasVarianceBootstrap, runCataloguedLocal]);

  const cancelLocalBiasVariance = useCallback(() => {
    biasVarianceGenerationRef.current++;
    if (biasVarianceRequestRef.current !== null) cancelLocalRequest(biasVarianceRequestRef.current);
    biasVarianceRequestRef.current = null;
    setBiasVarianceLoading(false);
    setBiasVarianceProgress("Local bias–variance decomposition canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalCalibration = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    const localHyperparameters: Record<string, number> = Object.fromEntries(
      Object.entries(guestRunConfig.hyperparameters)
        .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
    );
    const canRun = uploadedCsv
      ? supportsLocalUploadedCalibration({ algorithm: guestRunConfig.algorithm, hyperparameters: localHyperparameters, X: uploadedCsv.X, y: uploadedCsv.y, bins: calibrationBins })
      : supportsLocalCalibration(localFirstSelection);
    if (!canRun) {
      const message = guestRunConfig.n_samples < 12
        ? "Local calibration diagnostics need at least 12 samples for a stratified held-out split. Increase the sample count and rerun locally."
        : guestRunConfig.dataset_name === "uploaded-csv" && !uploadedCsv
          ? "The mapped CSV no longer matches the displayed result. Re-select the original file and mapping before computing reliability."
          : guestRunConfig.dataset_name === "uploaded-csv"
            ? "Local CSV reliability requires a binary target, at least three rows per class and a classifier configuration within the local fit limits."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local calibration limits.";
      setCalibrationError(message);
      setActivePanel("calibration");
      return;
    }
    if (!uploadedCsv && !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setCalibrationError("Local calibration diagnostics require one of the seeded binary synthetic fixtures.");
      setActivePanel("calibration");
      return;
    }

    const generation = ++calibrationGenerationRef.current;
    setCalibrationResult(null);
    setCalibrationProvenance(null);
    setCalibrationError("");
    setCalibrationProgress("Starting local held-out calibration diagnostics…");
    setCalibrationLoading(true);
    setActivePanel("calibration");
    let requestId: number | string | null = null;
    try {
      const request: LocalCalibrationRequest | LocalUploadedCalibrationRequest = uploadedCsv ? {
        operation: "uploaded-calibration",
        algorithm: guestRunConfig.algorithm as LocalUploadedCalibrationRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        n_bins: calibrationBins,
        random_state: 42,
      } : {
        operation: "calibration",
        algorithm: guestRunConfig.algorithm as LocalCalibrationRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalCalibrationRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        n_bins: calibrationBins,
        random_state: 42,
      };
      const run = runCataloguedLocal<LocalCalibrationResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === calibrationGenerationRef.current) setCalibrationProgress(message);
      });
      requestId = run.requestId;
      calibrationRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === calibrationGenerationRef.current) {
        setCalibrationResult(output.result);
        setCalibrationProvenance(output.provenance);
        setCalibrationProgress("Local reliability diagnostics completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === calibrationGenerationRef.current) {
        setCalibrationError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || calibrationRequestRef.current === requestId) {
        calibrationRequestRef.current = null;
        if (generation === calibrationGenerationRef.current) setCalibrationLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, localCsvInput, calibrationBins, runCataloguedLocal]);

  const cancelLocalCalibration = useCallback(() => {
    calibrationGenerationRef.current++;
    if (calibrationRequestRef.current !== null) cancelLocalRequest(calibrationRequestRef.current);
    calibrationRequestRef.current = null;
    setCalibrationLoading(false);
    setCalibrationProgress("Local calibration diagnostics canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalFairness = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv"
      && localCsvInput
      && localCsvInput.sha256 === guestRunConfig.source_sha256
      && localCsvInput.targetName === guestRunConfig.target_name
      && JSON.stringify(localCsvInput.featureNames) === JSON.stringify(guestRunConfig.feature_names)
      && JSON.stringify(localCsvInput.classNames) === JSON.stringify(guestRunConfig.class_names)
      && localCsvInput.sourceRowCount === guestRunConfig.source_row_count
      && localCsvInput.excludedRows === guestRunConfig.excluded_row_count
      && localCsvInput.X.length === guestRunConfig.n_samples
      ? localCsvInput
      : null;
    const featureCount = uploadedCsv?.featureNames.length ?? 2;
    const groupFeatureIndex = Math.min(fairnessFeature, featureCount - 1);
    const localHyperparameters: Record<string, number> = Object.fromEntries(
      Object.entries(guestRunConfig.hyperparameters)
        .filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
    );
    const canRun = uploadedCsv
      ? supportsLocalUploadedFairness({ algorithm: guestRunConfig.algorithm, hyperparameters: localHyperparameters, X: uploadedCsv.X, y: uploadedCsv.y, groupFeatureIndex, groupQuantile: fairnessQuantile })
      : supportsLocalFairness(localFirstSelection);
    if (!canRun) {
      const message = guestRunConfig.n_samples < 40
        ? "Exploratory group diagnostics need at least 40 mapped or generated rows. Increase the sample count and rerun locally."
        : guestRunConfig.dataset_name === "uploaded-csv" && !uploadedCsv
          ? "The mapped CSV no longer matches the displayed result. Re-select the original file and mapping before computing groups."
          : guestRunConfig.dataset_name === "uploaded-csv"
            ? "CSV group diagnostics require a binary target, at least four rows per class, a valid mapped feature and classifier settings within the local fit limits."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local subgroup limits.";
      setFairnessError(message);
      setActivePanel("fairness");
      return;
    }
    if (!uploadedCsv && !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) {
      setFairnessError("Local feature-slice diagnostics require one of the seeded binary synthetic fixtures or a mapped binary CSV.");
      setActivePanel("fairness");
      return;
    }

    setFairnessFeature(groupFeatureIndex);
    const generation = ++fairnessGenerationRef.current;
    setFairnessResult(null);
    setFairnessProvenance(null);
    setFairnessError("");
    setFairnessProgress("Starting local subgroup evaluation…");
    setFairnessLoading(true);
    setActivePanel("fairness");
    let requestId: number | string | null = null;
    try {
      const request: LocalFairnessRequest | LocalUploadedFairnessRequest = uploadedCsv ? {
        operation: "uploaded-fairness",
        algorithm: guestRunConfig.algorithm as LocalUploadedFairnessRequest["algorithm"],
        hyperparameters: localHyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        group_feature_index: groupFeatureIndex,
        group_quantile: fairnessQuantile,
        random_state: 42,
      } : {
        operation: "fairness",
        algorithm: guestRunConfig.algorithm as LocalFairnessRequest["algorithm"],
        dataset_name: guestRunConfig.dataset_name as LocalFairnessRequest["dataset_name"],
        hyperparameters: localHyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        group_feature: groupFeatureIndex === 0 ? "feature-1" : "feature-2",
        group_quantile: fairnessQuantile,
        random_state: 42,
      } as LocalFairnessRequest;
      const run = runCataloguedLocal<LocalFairnessResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === fairnessGenerationRef.current) setFairnessProgress(message);
      });
      requestId = run.requestId;
      fairnessRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === fairnessGenerationRef.current) {
        setFairnessResult(output.result);
        setFairnessProvenance(output.provenance);
        setFairnessProgress("Local subgroup metrics completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === fairnessGenerationRef.current) {
        setFairnessError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || fairnessRequestRef.current === requestId) {
        fairnessRequestRef.current = null;
        if (generation === fairnessGenerationRef.current) setFairnessLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, localCsvInput, fairnessFeature, fairnessQuantile, runCataloguedLocal]);

  const cancelLocalFairness = useCallback(() => {
    fairnessGenerationRef.current++;
    if (fairnessRequestRef.current !== null) cancelLocalRequest(fairnessRequestRef.current);
    fairnessRequestRef.current = null;
    setFairnessLoading(false);
    setFairnessProgress("Local subgroup diagnostics canceled.");
  }, [cancelLocalRequest]);

  const fetchLocalRobustness = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    const uploadedCsv = guestRunConfig.dataset_name === "uploaded-csv" ? localCsvInput : null;
    if (!isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && !uploadedCsv) {
      setRobustnessError("Local shift diagnostics require mapped binary CSV data or one of the seeded binary synthetic fixtures.");
      setActivePanel("robustness");
      return;
    }
    if (!uploadedCsv && !supportsLocalRobustness(localFirstSelection)) {
      setRobustnessError(guestRunConfig.n_samples < 40
        ? "Robustness diagnostics need at least 40 generated samples. Increase the sample count and rerun locally."
        : "This classifier configuration exceeds the supported local robustness limits.");
      setActivePanel("robustness");
      return;
    }
    if (uploadedCsv && !supportsLocalUploadedRobustness({ algorithm: guestRunConfig.algorithm, hyperparameters: guestRunConfig.hyperparameters, X: uploadedCsv.X, y: uploadedCsv.y })) {
      setRobustnessError("CSV shift diagnostics need at least 40 complete rows, a supported binary classifier and a bounded fit. CSV values remain in this browser.");
      setActivePanel("robustness");
      return;
    }

    const generation = ++robustnessGenerationRef.current;
    setRobustnessResult(null);
    setRobustnessProvenance(null);
    setRobustnessError("");
    setRobustnessProgress("Starting local robustness evaluation…");
    setRobustnessLoading(true);
    setActivePanel("robustness");
    let requestId: number | string | null = null;
    try {
      const request: LocalRobustnessRequest | LocalUploadedRobustnessRequest = uploadedCsv ? {
        operation: "uploaded-robustness",
        algorithm: guestRunConfig.algorithm as LocalUploadedRobustnessRequest["algorithm"],
        hyperparameters: guestRunConfig.hyperparameters,
        X: uploadedCsv.X,
        y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames,
        class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sha256,
        row_ids: uploadedCsv.rowIds,
        shift_kind: robustnessShiftKind,
        shift_feature_index: Math.min(robustnessFeature, uploadedCsv.X[0].length - 1),
        shift_value: robustnessShiftValue,
        positive_prevalence: robustnessPositivePrevalence,
        random_state: 42,
      } : {
        operation: "robustness",
        algorithm: guestRunConfig.algorithm,
        dataset_name: guestRunConfig.dataset_name,
        hyperparameters: guestRunConfig.hyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        shift_kind: robustnessShiftKind,
        shift_feature: robustnessFeature === 0 ? "feature-1" : "feature-2",
        shift_value: robustnessShiftValue,
        positive_prevalence: robustnessPositivePrevalence,
        random_state: 42,
      } as LocalRobustnessRequest;
      const run = runCataloguedLocal<LocalRobustnessResult>(request as unknown as Record<string, unknown>, (message) => {
        if (generation === robustnessGenerationRef.current) setRobustnessProgress(message);
      });
      requestId = run.requestId;
      robustnessRequestRef.current = requestId;
      const output = await run.promise;
      if (generation === robustnessGenerationRef.current) {
        setRobustnessResult(output.result);
        setRobustnessProvenance(output.provenance);
        setRobustnessProgress("Local robustness comparison completed.");
      }
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError") && generation === robustnessGenerationRef.current) {
        setRobustnessError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (requestId === null || robustnessRequestRef.current === requestId) {
        robustnessRequestRef.current = null;
        if (generation === robustnessGenerationRef.current) setRobustnessLoading(false);
      }
    }
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, localCsvInput, robustnessShiftKind, robustnessFeature, robustnessShiftValue, robustnessPositivePrevalence, runCataloguedLocal]);

  const cancelLocalRobustness = useCallback(() => {
    robustnessGenerationRef.current++;
    if (robustnessRequestRef.current !== null) cancelLocalRequest(robustnessRequestRef.current);
    robustnessRequestRef.current = null;
    setRobustnessLoading(false);
    setRobustnessProgress("Local robustness analysis canceled.");
  }, [cancelLocalRequest]);

  const handleCustomDatasetReady = (datasetId: string, name: string) => {
    if (name === "uploaded") {
      useAppStore.getState().setUploadedDatasetId(datasetId);
      setDataSource("upload");
    } else {
      useAppStore.getState().setCustomDatasetId(datasetId);
      setDataSource("custom");
    }
    useAppStore.getState().setDatasetName(name);
  };

  const clearUploadedCsv = useCallback((resetSource = true) => {
    resultGenerationRef.current++;
    if (localRequestRef.current !== null) {
      cancelLocalRequest(localRequestRef.current);
      localRequestRef.current = null;
    }
    setLocalLoading(false);
    setLoading(false);
    setLocalCsvInput(null);
    setLocalCsvMode(false);
    useAppStore.getState().setUploadedDatasetId(null);
    useAppStore.getState().setCustomDatasetId(null);
    if (resetSource) {
      useAppStore.getState().setDatasetName("blobs");
      setDataSource("synthetic");
    }
    setResult(null);
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalError("");
    setLocalProgress("CSV selection cleared; any active local run was canceled.");
  }, [cancelLocalRequest]);

  const handleCsvHandoffReadStart = useCallback(() => {
    clearUploadedCsv(false);
    setCsvHandoff(null);
  }, [clearUploadedCsv]);

  const handleInlineCsvHandoff = useCallback((file: File, targetName: string, featureNames: string[]) => {
    clearUploadedCsv();
    setCsvHandoff({ file, targetName, featureNames });
    setDataSource("upload");
  }, [clearUploadedCsv]);

  const handleUploadedDatasetReady = (dataset: LocalCsvRunInput | { source: "legacy-api"; datasetId: string; fileName: string }) => {
    clearUploadedCsv();
    if (dataset.source === "legacy-api") {
      useAppStore.getState().setUploadedDatasetId(dataset.datasetId);
      setDataSource("upload");
      useAppStore.getState().setDatasetName("uploaded");
      return;
    }
    setLocalCsvInput(dataset);
    useAppStore.getState().setFamily("classification");
    useAppStore.getState().setUploadedDatasetId(null);
    useAppStore.getState().setDatasetName("uploaded");
    setAlgorithm("logistic-regression");
    setDataSource("upload");
    setLocalError("");
    setLocalProgress(`Mapped ${dataset.X.length} complete rows for local classification. ${dataset.excludedRows} rows with missing or nonnumeric mapped values are excluded.`);
  };

  const handleCanvasClick = async (e: React.MouseEvent<HTMLDivElement>) => {
    if (!result) return;
    const canvasEl = canvasRef.current;
    if (!canvasEl) return;
    const rect = canvasEl.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const w = rect.width;
    const h = rect.height;

    if (px < 0 || px > w || py < 0 || py > h) return;

    let bounds: { x_min: number; x_max: number; y_min: number; y_max: number } | null = null;
    if (isClass(result)) bounds = result.grid_bounds;
    else if (isReg(result)) bounds = result.grid_bounds;
    else if (isClust(result)) bounds = result.grid_bounds;

    if (!bounds) return;
    const { x_min, x_max, y_min, y_max } = bounds;
    const dataX = (px / w) * (x_max - x_min) + x_min;
    const dataY = ((h - py) / h) * (y_max - y_min) + y_min;

    if (learningMode && family === "classification") {
      if ((dataSource === "upload" && localCsvInput) || dataSource === "custom") {
        setExplainResult(null);
        setExplainPoint(null);
        setExplainError("Point explanations are unavailable for this data source because the plotted axes do not preserve the fitted model's original feature space.");
        setExplainLoading(false);
        setActivePanel("explain");
        return;
      }
      const point: [number, number] = [dataX, dataY];
      setExplainPoint(point);
      setExplainResult(null);
      setExplainError("");
      setExplainProvenance(null);
      setExplainLoading(false);
      setActivePanel("explain");
      if (localFirstMode) {
        if (explainRequestRef.current !== null) cancelLocalRequest(explainRequestRef.current);
        explainRequestRef.current = null;
        const generation = ++explainGenerationRef.current;
        const datasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"];
        const classifiers = ["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron"];
        if (!datasets.includes(datasetName) || !classifiers.includes(algorithm) || !localFirstEligible) {
          setExplainProgress("Local explanation is unavailable for this setup. Use the explicit server action below if you want to send this seeded request to the API.");
          return;
        }
        setExplainLoading(true);
        setExplainProgress("Starting the bounded local prediction explanation…");
        try {
          const run = runCataloguedLocal<ExplainPredictionResponse>({
            operation: "prediction-explanation",
            algorithm,
            dataset_name: datasetName,
            hyperparameters: localClassificationParameters(algorithm, hyperparameters),
            point,
            noise,
            n_samples: nSamples,
          }, (message) => {
            if (generation === explainGenerationRef.current) setExplainProgress(message);
          });
          explainRequestRef.current = run.requestId;
          const output = await run.promise;
          if (generation === explainGenerationRef.current) {
            setExplainResult(output.result);
            setExplainProvenance(output.provenance);
            setExplainProgress(`Computed locally with scikit-learn ${output.provenance.scikit_learn_version}.`);
          }
        } catch (err) {
          if (!(err instanceof DOMException && err.name === "AbortError") && generation === explainGenerationRef.current) {
            setExplainError(err instanceof Error ? err.message : String(err));
          }
        } finally {
          if (generation === explainGenerationRef.current) {
            explainRequestRef.current = null;
            setExplainLoading(false);
          }
        }
        return;
      }
      const generation = ++explainGenerationRef.current;
      try {
        setExplainLoading(true);
        const res = await explainPrediction({ algorithm, dataset_name: datasetName, hyperparameters, point, noise, n_samples: nSamples });
        if (generation === explainGenerationRef.current) {
          setExplainResult(res);
          setExplainProvenance(null);
          setExplainProgress("Computed by the Confluence API.");
        }
      } catch (err) {
        if (generation === explainGenerationRef.current) setExplainError(err instanceof Error ? err.message : String(err));
      } finally {
        if (generation === explainGenerationRef.current) setExplainLoading(false);
      }
    } else if (showPointEditor) {
      if (hasMappedLocalCsv || dataSource === "custom") setActivePanel("decision");
      else fetchDecisionPath([dataX, dataY]);
    }
  };

  const runServerPredictionExplanation = async () => {
    if (!explainPoint) return;
    if (explainRequestRef.current !== null) {
      cancelLocalRequest(explainRequestRef.current);
      explainRequestRef.current = null;
    }
    const generation = ++explainGenerationRef.current;
    setExplainLoading(true);
    setExplainError("");
    setExplainProvenance(null);
    setExplainProgress("Sending this seeded dataset and point to the Confluence API by request…");
    try {
      const response = await explainPrediction({
        algorithm,
        dataset_name: datasetName,
        hyperparameters,
        point: explainPoint,
        noise,
        n_samples: nSamples,
      });
      if (generation === explainGenerationRef.current) {
        setExplainResult(response);
        setExplainProvenance(null);
        setExplainProgress("Computed by the Confluence API at your request.");
      }
    } catch (error) {
      if (generation === explainGenerationRef.current) setExplainError(error instanceof Error ? error.message : String(error));
    } finally {
      if (generation === explainGenerationRef.current) setExplainLoading(false);
    }
  };

  const showMetricsBtn = family === "classification" || family === "regression" || family === "clustering";
  const learnAccuracyAnswer = family === "classification" && classMetrics && Number.isFinite(classMetrics.accuracy)
    && classMetrics.accuracy >= 0 && classMetrics.accuracy <= 1
    ? classMetrics.accuracy
    : null;

  // Sidebar and its resize handle use their current desktop width; right panel=224px when synthetic.
  // Base app navbar, audience mode row and interpretation note; context panels are measured below.
  const sidebarW = winW >= 768 ? sidebarWidth : 0;
  const rightPanelW = winW >= 1024 ? 224 : 0;
  const navbarH = 132;
  const toolbarH = 56; // p-3 top+bottom + ~32px buttons
  const padX = 48;
  const padY = 48;
  const audienceContextH = audienceMode === "learn"
    ? (winW < 640 ? 128 : 104)
    : audienceMode === "research"
      ? (winW < 1024 ? 440 : 256)
      : 0;
  const canvasW = chooseCanvasDimension(canvasViewport.width, winW - sidebarW - rightPanelW - padX);
  const canvasH = chooseCanvasDimension(canvasViewport.height, winH - navbarH - audienceContextH - toolbarH - padY);

  return (
    <div className="flex-1 flex flex-col overflow-hidden">
      {audienceMode === "learn" && (
        <section aria-labelledby="learn-context-title" className="border-b border-border bg-card/40 px-3 py-3 md:px-5">
          <h1 id="learn-context-title" className="text-sm font-semibold">Learn this experiment</h1>
          <p className="mt-1 text-xs text-muted-foreground">{audienceModeIntro} {algorithmInfo?.label ?? algorithm}: {algorithmInfo?.description ?? "The selected algorithm computes an output from the chosen data."}</p>
          <ol className="mt-2 grid gap-1 text-xs leading-5 sm:grid-cols-3" aria-label="Guided experiment steps">
            <li><span className="font-semibold">1. Notice:</span> choose the data and model, then note which patterns the plot should preserve.</li>
            <li><span className="font-semibold">2. Predict:</span> before opening results, estimate whether accuracy on examples kept out of model fitting will reach 80%.</li>
            <li><span className="font-semibold">3. Check:</span> run the model, open Metrics, then change one setting and compare the new evaluation.</li>
          </ol>
          <div className="mt-2 rounded border border-border/70 px-2.5 py-2 text-xs leading-5" aria-label="Prediction question">
            <p><span className="font-semibold">Prediction question:</span> On the current classifier’s evaluation of examples kept out of model fitting, did it correctly classify at least 80%?</p>
            {learnAccuracyAnswer === null
              ? <p className="mt-1 text-muted-foreground">Answer unavailable until current classification metrics finish. Open Metrics to calculate them; this question does not use a preset answer.</p>
              : <details className="mt-1">
                  <summary className="w-fit cursor-pointer font-medium underline underline-offset-2">Reveal answer from this run</summary>
                  <p className="mt-1">{learnAccuracyAnswer >= 0.8 ? "Yes" : "No"}: accuracy, the share classified correctly in the examples kept out of model fitting, is {(learnAccuracyAnswer * 100).toFixed(1)}% ({learnAccuracyAnswer >= 0.8 ? "at least" : "below"} 80%). Accuracy can hide poor results for a less common class, so also inspect per-class precision and recall.</p>
                </details>}
          </div>
          {family === "classification" && <details className="mt-1 text-[11px] text-muted-foreground">
            <summary className="w-fit cursor-pointer underline underline-offset-2">Glossary</summary>
            <dl className="mt-1 grid gap-x-3 gap-y-1 sm:grid-cols-[max-content_1fr]">
              <dt className="font-medium text-foreground">Held-out examples</dt><dd>Examples excluded from model fitting and used afterward to evaluate predictions.</dd>
              <dt className="font-medium text-foreground">Accuracy</dt><dd>Correct predictions divided by all evaluated examples. With uneven class counts, this can hide weak results for a smaller class.</dd>
              <dt className="font-medium text-foreground">Precision</dt><dd>Of the examples predicted as a class, the share that truly belong to that class.</dd>
              <dt className="font-medium text-foreground">Recall</dt><dd>Of the examples that truly belong to a class, the share the model finds.</dd>
            </dl>
          </details>}
          <p className="mt-1 text-[11px] text-muted-foreground">A concept path about sigmoid and thresholds is also available at <a className="underline underline-offset-2" href="/learn">Learn</a>. This mode works without AI Copilot or an account.</p>
        </section>
      )}
      {audienceMode === "research" && (
        <section aria-labelledby="research-evidence-title" className="border-b border-border bg-card/40 px-3 py-3 md:px-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0 flex-1">
              <h1 id="research-evidence-title" className="text-sm font-semibold">Research evidence</h1>
              <p className="mt-1 text-xs text-muted-foreground">{audienceModeIntro}</p>
              <dl className="mt-3 grid gap-x-5 gap-y-1 text-xs sm:grid-cols-2 lg:grid-cols-4">
                <div><dt className="text-muted-foreground">Algorithm</dt><dd>{algorithmInfo?.label ?? algorithm} ({algorithm})</dd></div>
                <div><dt className="text-muted-foreground">Data selection</dt><dd>{isLocalBuiltinClassificationDataset(datasetName) && dataSource === "synthetic" ? "registered scikit-learn built-in" : dataSource} · {datasetName}{uploadedDatasetId ? ` · ${uploadedDatasetId}` : customDatasetId ? ` · ${customDatasetId}` : ""}</dd></div>
                <div><dt className="text-muted-foreground">Rows / grid resolution</dt><dd>{nSamples} · {resolution} × {resolution}</dd></div>
                <div><dt className="text-muted-foreground">Hyperparameters</dt><dd className="break-all font-mono">{JSON.stringify(hyperparameters)}</dd></div>
              </dl>
            </div>
            <div className="w-full min-w-0 lg:w-[min(48%,34rem)]">
              <h2 className="text-xs font-semibold">Current response values</h2>
              <pre className="mt-1 max-h-40 overflow-auto rounded border border-border bg-background p-2 text-[10px] leading-4">{JSON.stringify(researchOutput, null, 2)}</pre>
              <p className="mt-1 break-words text-[10px] text-muted-foreground">
                {localProvenance
                  ? `Runtime provenance: Pyodide ${localProvenance.pyodide_version}, Python ${localProvenance.python_version}, scikit-learn ${localProvenance.scikit_learn_version}, NumPy ${localProvenance.numpy_version}, seed ${localProvenance.seed}, core SHA-256 ${localProvenance.ml_core_sha256}${localProvenance.worker_elapsed_ms === undefined ? "" : `, worker wall time ${localProvenance.worker_elapsed_ms} ms including runtime/package loading`}.`
                  : result
                    ? "Runtime and package version provenance is not included in this result response."
                    : "No result is available; runtime and package provenance are unavailable."}
              </p>
            </div>
          </div>
        </section>
      )}
      {/* Toolbar */}
      <div className="flex items-center gap-1.5 p-2 md:p-3 border-b border-border bg-card/50 flex-wrap">
        {/* Data source selector */}
        <div className="flex rounded-md border border-border overflow-hidden">
          {(["synthetic", "upload", "inline", "custom", "generator"] as DataSource[]).map((ds) => (
            <button
              key={ds}
              onClick={() => {
                if (ds !== "upload") {
                  setLocalCsvInput(null);
                  setLocalCsvMode(false);
                }
                setDataSource(ds);
                if (ds === "custom") setShowPointEditor(true);
                else setShowPointEditor(false);
              }}
              className={`px-2 md:px-2.5 py-1 text-[9px] md:text-[10px] font-medium transition-colors ${
                dataSource === ds ? "bg-primary text-primary-foreground" : "text-foreground hover:bg-accent"
              }`}
            >
              {ds === "synthetic" ? "Synth" : ds === "upload" ? "CSV" : ds === "inline" ? "Paste" : ds === "custom" ? "Draw" : "Gen"}
            </button>
          ))}
        </div>

        <div className="w-px h-6 bg-border hidden sm:block" />

        <button onClick={localLoading ? cancelLocalPreview : localCsvInput ? localCsvRunEligible ? startLocalCsvRun : undefined : dataSource === "custom" ? localCustomPointsRunEligible ? startLocalCustomPointsRun : customDatasetId ? startServerRun : undefined : localFirstEligible ? startLocalFirstRun : startServerRun} disabled={loading || Boolean(localCsvInput && !localCsvRunEligible) || Boolean(dataSource === "custom" && !localCustomPointsRunEligible && !customDatasetId)} className="px-2.5 md:px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-[10px] md:text-xs font-medium hover:bg-primary/90 disabled:opacity-50 transition-colors">
          {loading ? "Computing..." : localLoading ? "Cancel local run" : localCsvInput ? localCsvRunEligible ? "Run locally" : "Choose supported classifier" : dataSource === "custom" ? localCustomPointsRunEligible ? "Run locally" : customDatasetId ? "Run with server" : "Add points to continue" : localFirstEligible ? "Run locally" : localFirstMode || localFirstCandidate ? "Run with server" : "Run"}
        </button>
        {localCsvInput && localCsvRunEligible && <span className="max-w-xl text-[10px] text-muted-foreground">Mapped CSV rows stay in this browser. The pinned Pyodide runtime preloads during idle time when your connection allows; otherwise the first local run downloads it. After starting, configuration changes recompute locally.</span>}
        {localCsvInput && !localCsvRunEligible && <span className="max-w-xl text-[10px] text-muted-foreground">{localCsvRunReason} The CSV panel’s explicit legacy server upload action remains available.</span>}
        {dataSource === "custom" && <span className="max-w-xl text-[10px] text-muted-foreground">{localCustomPointsRunEligible ? "Local runs fit the classifier from the plotted points in this browser. Once started, point or configuration changes recompute locally." : `${localCustomPointsRunReason} You can still submit points explicitly through the legacy server action in the point editor.`}</span>}
        {localFirstCandidate && <button type="button" onClick={startServerRun} disabled={loading || localLoading} className="px-2.5 md:px-3 py-1.5 rounded-md border border-border text-foreground text-[10px] md:text-xs font-medium hover:bg-accent disabled:opacity-50" aria-label="Use the existing server-backed run for this configuration">Use server</button>}
        {localFirstCandidate && <span className="max-w-xl text-[10px] text-muted-foreground">{localFirstEligible ? "This bounded preset runs in a browser worker. The pinned Pyodide runtime preloads during idle time when your connection allows; otherwise the first run downloads it. After choosing Run locally, setting changes in this view stay on-device; the existing server path remains available by choice." : `${localFirstLimitReason ?? "This configuration is not supported by the local worker."} The existing server path is available by explicit choice.`}</span>}

        {!localFirstEligible && family === "regression" && ["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"].includes(algorithm) && dataSource === "synthetic" && ["sine", "diabetes", "diabetes-full"].includes(datasetName) && !uploadedDatasetId && !customDatasetId && nSamples <= 1000 && resolution <= 120 && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalRegressionPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local regression preview" : `Run ${algorithm === "decision-tree-regressor" ? "Decision Tree Regressor" : algorithm === "svr-linear" ? "Linear SVR" : algorithm === "svr-rbf" ? "RBF SVR" : algorithm === "svr-poly" ? "Polynomial SVR" : algorithm === "random-forest-regressor" ? "Random Forest Regressor" : algorithm === "gradient-boosting-regressor" ? "Gradient Boosting Regressor" : algorithm === "gaussian-process-regressor" ? "Gaussian Process Regressor" : algorithm === "mlp-regressor" ? "MLP Regressor" : algorithm} locally with Pyodide`}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">{datasetName === "sine" ? "Seeded sine-cosine observations with controlled Gaussian target noise." : datasetName === "diabetes" ? "The 442-row sklearn Diabetes dataset uses standardized BMI and S5 to predict a quantitative progression measure. No synthetic noise is added; this model is for a teaching dataset, not diagnosis." : "The same 442-row sklearn Diabetes dataset uses all 10 standardized inputs; PCA projects them to two displayed axes before fitting. No synthetic noise is added; this model is for a teaching dataset, not diagnosis."} Linear regression fits a plane, Ridge uses L2 regularization, Lasso encourages sparse coefficients with L1 regularization, ElasticNet mixes L1/L2 penalties, SVR fits an epsilon-insensitive tube (epsilon fixed at 0.1), a decision tree partitions feature space into constant predictions, and KNN averages the selected number of nearest training targets. Random Forest averages seeded trees fitted to bootstrap samples; Gradient Boosting adds shallow trees sequentially to reduce residual error. Gaussian Process returns a posterior mean and latent-function standard deviation using a fixed Constant×RBF kernel; alpha regularizes the training covariance. MLP Regressor learns a one-hidden-layer nonlinear mapping over 500 iterations with a fixed seed. SVR, KNN, ensembles, Gaussian Process and MLP enforce local compute caps.</span>
          </>
        )}

        {!localFirstEligible && family === "classification" && algorithm === "logistic-regression" && dataSource === "synthetic" && datasetName === "blobs" && !uploadedDatasetId && !customDatasetId && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local preview" : "Run local preview with Pyodide"}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">First run downloads pinned Python runtime files from jsDelivr; uses generated blobs data.</span>
          </>
        )}
        {!localFirstEligible && family === "classification" && algorithm === "gaussian-nb" && dataSource === "synthetic" && datasetName === "blobs" && !uploadedDatasetId && !customDatasetId && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalGaussianNBPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local preview" : "Run Gaussian Naive Bayes locally with Pyodide"}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">Uses generated blobs; first run downloads pinned Pyodide assets from jsDelivr. GaussianNB estimates independent per-class feature distributions.</span>
          </>
        )}
        {!localFirstEligible && family === "classification" && algorithm === "knn" && dataSource === "synthetic" && datasetName === "blobs" && !uploadedDatasetId && !customDatasetId && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalKNNPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local preview" : "Run KNN locally with Pyodide"}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">KNN votes among the selected nearest samples on standardized blobs; local work is bounded by a distance computation budget.</span>
          </>
        )}

        {!localFirstEligible && family === "classification" && algorithm === "decision-tree" && dataSource === "synthetic" && datasetName === "blobs" && !uploadedDatasetId && !customDatasetId && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalDecisionTreePreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local preview" : "Run decision tree locally with Pyodide"}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">Seeded depth-limited tree on generated blobs; first run downloads pinned Pyodide assets from jsDelivr.</span>
          </>
        )}

        {!localFirstEligible && family === "classification" && algorithm === "random-forest" && dataSource === "synthetic" && datasetName === "blobs" && !uploadedDatasetId && !customDatasetId && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalRandomForestPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local preview" : "Run Random Forest locally with Pyodide"}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">Seeded 100-tree maximum on generated blobs; local tree count is capped at 100 and the grid is compute-bounded.</span>
          </>
        )}

        {!localFirstEligible && family === "clustering" && algorithm === "kmeans" && dataSource === "synthetic" && isLocalDimReductionDataset(datasetName) && !uploadedDatasetId && !customDatasetId && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalKMeansPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local K-Means preview" : "Run K-Means locally with Pyodide"}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">Local K-Means uses the selected built-in dataset; first run downloads pinned Python runtime files from jsDelivr.</span>
          </>
        )}

        {showMetricsBtn && (
          <button
            onClick={() => {
              if (family === "classification" && hasMappedLocalCsv) {
                if (guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification") fetchLocalHeldoutMetrics();
                else {
                  setLocalMetricsError("Run a supported local classifier on the current mapped CSV before requesting held-out metrics. CSV values are not sent to the metrics API.");
                  setActivePanel("metrics");
                }
              }
              else if (family === "classification" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification") fetchLocalHeldoutMetrics();
              else if (family === "classification") fetchClassMetrics();
              else if (family === "regression") fetchRegMetrics();
              else fetchClustMetrics();
            }}
            aria-expanded={activePanel === "metrics"}
            aria-controls="analysis-inspector"
            className="px-2.5 md:px-3 py-1.5 rounded-md border border-border text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors"
          >
            Metrics
          </button>
        )}

        {family === "classification" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (
          <>
            <button onClick={fetchLocalPermutationImportance} aria-expanded={activePanel === "importance"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute held-out permutation importance locally">
              Importance
            </button>
            <button onClick={fetchLocalCalibration} aria-expanded={activePanel === "calibration"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute held-out reliability and calibration diagnostics locally">
              Reliability
            </button>
            <button onClick={fetchLocalFairness} aria-expanded={activePanel === "fairness"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compare held-out classifier metrics for user-selected exploratory feature slices locally">
              Groups
            </button>
            {(guestRunConfig.dataset_name !== "uploaded-csv" || hasMappedLocalCsv) &&
              <button onClick={fetchLocalRobustness} aria-expanded={activePanel === "robustness"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Measure classification performance before and after a controlled local distribution shift">
                Shift
              </button>
            }
            <button onClick={fetchLocalCounterfactual} aria-expanded={activePanel === "counterfactual"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Find a single-feature counterfactual for the first misclassified held-out sample locally">
              Counterfactual
            </button>
            <button onClick={fetchLocalMulticlassCounterfactual} aria-expanded={activePanel === "multiclass-counterfactual"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Find a single-feature counterfactual toward the true class for the first misclassified multiclass held-out sample locally">
              Multiclass counterfactual
            </button>
            <button onClick={fetchLocalPartialDependence} aria-expanded={activePanel === "partial-dependence"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute held-out partial dependence and ICE curves locally">
              PDP
            </button>
            <button onClick={fetchLocalMulticlassPartialDependence} aria-expanded={activePanel === "multiclass-partial-dependence"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute per-class held-out partial dependence and ICE curves locally">
              Multiclass PDP
            </button>
            <button onClick={fetchLocalImbalance} aria-expanded={activePanel === "imbalance"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Measure prevalence, resampling and threshold effects on held-out precision, recall and cost locally">
              Imbalance
            </button>
            <button onClick={fetchLocalHyperparameterSearch} aria-expanded={activePanel === "hyperparameter-search"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Sweep one hyperparameter on validation and report untouched-test metrics locally">
              Search
            </button>
            <button onClick={fetchLocalHyperparameterGridSearch} aria-expanded={activePanel === "hyperparameter-grid-search"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Sweep a two-parameter grid on validation and report untouched-test metrics locally">
              Grid search
            </button>
            <button onClick={fetchLocalBiasVariance} aria-expanded={activePanel === "bias-variance"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Decompose holdout Brier score into bias, variance, and residual over bootstrap refits locally">
              Bias–variance
            </button>
            <button onClick={fetchLocalAnomaly} aria-expanded={activePanel === "anomaly"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Fit a novelty detector on clean training rows and score planted anomalies on the holdout locally">
              Anomaly
            </button>
            <button onClick={fetchLocalActiveLearning} aria-expanded={activePanel === "active-learning"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compare uncertainty sampling against random querying on holdout accuracy locally">
              Active learning
            </button>
            <button onClick={fetchLocalShapley} aria-expanded={activePanel === "shapley"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute exact interventional Shapley attributions for one holdout sample locally">
              SHAP
            </button>
            <button onClick={fetchLocalMulticlassShapley} aria-expanded={activePanel === "multiclass-shapley"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute exact per-class interventional Shapley attributions for one multiclass holdout sample locally">
              Multiclass SHAP
            </button>
            <button onClick={fetchLocalFittedCalibration} aria-expanded={activePanel === "fitted-calibration"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Fit Platt or isotonic calibration on a separate split and compare raw versus fitted probabilities on the untouched test split locally">
              Fitted calibration
            </button>
            <button onClick={fetchLocalMulticlassTemperatureCalibration} aria-expanded={activePanel === "multiclass-temperature-calibration"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Fit a temperature on a separate calibration split for multiclass probabilities and compare raw versus tempered probabilities on the untouched test split locally">
              Multiclass calibration
            </button>
            <button onClick={fetchLocalUploadedMulticlassTemperatureCalibration} aria-expanded={activePanel === "uploaded-multiclass-temperature-calibration"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Fit temperature scaling for a mapped multiclass CSV target on a separate calibration split and compare raw versus tempered probabilities locally">
              Multiclass calibration (CSV)
            </button>
            <button onClick={fetchLocalUploadedMulticlassShapley} aria-expanded={activePanel === "uploaded-multiclass-shapley"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute exact per-class Shapley attributions for one mapped multiclass CSV holdout sample locally">
              Multiclass SHAP (CSV)
            </button>
            <button onClick={fetchLocalUploadedMulticlassPartialDependence} aria-expanded={activePanel === "uploaded-multiclass-partial-dependence"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute per-class partial dependence and ICE curves for a mapped multiclass CSV target locally">
              Multiclass PDP (CSV)
            </button>
            <button onClick={fetchLocalUploadedMulticlassCounterfactual} aria-expanded={activePanel === "uploaded-multiclass-counterfactual"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Find a single-feature counterfactual toward the true class for the first misclassified mapped multiclass CSV holdout sample locally">
              Multiclass counterfactual (CSV)
            </button>
          </>
        )}

        {family === "classification" && (
          <>
            {!(dataSource === "upload" && localCsvInput) && <>
              <button onClick={fetchCV} aria-expanded={activePanel === "cv"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">CV</button>
              <button onClick={fetchCoef} aria-expanded={activePanel === "coefficients"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Coef</button>
              <button onClick={fetchLC} aria-expanded={activePanel === "learning"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">LC</button>
              <LearningModeToggle
              enabled={learningMode}
              onToggle={setLearningMode}
              />
            </>}
            {algorithm === "decision-tree" && !(dataSource === "upload" && localCsvInput) && (
              <button onClick={() => setActivePanel("tree-build")} aria-expanded={activePanel === "tree-build"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Tree</button>
            )}
            <button onClick={() => setShowWrongPredictions(true)} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Wrong</button>
          </>
        )}

        {family === "regression" && (
          <>
          <button onClick={fetchRegCV} aria-expanded={activePanel === "cv"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">CV</button>
            <button onClick={fetchRegLC} aria-expanded={activePanel === "learning"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">LC</button>
          </>
        )}

        {family === "clustering" && (
          <button onClick={fetchElbow} aria-expanded={activePanel === "elbow"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Elbow</button>
        )}

        {(family === "classification" || family === "regression") && result && isClass(result) && (
          <button onClick={() => setShow3D(!show3D)} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors">
            {show3D ? "2D" : "3D"}
          </button>
        )}

        {/* Mobile-only: expose desktop-hidden analysis actions via More menu */}
        <button
          onClick={() => setShowMore((v) => !v)}
          aria-expanded={showMore}
          className="sm:hidden px-2.5 py-1.5 rounded-md border border-border text-foreground text-[10px] font-medium hover:bg-accent transition-colors min-h-[36px]"
        >
          {showMore ? "Less" : "More"}
        </button>

        <div className="ml-auto flex gap-1">
          <ExportButton
            canvasRef={canvasRef}
            metrics={(localHeldoutMetrics?.metrics ?? classMetrics ?? regMetrics ?? undefined) as Record<string, unknown> | undefined}
            config={{ algorithm, hyperparameters, datasetName }}
          />
        </div>
      </div>

      {(localLoading || localProgress || localError || localProvenance || serverError) && (
        <div className="px-3 py-2 border-b border-border bg-muted/40 text-xs" role="status" aria-live="polite" aria-busy={localLoading}>
          {localLoading && <p>{localProgress}</p>}
          {localError && <><p className="text-destructive">Local preview failed: {localError} {localCsvInput ? "The mapped CSV values were not sent to the server." : "Retry the local run or choose Use server for this configuration."}</p><button onClick={localCsvInput ? runLocalCsvPreview : runLocalForCurrentConfig} className="mt-1 rounded border border-border px-2 py-1 hover:bg-accent">Retry local preview</button></>}
          {localProvenance && <p>Local computation completed. See result provenance below.</p>}
          {!localLoading && !localError && !localProvenance && localProgress && <p>{localProgress}</p>}
          {serverError && <p className="text-destructive" role="alert">The explicitly selected legacy server run failed: {serverError}</p>}
        </div>
      )}
      {localComputeEstimate && <div className="px-3 pb-2"><ComputeEstimateNote estimate={localComputeEstimate} /></div>}

      {result && (
        <section className="px-3 py-3 border-b border-border bg-card text-xs" aria-labelledby="result-provenance-title">
          <h2 id="result-provenance-title" className="font-semibold text-foreground">Result provenance</h2>
          {!resultProvenance ? (
            <p className="mt-1 text-muted-foreground">Provenance is unavailable while the result is stale or a new request is pending.</p>
          ) : resultProvenance.mode === "api-result" ? (
            <div className="mt-1 space-y-1 text-muted-foreground">
              <p><span className="font-medium text-foreground">Mode:</span> {describeApiResultMode(resultProvenance.cacheHit)} · <span className="font-medium text-foreground">Source:</span> HTTP API</p>
              <p>Algorithm: {resultProvenance.algorithm} · Requested dataset: {resultProvenance.requestedDataset}</p>
              <p>Selected workspace source: {resultProvenance.selectedSource}{resultProvenance.sourceReference ? ` · session ${resultProvenance.sourceReference}` : ""} · Request: noise={resultProvenance.request.noise}, samples={resultProvenance.request.n_samples}, hyperparameters={JSON.stringify(resultProvenance.request.hyperparameters)}</p>
              <p>The API response does not echo the dataset revision or confirm which source supplied its input.</p>
              <p>Received by this browser: <time dateTime={resultProvenance.observedAt}>{new Date(resultProvenance.observedAt).toLocaleString()}</time> (client receipt time, not server run time)</p>
              <p>{describeApiCacheStatus(resultProvenance.cacheHit)}</p>
              <p>Runtime versions, seed, source-data revision, and run ID: unavailable in this response.</p>
            </div>
          ) : resultProvenance.mode === "local-computation" ? (
            <div className="mt-1 space-y-1 text-muted-foreground">
              <p><span className="font-medium text-foreground">Mode:</span> {resultProvenance.runtime.cache_hit ? "reused deterministic local result" : "live local computation"} · <span className="font-medium text-foreground">Source:</span> Pyodide Web Worker</p>
              <p>Algorithm: {resultProvenance.algorithm} · Dataset: {resultProvenance.dataset}</p>
              <p>Request: {JSON.stringify(resultProvenance.request)}</p>
              <p>Observed by this browser: <time dateTime={resultProvenance.observedAt}>{new Date(resultProvenance.observedAt).toLocaleString()}</time> (client completion time)</p>
              <p>Pyodide {resultProvenance.runtime.pyodide_version} · Python {resultProvenance.runtime.python_version} · scikit-learn {resultProvenance.runtime.scikit_learn_version} · scikit-image {resultProvenance.runtime.scikit_image_version} · NumPy {resultProvenance.runtime.numpy_version} · seed {resultProvenance.runtime.seed} · ml-core SHA-256 {resultProvenance.runtime.ml_core_sha256}{resultProvenance.runtime.worker_elapsed_ms === undefined ? "" : ` · worker wall time ${resultProvenance.runtime.worker_elapsed_ms} ms${resultProvenance.runtime.cache_hit ? " (original cached computation, includes runtime/package loading)" : " (includes runtime/package loading)"}`}</p>
              {resultProvenance.runtime.cache_hit && <p role="status">Exact deterministic result reused from this tab&apos;s bounded in-memory cache; no new worker computation was run.</p>}
              <p>This is worker-reported provenance for the displayed local result. It does not include a saved-run ID or server timestamp.</p>
            </div>
          ) : (
            <div className="mt-1 space-y-1 text-muted-foreground">
              <p><span className="font-medium text-foreground">Mode:</span> saved local replay · computation was not rerun</p>
              <p>Run ID: {resultProvenance.runId} · Algorithm: {resultProvenance.algorithm} · Dataset: {resultProvenance.dataset}</p>
              <p>Saved at: <time dateTime={resultProvenance.createdAt}>{new Date(resultProvenance.createdAt).toLocaleString()}</time> · Replayed by this browser at: <time dateTime={resultProvenance.observedAt}>{new Date(resultProvenance.observedAt).toLocaleString()}</time></p>
              <p>Request: {JSON.stringify(resultProvenance.request)}</p>
              <p>Worker: {resultProvenance.runtime.engine} · Pyodide {resultProvenance.runtime.pyodide_version} · Python {resultProvenance.runtime.python_version} · scikit-learn {resultProvenance.runtime.scikit_learn_version} · scikit-image {resultProvenance.runtime.scikit_image_version ?? "not loaded"} · NumPy {resultProvenance.runtime.numpy_version} · seed {resultProvenance.runtime.seed} · ml-core SHA-256 {resultProvenance.runtime.ml_core_sha256}{resultProvenance.runtime.worker_elapsed_ms === undefined ? "" : ` · worker wall time ${resultProvenance.runtime.worker_elapsed_ms} ms${resultProvenance.runtime.cache_hit ? " (original cached computation, includes runtime/package loading)" : " (includes runtime/package loading)"}`}{resultProvenance.runtime.cache_hit ? " · original result reused from this tab’s in-memory cache" : ""}</p>
            </div>
          )}
        </section>
      )}
      <GuestRunWorkspace
        result={isClass(result) || isReg(result) || (result !== null && "embedding" in result) ? result : isClust(result) ? asGuestClusteringResult(result) : null}
        config={guestRunConfig}
        provenance={guestRunRequestMatchesDisplayedResult ? localProvenance : null}
        sourceData={guestRunConfig?.family === "classification" && guestRunConfig.dataset_name === "uploaded-csv" && localCsvInput
          ? { X: localCsvInput.X, y: localCsvInput.y, row_ids: localCsvInput.rowIds }
          : null}
        onReplay={replayGuestRun}
        onRestoreConfig={restoreGuestConfig}
      />

      {/* Mobile-only overflow actions — same callbacks as desktop hidden buttons */}
      {showMore && (
        <div className="sm:hidden flex flex-wrap gap-1.5 px-2 pb-2 border-b border-border bg-card/50">
          {family === "classification" && (
            <>
              {!hasMappedLocalCsv && <>
                <button onClick={() => { fetchCV(); setShowMore(false); }} aria-expanded={activePanel === "cv"} aria-controls="analysis-inspector" className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Cross-Val</button>
                <button onClick={() => { fetchCoef(); setShowMore(false); }} aria-expanded={activePanel === "coefficients"} aria-controls="analysis-inspector" className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Coefficients</button>
                <button onClick={() => { fetchLC(); setShowMore(false); }} aria-expanded={activePanel === "learning"} aria-controls="analysis-inspector" className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Learn Curve</button>
              </>}
              {algorithm === "decision-tree" && !hasMappedLocalCsv && (
                <button onClick={() => { setActivePanel("tree-build"); setShowMore(false); }} aria-expanded={activePanel === "tree-build"} aria-controls="analysis-inspector" className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Tree</button>
              )}
              <button onClick={() => { setShowWrongPredictions(true); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Wrong Preds</button>
            </>
          )}
          {family === "regression" && (
            <>
              <button onClick={() => { fetchRegCV(); setShowMore(false); }} aria-expanded={activePanel === "cv"} aria-controls="analysis-inspector" className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Cross-Val</button>
              <button onClick={() => { fetchRegLC(); setShowMore(false); }} aria-expanded={activePanel === "learning"} aria-controls="analysis-inspector" className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Learn Curve</button>
            </>
          )}
          {family === "clustering" && (
            <button onClick={() => { fetchElbow(); setShowMore(false); }} aria-expanded={activePanel === "elbow"} aria-controls="analysis-inspector" className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Elbow</button>
          )}
        </div>
      )}

      <div className="flex flex-1 overflow-hidden flex-col md:flex-row">
        {/* Data source panels */}
        {dataSource === "upload" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <UploadPanel onDatasetReady={handleUploadedDatasetReady} onClear={() => clearUploadedCsv()} onStartRead={handleCsvHandoffReadStart} initialHandoff={csvHandoff} />
          </div>
        )}
        {dataSource === "inline" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <InlineDataEditor onDatasetReady={handleCustomDatasetReady} onLocalHandoff={handleInlineCsvHandoff} />
          </div>
        )}
        {dataSource === "custom" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <PointEditor
              width={250}
              height={250}
              nClasses={2}
              points={customPoints}
              onPointsChange={handleCustomPointsChange}
            />
            <p className="mt-2 text-[10px] text-muted-foreground">{localCustomPointsRunEligible ? `Ready for a local ${algorithm} fit with ${customPoints.length} points; no point coordinates leave this browser.` : localCustomPointsRunReason}</p>
            {localError && <p className="mt-2 text-[10px] text-destructive" role="alert">Local run failed: {localError}</p>}
            {localProgress && <p className="mt-1 text-[10px] text-muted-foreground" role="status">{localProgress}</p>}
            {customPoints.length >= 4 && (
              <>
                <button
                  onClick={async () => {
                    const points = customPoints.map(p => [p.x, p.y]);
                    const labels = customPoints.map(p => p.label);
                    setServerError("");
                    try {
                      const res = await fetch(`${API_URL}/api/datasets/custom`, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ points, labels, dataset_name: "custom" }),
                      });
                      if (!res.ok) throw new Error(`The legacy dataset upload failed (HTTP ${res.status}).`);
                      const data: unknown = await res.json();
                      if (!data || typeof data !== "object" || !("dataset_id" in data) || typeof data.dataset_id !== "string" || data.dataset_id.length === 0) {
                        throw new Error("The legacy dataset route returned an invalid dataset reference.");
                      }
                      handleCustomDatasetReady(data.dataset_id, "custom");
                    } catch (err) {
                      setServerError(err instanceof Error ? err.message : "The legacy dataset upload could not be completed.");
                    }
                  }}
                  className="w-full mt-3 px-3 py-2 rounded-md bg-primary text-primary-foreground text-sm font-medium hover:bg-primary/90 transition-colors"
                >
                  Send custom points to legacy server API
                </button>
                <p className="mt-2 text-[10px] text-muted-foreground">This compatibility action sends the plotted points to the retained FastAPI dataset route. Local classification is available from Run locally when the displayed point and classifier limits are met.</p>
              </>
            )}
          </div>
        )}
        {dataSource === "generator" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <DataGeneratorStudio
              onDatasetReady={(X, y, name) => {
                useAppStore.getState().setDatasetName(name);
                setCustomPoints(X.map((point, index) => ({ x: point[0], y: point[1], label: y[index] })));
                setDataSource("custom");
              }}
              runLocalExperiment={runCataloguedLocal}
              cancelLocalExperiment={cancelLocalRequest}
            />
          </div>
        )}

        {/* Main canvas area */}
        <div
          ref={canvasContainerRef}
          tabIndex={-1}
          aria-label="Experiment visualization"
          className="flex-1 flex items-center justify-center p-3 max-md:p-2 md:p-6 relative overflow-hidden min-h-0 mobile-canvas-wrap"
          onClick={handleCanvasClick}
        >
          {show3D && result && isClass(result) && (
            <div className="w-full max-w-[700px] aspect-[7/6] rounded-lg border border-border overflow-hidden">
              <Scene3D grid={result.grid} points={result.points} />
            </div>
          )}

          {!show3D && result && isClass(result) && (
            <ErrorBoundary>
              <HeatmapCanvas
                inspectable
                ref={canvasRef}
                grid={result.grid}
                contourLines={result.contour_lines}
                points={result.points}
                gridBounds={result.grid_bounds}
                width={canvasW}
                height={canvasH}
                vizMetadata={"viz_metadata" in result ? (result as { viz_metadata?: { original_features: number; displayed_dimensions: number; scaled: boolean; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null; feature_names?: string[]; class_names?: string[] } }).viz_metadata : null}
                ariaLabel={classificationHeatmapAriaLabel(result, algorithm, dataSource === "custom" ? "custom point editor" : dataSource === "upload" ? "uploaded dataset" : datasetName)}
              />
            </ErrorBoundary>
          )}
          {!show3D && result && isReg(result) && (
            <ErrorBoundary>
              <HeatmapCanvas
                inspectable
                ref={canvasRef}
                grid={result.grid}
                points={result.points}
                gridBounds={result.grid_bounds}
                width={canvasW}
                height={canvasH}
                colormap={regressionColormap}
                vizMetadata={"viz_metadata" in result ? (result as { viz_metadata?: { original_features: number; displayed_dimensions: number; scaled: boolean; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null; feature_names?: string[]; class_names?: string[] } }).viz_metadata : null}
              />
            </ErrorBoundary>
          )}
          {result && isReg(result) && result.algorithm === "gaussian-process-regressor" && Array.isArray(result.uncertainty_grid) && (
            <section className="w-full max-w-[700px] rounded-lg border border-border p-3" aria-labelledby="gp-uncertainty-title">
              <h3 id="gp-uncertainty-title" className="text-sm font-semibold text-foreground">Gaussian Process posterior standard deviation</h3>
              <p className="mt-1 text-xs text-muted-foreground">Color runs from lower to higher measured latent-function standard deviation within this grid. The numeric range is in target units; this is posterior uncertainty, not a calibrated coverage guarantee or observation-noise interval.</p>
              <ErrorBoundary>
                <HeatmapCanvas
                  inspectable
                  grid={result.uncertainty_grid}
                  points={result.points}
                  gridBounds={result.grid_bounds}
                  width={canvasW}
                  height={canvasH}
                  colormap={uncertaintyGridColormap(result.uncertainty_grid)}
                  ariaLabel={`Gaussian Process posterior standard deviation over the displayed feature grid, from ${Math.min(...result.uncertainty_grid.flat()).toPrecision(4)} to ${Math.max(...result.uncertainty_grid.flat()).toPrecision(4)} target units. Color is scaled within this grid.`}
                />
              </ErrorBoundary>
              <p className="text-[10px] text-muted-foreground">Measured standard deviation range: {Math.min(...result.uncertainty_grid.flat()).toPrecision(4)}–{Math.max(...result.uncertainty_grid.flat()).toPrecision(4)} target units.</p>
            </section>
          )}
          {!show3D && result && isClust(result) && (
            <ErrorBoundary>
              <ClusteringCanvas
                labelGrid={result.label_grid}
                points={result.points}
                sampleClusterLabels={Array.isArray(result.metrics.sample_cluster_labels) ? result.metrics.sample_cluster_labels as number[] : undefined}
                gridBounds={result.grid_bounds}
                width={canvasW}
                height={canvasH}
                vizMetadata={"viz_metadata" in result ? (result as { viz_metadata?: { original_features: number; displayed_dimensions: number; scaled: boolean; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null; feature_names?: string[]; class_names?: string[] } }).viz_metadata : null}
              />
            </ErrorBoundary>
          )}
          {!show3D && result && "embedding" in (result as Record<string, unknown>) && (
            <ErrorBoundary>
              <div className="space-y-2">
                <DimReductionCanvas embedding={(result as DimReductionResponse).embedding} points={(result as DimReductionResponse).points} width={canvasW} height={canvasH} info={(result as DimReductionResponse).info} />
                {(() => {
                  const embeddingResult = result as DimReductionResponse;
                  const inputDimensions = embeddingResult.points.X[0]?.length ?? 0;
                  const fallback = typeof embeddingResult.info.fallback === "string" ? embeddingResult.info.fallback : null;
                  const note = fallback
                    ? `${embeddingResult.algorithm} was unavailable in this runtime, so the result uses ${fallback}.`
                    : embeddingResult.algorithm === "lda"
                      ? `LDA is supervised: it uses the dataset class labels to construct up to ${embeddingResult.embedding[0]?.length ?? 0} displayed axes.`
                      : inputDimensions === 2 && embeddingResult.algorithm === "pca"
                        ? "This input dataset has 2 features and the chart shows 2 axes. PCA standardizes and rotates these coordinates, so this view does not reduce feature count."
                        : inputDimensions === 2
                          ? `This input dataset has ${inputDimensions} features and the chart shows 2 axes. This is a two-dimensional embedding view, not a reduction in feature count.`
                        : `The input has ${inputDimensions} features and the chart shows ${embeddingResult.embedding[0]?.length ?? 0} embedding coordinates. Local runs use standardized inputs and seed 42.`;
                  return <p className="max-w-3xl text-xs leading-relaxed text-muted-foreground" role="note">{note} Embedding axes and scale are algorithm-dependent and should not be interpreted as original feature units.</p>;
                })()}
              </div>
            </ErrorBoundary>
          )}

          {!result && !loading && <div className="text-muted-foreground text-sm">Click Run to visualize</div>}
          {loading && <div className="text-muted-foreground text-sm animate-pulse">Computing...</div>}

          {/* Visualization metadata badge */}
          {result && "viz_metadata" in result && (() => {
            const meta = (result as { viz_metadata?: { original_features: number; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null; scaled: boolean; feature_names?: string[] } }).viz_metadata;
            if (!meta) return null;
            return (
              <div className="absolute bottom-2 right-2 md:bottom-4 md:right-4 bg-card/90 border border-border rounded-lg px-2 py-1.5 md:px-3 md:py-2 text-[8px] md:text-[10px] text-muted-foreground backdrop-blur-sm max-w-[160px] md:max-w-[200px]">
                <div className="space-y-0.5">
                  {meta.pca_applied && (
                    <div className="text-[#255EBA] font-medium">
                      PCA 2D ({(meta.total_variance_explained! * 100).toFixed(0)}% var)
                    </div>
                  )}
                  <div>Features: {meta.original_features} → 2D</div>
                  {meta.feature_names && <div className="break-words">Mapped: {meta.feature_names.join(" · ")}</div>}
                  {meta.scaled && <div>Scaled: StandardScaler</div>}
                  {meta.pca_applied && meta.explained_variance_ratio && (
                    <div>PC1: {(meta.explained_variance_ratio[0] * 100).toFixed(1)}% | PC2: {(meta.explained_variance_ratio[1] * 100).toFixed(1)}%</div>
                  )}
                </div>
              </div>
            );
          })()}

          {/* Analysis panels overlay */}
          {activePanel && (
            <>
            <button
              type="button"
              aria-label="Dismiss analysis inspector"
              tabIndex={0}
              onClick={(event) => { event.stopPropagation(); setActivePanel(null); }}
              className="absolute inset-0 z-10 hidden bg-black/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring max-md:block"
            />
            <div
              id="analysis-inspector"
              role="region"
              aria-labelledby="analysis-inspector-title"
              tabIndex={-1}
              onClick={(event) => event.stopPropagation()}
              className="absolute top-2 left-2 md:top-4 md:left-4 w-[calc(100%-16px)] md:w-72 bg-card border border-border rounded-lg p-3 md:p-4 max-h-[70vh] md:max-h-[80vh] overflow-y-auto z-20 shadow-lg mobile-analysis-inspector"
            >
              <div className="max-md:mx-auto max-md:mb-2 max-md:h-1 max-md:w-10 max-md:rounded-full max-md:bg-border md:hidden" aria-hidden="true" />
              <div className="flex items-center justify-between mb-3">
                <span id="analysis-inspector-title" className="text-xs font-semibold text-foreground uppercase tracking-wide">
                  {activePanel === "metrics" ? "Metrics" : activePanel === "importance" ? "Permutation Importance" : activePanel === "calibration" ? "Reliability" : activePanel === "fairness" ? "Group Metrics" : activePanel === "robustness" ? "Robustness & Shift" : activePanel === "cv" ? "Cross-Validation" : activePanel === "coefficients" ? "Coefficients" : activePanel === "learning" ? "Learning Curve" : activePanel === "decision" ? "Decision Path" : activePanel === "elbow" ? "Elbow Plot" : activePanel === "explain" ? "Prediction Explanation" : activePanel === "tree-build" ? "Tree Builder" : "Recommend"}
                </span>
                <button ref={analysisPanelCloseRef} type="button" aria-label="Close analysis inspector" onClick={() => setActivePanel(null)} className="text-xs text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-md:min-w-[44px] max-md:min-h-[44px] max-md:flex max-md:items-center max-md:justify-center">Close</button>
              </div>
              {activePanel === "metrics" && classMetrics && <MetricsDashboard metrics={classMetrics} local={classMetricsLocal} datasetName={datasetName} />}
              {activePanel === "metrics" && family === "classification" && localMetricsLoading && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{localMetricsProgress || "Running classification evaluation…"}</p>}
              {activePanel === "metrics" && family === "classification" && localMetricsError && !guestRunRequestMatchesDisplayedResult && !hasMappedLocalCsv && <p className="text-xs text-destructive" role="alert">Classification evaluation unavailable: {localMetricsError}</p>}
              {activePanel === "metrics" && guestRunRequestMatchesDisplayedResult && localMetricsLoading && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{localMetricsProgress || "Computing held-out metrics locally…"}</p>}
              {activePanel === "metrics" && guestRunRequestMatchesDisplayedResult && localMetricsError && <p className="text-xs text-destructive" role="alert">Local held-out evaluation unavailable: {localMetricsError}</p>}
              {activePanel === "metrics" && hasMappedLocalCsv && !guestRunRequestMatchesDisplayedResult && localMetricsError && <p className="text-xs text-destructive" role="alert">Local held-out evaluation unavailable: {localMetricsError}</p>}
              {activePanel === "metrics" && guestRunRequestMatchesDisplayedResult && localHeldoutMetrics && <LocalHeldoutMetrics result={localHeldoutMetrics} classNames={localHeldoutClassNames} dataDescription={localHeldoutDataDescription} preprocessingNote={localHeldoutPreprocessingNote} />}
              {activePanel === "importance" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && <PermutationImportancePanel inputDescription={guestRunConfig.dataset_name === "uploaded-csv" ? `Mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}…, ${guestRunConfig.n_samples} rows · ${guestRunConfig.feature_names.length} features` : `Seeded ${guestRunConfig.dataset_name} · noise ${guestRunConfig.noise}`} result={permutationImportance} provenance={permutationProvenance} scoring={permutationScoring} repeats={permutationRepeats} loading={permutationLoading} error={permutationError} progress={permutationProgress} onScoringChange={setPermutationScoring} onRepeatsChange={setPermutationRepeats} onRun={fetchLocalPermutationImportance} onCancel={cancelLocalPermutationImportance} />}
              {activePanel === "importance" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before computing permutation importance.</p>}
              {activePanel === "calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <LocalCalibrationPanel inputDescription={guestRunConfig.dataset_name === "uploaded-csv" ? `mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}…, ${guestRunConfig.n_samples} rows, ${guestRunConfig.feature_names.length} features, positive class “${guestRunConfig.class_names[1]}”` : `seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator parameters unavailable"})`} result={calibrationResult} provenance={calibrationProvenance} bins={calibrationBins} loading={calibrationLoading} error={calibrationError} progress={calibrationProgress} onBinsChange={setCalibrationBins} onRun={fetchLocalCalibration} onCancel={cancelLocalCalibration} />}
              {activePanel === "calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && guestRunConfig.dataset_name !== "uploaded-csv" && !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <p className="text-xs text-muted-foreground" role="status">Local calibration currently supports the seven seeded binary synthetic fixtures. Multiclass and other data sources are not eligible for this held-out diagnostic.</p>}
              {activePanel === "calibration" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before computing reliability diagnostics.</p>}
              {activePanel === "fairness" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <LocalFairnessPanel inputDescription={guestRunConfig.dataset_name === "uploaded-csv" ? `mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}…, ${guestRunConfig.n_samples} rows · binary target “${guestRunConfig.target_name}” · positive class “${guestRunConfig.class_names[1]}”` : `seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator parameters unavailable"})`} featureNames={guestRunConfig.dataset_name === "uploaded-csv" ? guestRunConfig.feature_names : ["Feature 1", "Feature 2"]} result={fairnessResult} provenance={fairnessProvenance} feature={fairnessFeature} quantile={fairnessQuantile} loading={fairnessLoading} error={fairnessError} progress={fairnessProgress} onFeatureChange={setFairnessFeature} onQuantileChange={setFairnessQuantile} onRun={fetchLocalFairness} onCancel={cancelLocalFairness} />}
              {activePanel === "fairness" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && guestRunConfig.dataset_name !== "uploaded-csv" && !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <p className="text-xs text-muted-foreground" role="status">Local feature-slice diagnostics currently support the seven seeded binary synthetic fixtures. Multiclass and other data sources are not eligible.</p>}
              {activePanel === "fairness" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before comparing feature slices.</p>}
              {activePanel === "robustness" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) || (guestRunConfig.dataset_name === "uploaded-csv" && localCsvInput !== null)) && <LocalRobustnessPanel inputDescription={guestRunConfig.dataset_name === "uploaded-csv" ? `mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}…, ${guestRunConfig.n_samples} rows · binary target “${guestRunConfig.target_name}” · positive class “${guestRunConfig.class_names[1]}”` : `seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} featureNames={guestRunConfig.dataset_name === "uploaded-csv" ? guestRunConfig.feature_names : ["Feature 1", "Feature 2"]} standardizedFeatureShift={guestRunConfig.dataset_name === "uploaded-csv"} result={robustnessResult} provenance={robustnessProvenance} shiftKind={robustnessShiftKind} feature={robustnessFeature} shiftValue={robustnessShiftValue} positivePrevalence={robustnessPositivePrevalence} loading={robustnessLoading} error={robustnessError} progress={robustnessProgress} onShiftKindChange={setRobustnessShiftKind} onFeatureChange={setRobustnessFeature} onShiftValueChange={setRobustnessShiftValue} onPositivePrevalenceChange={setRobustnessPositivePrevalence} onRun={fetchLocalRobustness} onCancel={cancelLocalRobustness} />}
              {activePanel === "robustness" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && !(guestRunConfig.dataset_name === "uploaded-csv" && localCsvInput !== null) && <p className="text-xs text-muted-foreground" role="status">Local shift diagnostics currently support mapped binary CSV and the seven seeded binary synthetic fixtures. Multiclass and other data sources are not eligible.</p>}
              {activePanel === "robustness" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before measuring a shift.</p>}
              {activePanel === "counterfactual" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <CounterfactualPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={counterfactualResult} provenance={counterfactualProvenance} immutableFeature={counterfactualImmutable} loading={counterfactualLoading} error={counterfactualError} progress={counterfactualProgress} onImmutableChange={setCounterfactualImmutable} onRun={fetchLocalCounterfactual} onCancel={cancelLocalCounterfactual} />}
              {activePanel === "counterfactual" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local counterfactual search currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass sources are not eligible yet.</p>}
              {activePanel === "counterfactual" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before searching for a counterfactual.</p>}
              {activePanel === "multiclass-counterfactual" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name) && <MulticlassCounterfactualPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={multiclassCounterfactualResult} provenance={multiclassCounterfactualProvenance} immutableFeature={multiclassCounterfactualImmutable} loading={multiclassCounterfactualLoading} error={multiclassCounterfactualError} progress={multiclassCounterfactualProgress} onImmutableChange={setMulticlassCounterfactualImmutable} onRun={fetchLocalMulticlassCounterfactual} onCancel={cancelLocalMulticlassCounterfactual} />}
              {activePanel === "multiclass-counterfactual" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local multiclass counterfactual search currently supports the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use counterfactual search above; mapped CSV is not eligible yet.</p>}
              {activePanel === "multiclass-counterfactual" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported multiclass classification locally before searching for a counterfactual.</p>}
              {activePanel === "partial-dependence" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <PartialDependencePanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={partialDependenceResult} provenance={partialDependenceProvenance} feature={partialDependenceFeature} gridPoints={partialDependenceGridPoints} loading={partialDependenceLoading} error={partialDependenceError} progress={partialDependenceProgress} onFeatureChange={setPartialDependenceFeature} onGridPointsChange={setPartialDependenceGridPoints} onRun={fetchLocalPartialDependence} onCancel={cancelLocalPartialDependence} />}
              {activePanel === "partial-dependence" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local partial dependence currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass sources are not eligible yet.</p>}
              {activePanel === "partial-dependence" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before computing partial dependence.</p>}
              {activePanel === "multiclass-partial-dependence" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name) && <MulticlassPartialDependencePanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={multiclassPdpResult} provenance={multiclassPdpProvenance} feature={multiclassPdpFeature} gridPoints={multiclassPdpGridPoints} loading={multiclassPdpLoading} error={multiclassPdpError} progress={multiclassPdpProgress} onFeatureChange={setMulticlassPdpFeature} onGridPointsChange={setMulticlassPdpGridPoints} onRun={fetchLocalMulticlassPartialDependence} onCancel={cancelLocalMulticlassPartialDependence} />}
              {activePanel === "multiclass-partial-dependence" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local multiclass partial dependence currently supports the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use PDP above; mapped CSV is not eligible yet.</p>}
              {activePanel === "multiclass-partial-dependence" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported multiclass classification locally before computing per-class partial dependence.</p>}
              {activePanel === "imbalance" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <ImbalancePanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={imbalanceResult} provenance={imbalanceProvenance} targetPrevalence={imbalancePrevalence} resampling={imbalanceResampling} classWeight={imbalanceClassWeight} threshold={imbalanceThreshold} costFalsePositive={imbalanceCostFp} costFalseNegative={imbalanceCostFn} loading={imbalanceLoading} error={imbalanceError} progress={imbalanceProgress} onTargetPrevalenceChange={setImbalancePrevalence} onResamplingChange={setImbalanceResampling} onClassWeightChange={setImbalanceClassWeight} onThresholdChange={setImbalanceThreshold} onCostFalsePositiveChange={setImbalanceCostFp} onCostFalseNegativeChange={setImbalanceCostFn} onRun={fetchLocalImbalance} onCancel={cancelLocalImbalance} />}
              {activePanel === "imbalance" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local imbalance diagnostics currently support the seven seeded binary synthetic fixtures. Mapped CSV and multiclass sources are not eligible yet.</p>}
              {activePanel === "imbalance" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before measuring imbalance effects.</p>}
              {activePanel === "anomaly" && guestRunRequestMatchesDisplayedResult && isLocalSyntheticClassificationDataset(guestRunConfig?.dataset_name ?? "") && <AnomalyPanel inputDescription={`Seeded ${guestRunConfig?.dataset_name} fixture · noise ${guestRunConfig?.noise} (${localBuiltin2dDatasetCapability(guestRunConfig?.dataset_name ?? "")?.generatorParameter ?? "generator details unavailable"})`} result={anomalyResult} provenance={anomalyProvenance} detector={anomalyDetector} contamination={anomalyContamination} nAnomalies={anomalyCount} loading={anomalyLoading} error={anomalyError} progress={anomalyProgress} onDetectorChange={setAnomalyDetector} onContaminationChange={setAnomalyContamination} onNAnomaliesChange={setAnomalyCount} onRun={fetchLocalAnomaly} onCancel={cancelLocalAnomaly} />}
              {activePanel === "anomaly" && guestRunRequestMatchesDisplayedResult && (guestRunConfig?.dataset_name === "uploaded-csv" || !isLocalSyntheticClassificationDataset(guestRunConfig?.dataset_name ?? "")) && <p className="text-xs text-muted-foreground" role="status">Local anomaly diagnostics currently support the seeded synthetic fixtures. Mapped CSV and custom-point sources are not eligible yet.</p>}
              {activePanel === "anomaly" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before fitting a novelty detector.</p>}
              {activePanel === "active-learning" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <ActiveLearningPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={activeLearningResult} provenance={activeLearningProvenance} initialLabeled={activeLearningInitial} batchSize={activeLearningBatch} rounds={activeLearningRounds} loading={activeLearningLoading} error={activeLearningError} progress={activeLearningProgress} onInitialLabeledChange={setActiveLearningInitial} onBatchSizeChange={setActiveLearningBatch} onRoundsChange={setActiveLearningRounds} onRun={fetchLocalActiveLearning} onCancel={cancelLocalActiveLearning} />}
              {activePanel === "active-learning" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local active learning currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass sources are not eligible yet.</p>}
              {activePanel === "active-learning" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before running active-learning curves.</p>}
              {activePanel === "shapley" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <ShapleyPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={shapleyResult} provenance={shapleyProvenance} sampleIndex={shapleySampleIndex} backgroundSize={shapleyBackgroundSize} loading={shapleyLoading} error={shapleyError} progress={shapleyProgress} onSampleIndexChange={setShapleySampleIndex} onBackgroundSizeChange={setShapleyBackgroundSize} onRun={fetchLocalShapley} onCancel={cancelLocalShapley} />}
              {activePanel === "shapley" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local SHAP diagnostics currently support the seven seeded binary synthetic fixtures. Mapped CSV and multiclass sources are not eligible yet.</p>}
              {activePanel === "shapley" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before computing SHAP attributions.</p>}
              {activePanel === "multiclass-shapley" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name) && <MulticlassShapleyPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={multiclassShapleyResult} provenance={multiclassShapleyProvenance} sampleIndex={multiclassShapleySampleIndex} backgroundSize={multiclassShapleyBackgroundSize} loading={multiclassShapleyLoading} error={multiclassShapleyError} progress={multiclassShapleyProgress} onSampleIndexChange={setMulticlassShapleySampleIndex} onBackgroundSizeChange={setMulticlassShapleyBackgroundSize} onRun={fetchLocalMulticlassShapley} onCancel={cancelLocalMulticlassShapley} />}
              {activePanel === "multiclass-shapley" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local multiclass SHAP diagnostics currently support the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use SHAP above; mapped CSV is not eligible yet.</p>}
              {activePanel === "multiclass-shapley" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported multiclass classification locally before computing per-class SHAP attributions.</p>}
              {activePanel === "fitted-calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name) && <FittedCalibrationPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={fittedCalibrationResult} provenance={fittedCalibrationProvenance} method={fittedCalibrationMethod} nBins={fittedCalibrationBins} loading={fittedCalibrationLoading} error={fittedCalibrationError} progress={fittedCalibrationProgress} onMethodChange={setFittedCalibrationMethod} onNBinsChange={setFittedCalibrationBins} onRun={fetchLocalFittedCalibration} onCancel={cancelLocalFittedCalibration} />}
              {activePanel === "fitted-calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalBinarySyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local fitted calibration currently supports the seven seeded binary synthetic fixtures. Mapped CSV and multiclass sources are not eligible yet.</p>}
              {activePanel === "fitted-calibration" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before fitting calibration.</p>}
              {activePanel === "multiclass-temperature-calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name) && <MulticlassCalibrationPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} result={multiclassCalibrationResult} provenance={multiclassCalibrationProvenance} nBins={multiclassCalibrationBins} loading={multiclassCalibrationLoading} error={multiclassCalibrationError} progress={multiclassCalibrationProgress} onNBinsChange={setMulticlassCalibrationBins} onRun={fetchLocalMulticlassTemperatureCalibration} onCancel={cancelLocalMulticlassTemperatureCalibration} />}
              {activePanel === "multiclass-temperature-calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (guestRunConfig.dataset_name === "uploaded-csv" || !isLocalMulticlassSyntheticClassificationDataset(guestRunConfig.dataset_name)) && <p className="text-xs text-muted-foreground" role="status">Local multiclass temperature calibration currently supports the seeded multiclass synthetic fixtures (blobs-3class, blobs-4class). Binary fixtures use fitted calibration; mapped CSV is not eligible yet.</p>}
              {activePanel === "multiclass-temperature-calibration" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported multiclass classification locally before fitting temperature calibration.</p>}
              {activePanel === "uploaded-multiclass-temperature-calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) >= 3 && <MulticlassCalibrationPanel inputDescription={`Mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}… · ${guestRunConfig.n_samples} rows · target ${guestRunConfig.target_name} (${guestRunConfig.class_names?.length ?? 0} classes) · training-only scaling inside the pipeline`} result={uploadedMulticlassResult} provenance={uploadedMulticlassProvenance} nBins={uploadedMulticlassBins} loading={uploadedMulticlassLoading} error={uploadedMulticlassError} progress={uploadedMulticlassProgress} onNBinsChange={setUploadedMulticlassBins} onRun={fetchLocalUploadedMulticlassTemperatureCalibration} onCancel={cancelLocalUploadedMulticlassTemperatureCalibration} />}
              {activePanel === "uploaded-multiclass-temperature-calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) < 3 && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass temperature calibration needs a target with at least three classes. Binary mapped CSV uses the reliability/fitted-calibration diagnostics instead.</p>}
              {activePanel === "uploaded-multiclass-temperature-calibration" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name !== "uploaded-csv" && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass temperature calibration needs a mapped CSV classification run (at least three target classes, at least 150 complete rows, scaling fit on training rows only). Synthetic fixtures use multiclass calibration above.</p>}
              {activePanel === "uploaded-multiclass-temperature-calibration" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a mapped multiclass CSV classification locally before fitting temperature calibration.</p>}
              {activePanel === "uploaded-multiclass-shapley" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) >= 3 && <MulticlassShapleyPanel inputDescription={`Mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}… · ${guestRunConfig.n_samples} rows · target ${guestRunConfig.target_name} (${guestRunConfig.class_names?.length ?? 0} classes) · training-only scaling inside the pipeline`} result={uploadedShapleyResult} provenance={uploadedShapleyProvenance} sampleIndex={uploadedShapleySampleIndex} backgroundSize={uploadedShapleyBackgroundSize} loading={uploadedShapleyLoading} error={uploadedShapleyError} progress={uploadedShapleyProgress} onSampleIndexChange={setUploadedShapleySampleIndex} onBackgroundSizeChange={setUploadedShapleyBackgroundSize} onRun={fetchLocalUploadedMulticlassShapley} onCancel={cancelLocalUploadedMulticlassShapley} />}
              {activePanel === "uploaded-multiclass-shapley" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) < 3 && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass SHAP needs a target with at least three classes. Binary mapped CSV uses the binary SHAP diagnostic instead.</p>}
              {activePanel === "uploaded-multiclass-shapley" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name !== "uploaded-csv" && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass SHAP needs a mapped CSV classification run (at least three target classes, at least 150 complete rows, scaling fit on training rows only). Synthetic fixtures use multiclass SHAP above.</p>}
              {activePanel === "uploaded-multiclass-shapley" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a mapped multiclass CSV classification locally before computing per-class SHAP attributions.</p>}
              {activePanel === "uploaded-multiclass-partial-dependence" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) >= 3 && <MulticlassPartialDependencePanel inputDescription={`Mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}… · ${guestRunConfig.n_samples} rows · target ${guestRunConfig.target_name} (${guestRunConfig.class_names?.length ?? 0} classes) · training-only scaling inside the pipeline`} result={uploadedPdpResult} provenance={uploadedPdpProvenance} feature={uploadedPdpFeature} gridPoints={uploadedPdpGridPoints} loading={uploadedPdpLoading} error={uploadedPdpError} progress={uploadedPdpProgress} onFeatureChange={setUploadedPdpFeature} onGridPointsChange={setUploadedPdpGridPoints} onRun={fetchLocalUploadedMulticlassPartialDependence} onCancel={cancelLocalUploadedMulticlassPartialDependence} />}
              {activePanel === "uploaded-multiclass-partial-dependence" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) < 3 && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass partial dependence needs a target with at least three classes. Binary mapped CSV uses the binary PDP diagnostic instead.</p>}
              {activePanel === "uploaded-multiclass-partial-dependence" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name !== "uploaded-csv" && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass partial dependence needs a mapped CSV classification run (at least three target classes, at least 150 complete rows, scaling fit on training rows only). Synthetic fixtures use multiclass PDP above.</p>}
              {activePanel === "uploaded-multiclass-partial-dependence" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a mapped multiclass CSV classification locally before computing per-class partial dependence.</p>}
              {activePanel === "uploaded-multiclass-counterfactual" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) >= 3 && <MulticlassCounterfactualPanel inputDescription={`Mapped CSV ${guestRunConfig.source_sha256.slice(0, 12)}… · ${guestRunConfig.n_samples} rows · target ${guestRunConfig.target_name} (${guestRunConfig.class_names?.length ?? 0} classes) · training-only scaling inside the pipeline`} result={uploadedCfResult} provenance={uploadedCfProvenance} immutableFeature={uploadedCfImmutable} loading={uploadedCfLoading} error={uploadedCfError} progress={uploadedCfProgress} onImmutableChange={setUploadedCfImmutable} onRun={fetchLocalUploadedMulticlassCounterfactual} onCancel={cancelLocalUploadedMulticlassCounterfactual} />}
              {activePanel === "uploaded-multiclass-counterfactual" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name === "uploaded-csv" && (guestRunConfig.class_names?.length ?? 0) < 3 && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass counterfactual search needs a target with at least three classes. Binary mapped CSV uses the binary counterfactual diagnostic instead.</p>}
              {activePanel === "uploaded-multiclass-counterfactual" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.dataset_name !== "uploaded-csv" && <p className="text-xs text-muted-foreground" role="status">Mapped-CSV multiclass counterfactual search needs a mapped CSV classification run (at least three target classes, at least 150 complete rows, scaling fit on training rows only). Synthetic fixtures use multiclass counterfactual above.</p>}
              {activePanel === "uploaded-multiclass-counterfactual" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a mapped multiclass CSV classification locally before searching for a counterfactual.</p>}
              {activePanel === "hyperparameter-search" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name) && <HyperparameterSearchPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} tunableParams={[...(localClassifierParameterKeys(guestRunConfig.algorithm) ?? [])]} paramName={hyperparameterParamName} candidatesText={hyperparameterCandidatesText} scoring={hyperparameterScoring} result={hyperparameterSearchResult} provenance={hyperparameterSearchProvenance} loading={hyperparameterSearchLoading} error={hyperparameterSearchError} progress={hyperparameterSearchProgress} onParamNameChange={setHyperparameterParamName} onCandidatesChange={setHyperparameterCandidatesText} onScoringChange={setHyperparameterScoring} onRun={fetchLocalHyperparameterSearch} onCancel={cancelLocalHyperparameterSearch} />}
              {activePanel === "hyperparameter-search" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && !isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name) && <p className="text-xs text-muted-foreground" role="status">Local hyperparameter search currently supports the seeded synthetic classification fixtures. Mapped CSV and custom-point sources are not eligible yet.</p>}
              {activePanel === "hyperparameter-search" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before searching hyperparameters.</p>}
              {activePanel === "hyperparameter-grid-search" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name) && <HyperparameterGridSearchPanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} tunableParams={[...(localClassifierParameterKeys(guestRunConfig.algorithm) ?? [])]} paramNameA={hyperparameterGridParamA} paramNameB={hyperparameterGridParamB} candidatesAText={hyperparameterGridCandidatesAText} candidatesBText={hyperparameterGridCandidatesBText} scoring={hyperparameterGridScoring} result={hyperparameterGridResult} provenance={hyperparameterGridProvenance} loading={hyperparameterGridLoading} error={hyperparameterGridError} progress={hyperparameterGridProgress} onParamNameAChange={setHyperparameterGridParamA} onParamNameBChange={setHyperparameterGridParamB} onCandidatesAChange={setHyperparameterGridCandidatesAText} onCandidatesBChange={setHyperparameterGridCandidatesBText} onScoringChange={setHyperparameterGridScoring} onRun={fetchLocalHyperparameterGridSearch} onCancel={cancelLocalHyperparameterGridSearch} />}
              {activePanel === "hyperparameter-grid-search" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && !isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name) && <p className="text-xs text-muted-foreground" role="status">Local hyperparameter grid search currently supports the seeded synthetic classification fixtures. Mapped CSV and custom-point sources are not eligible yet.</p>}
              {activePanel === "hyperparameter-grid-search" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before grid searching hyperparameters.</p>}
              {activePanel === "bias-variance" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name) && <BiasVariancePanel inputDescription={`Seeded ${guestRunConfig.dataset_name} fixture · noise ${guestRunConfig.noise} (${localBuiltin2dDatasetCapability(guestRunConfig.dataset_name)?.generatorParameter ?? "generator details unavailable"})`} nBootstrap={biasVarianceBootstrap} result={biasVarianceResult} provenance={biasVarianceProvenance} loading={biasVarianceLoading} error={biasVarianceError} progress={biasVarianceProgress} onNBootstrapChange={setBiasVarianceBootstrap} onRun={fetchLocalBiasVariance} onCancel={cancelLocalBiasVariance} />}
              {activePanel === "bias-variance" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && !isLocalSyntheticClassificationDataset(guestRunConfig.dataset_name) && <p className="text-xs text-muted-foreground" role="status">Local bias–variance decomposition currently supports the seeded synthetic classification fixtures. Mapped CSV and custom-point sources are not eligible yet.</p>}
              {activePanel === "bias-variance" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before decomposing bias and variance.</p>}
              {(activePanel === "cv" || activePanel === "learning" || activePanel === "coefficients") && analysisLoading && <div className="flex items-center justify-between gap-3" role="status"><p className="text-xs text-muted-foreground">{analysisProgress || "Computing the evaluation locally…"}</p><button type="button" className="text-xs text-muted-foreground underline" onClick={() => { analysisGenerationRef.current++; if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current); analysisRequestRef.current = null; legacyAnalysisControllerRef.current?.abort(); legacyAnalysisControllerRef.current = null; legacyAnalysisPanelRef.current = null; setAnalysisLoading(false); setAnalysisProgress("Evaluation request canceled."); }}>Cancel</button></div>}
              {(activePanel === "cv" || activePanel === "learning" || activePanel === "coefficients") && analysisError && <p className="text-xs text-destructive" role="alert">{analysisError}</p>}
              {(activePanel === "cv" || activePanel === "learning" || activePanel === "coefficients") && !analysisLoading && !analysisError && analysisProgress && <p className="text-xs text-muted-foreground" role="status">{analysisProgress}</p>}
              {activePanel === "metrics" && family === "regression" && localMetricsLoading && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{localMetricsProgress || "Running regression evaluation…"}</p>}
              {activePanel === "metrics" && family === "regression" && localMetricsError && <p className="text-xs text-destructive" role="alert">{localMetricsError}</p>}
              {activePanel === "metrics" && regMetrics && <RegressionMetricsDashboard metrics={regMetrics} local={regMetricsLocal} datasetName={datasetName} />}
              {activePanel === "metrics" && clustMetrics && <ClusteringMetricsDashboard metrics={clustMetrics} />}
              {activePanel === "cv" && cvResult && cvTask === "regression" && "mean_r2" in cvResult && <RegressionCrossValidationView result={cvResult as RegressionCrossValidationResponse} local={cvLocal} />}
              {activePanel === "cv" && cvResult && cvTask === "classification" && "mean_accuracy" in cvResult && <CrossValidationView folds={(cvResult as ClassificationCrossValidationResponse).folds} meanAccuracy={(cvResult as ClassificationCrossValidationResponse).mean_accuracy} stdAccuracy={(cvResult as ClassificationCrossValidationResponse).std_accuracy} local={cvLocal} />}
              {activePanel === "decision" && hasMappedLocalCsv && <p className="text-xs text-muted-foreground" role="status">Decision paths for arbitrary plot coordinates are unavailable for this mapped CSV view. The axes are standardized features or PCA components; Model Autopsy reports paths only for actual held-out rows.</p>}
              {activePanel === "decision" && dataSource === "custom" && <p className="text-xs text-muted-foreground" role="status">Decision paths for arbitrary plot coordinates are unavailable for hand-drawn points because the local worker does not retain a fitted estimator. No point query was sent to the server.</p>}
              {activePanel === "decision" && analysisLoading && <div className="flex items-center justify-between gap-3" role="status"><p className="text-xs text-muted-foreground">{analysisProgress || "Computing the decision path…"}</p><button type="button" className="text-xs text-muted-foreground underline" onClick={() => { analysisGenerationRef.current++; if (analysisRequestRef.current !== null) cancelLocalRequest(analysisRequestRef.current); analysisRequestRef.current = null; legacyAnalysisControllerRef.current?.abort(); legacyAnalysisControllerRef.current = null; legacyAnalysisPanelRef.current = null; setAnalysisLoading(false); setAnalysisProgress("Decision path request canceled."); }}>Cancel</button></div>}
              {activePanel === "decision" && analysisError && <p className="text-xs text-destructive" role="alert">{analysisError}</p>}
              {activePanel === "decision" && !analysisLoading && !analysisError && analysisProgress && <p className="text-xs text-muted-foreground" role="status">{analysisProgress}</p>}
              {activePanel === "coefficients" && coefResult && <CoefficientInspector coefficients={coefResult.coefficients} intercept={coefResult.intercept} featureNames={coefResult.feature_names} modelType={coefResult.model_type} local={coefLocal} />}
              {activePanel === "learning" && lcResult && <LearningCurvePlot trainSizes={lcResult.train_sizes} trainScores={lcResult.train_scores} validationScores={lcResult.validation_scores} />}
              {activePanel === "decision" && dpResult && <DecisionPathView path={dpResult.path} prediction={dpResult.prediction} modelType={dpResult.model_type} />}
              {activePanel === "elbow" && <>
                {analysisProgress && <p role="status" className="mb-2 text-xs text-muted-foreground">{analysisProgress}</p>}
                {analysisError && <p role="alert" className="mb-2 text-xs text-red-500">{analysisError}</p>}
                {elbowResult && <ElbowPlot kValues={elbowResult.k_values} inertias={elbowResult.inertias} silhouettes={elbowResult.silhouettes} />}
              </>}
              {activePanel === "explain" && dataSource === "upload" && localCsvInput && <p className="text-xs text-muted-foreground" role="status">Point explanations are unavailable for this mapped CSV view. Its axes are standardized features or PCA components, and the worker does not retain a fitted estimator for arbitrary point queries. Use held-out Model Autopsy to inspect real mapped rows locally.</p>}
              {activePanel === "explain" && dataSource === "custom" && <p className="text-xs text-muted-foreground" role="status">Point explanations are unavailable for the custom point editor because the local worker does not retain its fitted estimator for arbitrary point queries. The plotted training points and decision surface remain available for inspection.</p>}
              {activePanel === "explain" && explainLoading && <div className="flex items-center justify-between gap-3" role="status"><p className="text-xs text-muted-foreground">{explainProgress || "Computing the explanation…"}</p>{explainRequestRef.current !== null && <button type="button" className="text-xs text-muted-foreground underline" onClick={() => { explainGenerationRef.current++; cancelLocalRequest(explainRequestRef.current); explainRequestRef.current = null; setExplainLoading(false); setExplainProgress("Local explanation canceled."); }}>Cancel</button>}</div>}
              {activePanel === "explain" && !explainLoading && explainProgress && <p className="text-xs text-muted-foreground" role="status">{explainProgress}</p>}
              {activePanel === "explain" && explainError && <p className="text-xs text-destructive" role="alert">{explainError}</p>}
              {activePanel === "explain" && explainProvenance && <p className="text-[10px] text-muted-foreground">Runtime: Pyodide {explainProvenance.pyodide_version} · Python {explainProvenance.python_version} · scikit-learn {explainProvenance.scikit_learn_version} · core SHA-256 {explainProvenance.ml_core_sha256}</p>}
              {activePanel === "explain" && localFirstMode && explainPoint && dataSource === "synthetic" && <button type="button" disabled={explainLoading} onClick={() => void runServerPredictionExplanation()} className="mt-2 text-xs underline disabled:opacity-50">Use the server for this explanation</button>}
              {activePanel === "explain" && explainResult && <PredictionExplainer result={explainResult} />}
              {activePanel === "tree-build" && (
                <TreeBuilder
                  datasetName={datasetName}
                  hyperparameters={hyperparameters}
                  noise={noise}
                  nSamples={nSamples}
                  localFirstMode={localFirstMode}
                  runLocal={runCataloguedLocal}
                  cancelLocal={cancelLocalRequest}
                />
              )}
              {activePanel === "recommend" && <RecommendPanel onAlgorithmSelect={(name) => { setAlgorithm(name); setActivePanel(null); }} />}
            </div>
            </>
          )}
        </div>

        {/* Right panel: recommend */}
        {dataSource === "synthetic" && (
          <div className="hidden lg:block w-56 border-l border-border bg-card p-4 overflow-y-auto flex-shrink-0">
            <RecommendPanel onAlgorithmSelect={(name) => setAlgorithm(name)} />
          </div>
        )}
      </div>

      {/* Metric Explainer Modal */}
      {metricExplainTarget && (
        <MetricExplainerModal
          metric={metricExplainTarget.name}
          value={metricExplainTarget.value}
          onClose={() => setMetricExplainTarget(null)}
        />
      )}

      {/* Wrong Predictions Explorer */}
      {showWrongPredictions && family === "classification" && (
        <WrongPredictionExplorer
          algorithm={algorithm}
          datasetName={datasetName}
          hyperparameters={hyperparameters}
          noise={noise}
          nSamples={nSamples}
          dataSource={dataSource}
          uploadedCsv={dataSource === "upload" && localCsvInput ? {
            X: localCsvInput.X,
            y: localCsvInput.y,
            featureNames: localCsvInput.featureNames,
            classNames: localCsvInput.classNames,
            sourceSha256: localCsvInput.sha256,
            rowIds: localCsvInput.rowIds,
            targetName: localCsvInput.targetName,
          } : undefined}
          onClose={() => setShowWrongPredictions(false)}
        />
      )}
    </div>
  );
}

function AppContent() {
  const [tab, setTab] = useState<Tab>("explore");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(DEFAULT_SIDEBAR_WIDTH);
  const [audienceMode, setAudienceMode] = useState<AudienceMode>("explore");
  const sidebarResizeRef = useRef<{ pointerId: number; startX: number; startWidth: number; lastWidth: number } | null>(null);
  const { algorithm, hyperparameters, datasetName, resolution, noise, nSamples } = useAppStore();
  const sharedLocalWorkerRef = useRef<LocalMlWorkerClient | null>(null);
  const sharedLocalCoordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const runCataloguedLocal = useCallback(<T,>(request: Record<string, unknown>, onProgress: (message: string) => void) => {
    const worker = sharedLocalWorkerRef.current ?? (sharedLocalWorkerRef.current = new LocalMlWorkerClient());
    const coordinator = sharedLocalCoordinatorRef.current ?? (sharedLocalCoordinatorRef.current = new PyodideRunCoordinator(worker));
    return coordinator.start<T>(request, onProgress);
  }, []);
  const cancelLocalRequest = useCallback((runHandle: number | string | null) => {
    if (runHandle === null) return;
    if (typeof runHandle === "number") sharedLocalWorkerRef.current?.cancel(runHandle);
    else void sharedLocalCoordinatorRef.current?.cancel(runHandle);
  }, []);
  const { width: appWinW } = useWindowSize();
  const streamSize = Math.max(280, Math.min(600, (appWinW || 360) - 32));
  useUrlState();

  useEffect(() => () => sharedLocalWorkerRef.current?.dispose(), []);

  useEffect(() => {
    try {
      setAudienceMode(loadAudienceMode(window.localStorage));
    } catch {
      setAudienceMode("explore");
    }
  }, []);

  const selectAudienceMode = (nextMode: AudienceMode) => {
    setAudienceMode(nextMode);
    try {
      saveAudienceMode(window.localStorage, nextMode);
    } catch {
      // The preference remains active for this session if storage is unavailable.
    }
  };

  const audienceModeDescription = audienceMode === "learn"
    ? "Intuition and guided prompts; current controls and caveats remain available."
    : audienceMode === "explore"
      ? "Full experiment controls and comparison tools."
      : "Current inputs, bounded raw output values, and available provenance.";

  useEffect(() => {
    try {
      setSidebarCollapsed(window.localStorage.getItem("confluence:app-sidebar-collapsed:v1") === "true");
      setSidebarWidth(readSidebarWidth(window.localStorage.getItem("confluence:app-sidebar-width:v1")));
    } catch {
      // Keep the expanded default when browser storage is unavailable.
    }
  }, []);

  const toggleSidebarCollapsed = () => {
    const nextCollapsed = !sidebarCollapsed;
    setSidebarCollapsed(nextCollapsed);
    try {
      window.localStorage.setItem("confluence:app-sidebar-collapsed:v1", String(nextCollapsed));
    } catch {
      // The control remains usable when browser storage is unavailable.
    }
  };

  const persistSidebarWidth = (width: number) => {
    try {
      window.localStorage.setItem("confluence:app-sidebar-width:v1", String(width));
    } catch {
      // Resizing remains available when browser storage is unavailable.
    }
  };

  const updateSidebarWidth = (width: number, persist = true) => {
    const nextWidth = clampSidebarWidth(width);
    setSidebarWidth(nextWidth);
    if (persist) persistSidebarWidth(nextWidth);
  };

  const resetSidebarLayout = () => {
    setSidebarCollapsed(false);
    setSidebarWidth(DEFAULT_SIDEBAR_WIDTH);
    try {
      window.localStorage.setItem("confluence:app-sidebar-collapsed:v1", "false");
      window.localStorage.setItem("confluence:app-sidebar-width:v1", String(DEFAULT_SIDEBAR_WIDTH));
    } catch {
      // The reset remains effective for this session when storage is unavailable.
    }
  };

  const handleSidebarResizeStart = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || sidebarCollapsed) return;
    event.preventDefault();
    sidebarResizeRef.current = { pointerId: event.pointerId, startX: event.clientX, startWidth: sidebarWidth, lastWidth: sidebarWidth };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const handleSidebarResizeMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = sidebarResizeRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const nextWidth = clampSidebarWidth(drag.startWidth + event.clientX - drag.startX);
    sidebarResizeRef.current = { ...drag, lastWidth: nextWidth };
    // Avoid synchronous localStorage writes for every pointer event; persist on pointer release.
    updateSidebarWidth(nextWidth, false);
  };

  const stopSidebarResize = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = sidebarResizeRef.current;
    if (drag?.pointerId === event.pointerId) {
      sidebarResizeRef.current = null;
      persistSidebarWidth(drag.lastWidth);
    }
  };

  const handleSidebarResizeKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const nextWidth = resizeSidebarWidth(sidebarWidth, event.key);
    if (nextWidth === null) return;
    event.preventDefault();
    updateSidebarWidth(nextWidth);
  };

  const tabButtons = (
    <div className="flex flex-wrap max-md:flex-nowrap max-md:overflow-x-auto max-md:mobile-snap-x gap-0.5 mb-4 md:mb-6 border border-border rounded-lg p-0.5">
      {(["explore", "compare", "taxonomy", "stream", "playground", "tools", "help"] as Tab[]).map((t) => (
        <button key={t} onClick={() => { setTab(t); setSidebarOpen(false); }} className={`flex-1 max-md:flex-none max-md:min-w-[78px] max-md:min-h-[40px] px-1.5 md:px-2 py-1.5 rounded text-[10px] max-md:text-[11px] md:text-xs font-medium transition-colors ${tab === t ? "bg-primary text-primary-foreground" : "text-foreground hover:bg-accent"}`}>
          {t === "explore" ? "Explore" : t === "compare" ? "Compare" : t === "taxonomy" ? "Taxonomy" : t === "stream" ? "Stream" : t === "playground" ? "Train" : t === "tools" ? "Tools" : "Help"}
        </button>
      ))}
    </div>
  );

  return (
    <div className="flex flex-col h-screen bg-background">
      <AppNavbar />
      <div className="flex min-h-11 flex-wrap items-center gap-2 border-b border-border bg-card/70 px-3 py-1.5 md:px-4">
        <span className="text-[11px] font-medium text-muted-foreground">Presentation</span>
        <div role="group" aria-label="Audience mode" className="flex gap-1">
          {AUDIENCE_MODE_OPTIONS.map((option) => (
            <button
              key={option.value}
              type="button"
              aria-pressed={audienceMode === option.value}
              onClick={() => selectAudienceMode(option.value)}
              className={`min-h-8 rounded-md px-2.5 text-xs font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${audienceMode === option.value ? "bg-primary text-primary-foreground" : "text-foreground hover:bg-accent"}`}
            >
              {option.label}
            </button>
          ))}
        </div>
        <p className="text-[10px] text-muted-foreground" aria-live="polite">{audienceModeDescription} In Explore, mode changes presentation only; the experiment selection and current result are preserved.</p>
      </div>
      <aside role="note" aria-label="Interpretation caveat" className="border-b border-amber-500/30 bg-amber-500/5 px-3 py-2 text-[11px] leading-5 text-muted-foreground md:px-5">
        Interpretation limit: a plotted output is computed over the current view; it is not a held-out performance score. Evaluate generalization with an appropriate split, and remember that a two-dimensional projection can omit information.
      </aside>
      <FloatingAIAssistant algorithm={algorithm} datasetName={datasetName} />
      <div className="flex flex-1 overflow-hidden flex-col md:flex-row">
        {/* Mobile sidebar toggle */}
        <button
          onClick={() => setSidebarOpen(!sidebarOpen)}
          className="md:hidden fixed bottom-[calc(1rem+env(safe-area-inset-bottom))] left-4 z-50 w-11 h-11 rounded-full bg-primary text-primary-foreground shadow-lg flex items-center justify-center"
          aria-label="Toggle sidebar"
          aria-expanded={sidebarOpen}
          aria-controls="app-sidebar-content"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            {sidebarOpen ? (
              <><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></>
            ) : (
              <><line x1="3" y1="6" x2="21" y2="6" /><line x1="3" y1="12" x2="21" y2="12" /><line x1="3" y1="18" x2="21" y2="18" /></>
            )}
          </svg>
        </button>

        {/* Sidebar - desktop always visible, mobile overlay */}
        <aside className={`
          ${sidebarOpen ? "translate-x-0" : "-translate-x-full"}
          md:translate-x-0
          fixed md:static inset-y-0 left-0 z-40
          ${sidebarCollapsed ? "md:w-16" : "md:w-[var(--app-sidebar-width)]"}
          w-80 max-md:w-[86vw] max-md:max-w-[320px]
          ${sidebarCollapsed ? "md:p-2" : ""}
          border-r border-border bg-card p-4 max-md:pb-[calc(1rem+env(safe-area-inset-bottom))] overflow-y-auto flex-shrink-0
          transition-[transform,width] duration-300 ease-in-out motion-reduce:transition-none
        `} style={{ "--app-sidebar-width": `${sidebarWidth}px` } as React.CSSProperties} aria-label="Algorithm controls">
          <div className={`flex items-center gap-2 mb-4 px-1 ${sidebarCollapsed ? "md:justify-center" : "justify-between"}`}>
            <div className={`items-center gap-2 ${sidebarCollapsed ? "hidden" : "flex"}`}>
              <ShareButton />
              <ThemeToggle />
            </div>
            <button
              type="button"
              onClick={toggleSidebarCollapsed}
              aria-label={sidebarCollapsed ? "Expand algorithm controls" : "Collapse algorithm controls"}
              aria-expanded={!sidebarCollapsed}
              aria-controls="app-sidebar-content"
              title={sidebarCollapsed ? "Expand controls" : "Collapse controls"}
              className="hidden md:inline-flex items-center justify-center min-w-9 min-h-9 rounded-md border border-border text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                {sidebarCollapsed ? <><path d="m9 18 6-6-6-6" /><path d="M4 4v16" /></> : <><path d="m15 18-6-6 6-6" /><path d="M20 4v16" /></>}
              </svg>
            </button>
            <button
              type="button"
              onClick={resetSidebarLayout}
              aria-label="Reset sidebar layout"
              title="Reset sidebar width and expanded state"
              className="hidden md:inline-flex items-center justify-center min-w-9 min-h-9 rounded-md border border-border text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M3 12a9 9 0 1 0 2.6-6.4L3 8" /><path d="M3 3v5h5" />
              </svg>
            </button>
          </div>
          <div id="app-sidebar-content" className={sidebarCollapsed ? "md:hidden" : ""}>
          {tabButtons}
          {(tab === "explore" || tab === "stream" || tab === "playground") && <AlgorithmPanel />}
          {tab === "tools" && (
            <div className="p-4 text-xs text-muted-foreground">
              Use the tools panel on the right to explore PCA, generate code, and ask AI questions.
            </div>
          )}
          {tab === "stream" && (
            <div className="mt-4 px-4">
              <div className="text-[10px] text-muted-foreground bg-muted/50 rounded-md p-2">
                Streaming supports: AdaBoost, Gradient Boosting, Random Forest, SGD, Decision Tree, MLP
              </div>
            </div>
          )}
          {tab === "taxonomy" && <div className="px-4 text-xs text-muted-foreground">Filter algorithms by boundary geometry</div>}
          {tab === "help" && <HelpPanel />}
          </div>
        </aside>

        {!sidebarCollapsed && (
          <div
            role="separator"
            aria-label="Resize algorithm controls panel"
            aria-orientation="vertical"
            aria-controls="app-sidebar-content"
            aria-valuemin={MIN_SIDEBAR_WIDTH}
            aria-valuemax={MAX_SIDEBAR_WIDTH}
            aria-valuenow={sidebarWidth}
            aria-valuetext={`${sidebarWidth} pixels wide`}
            tabIndex={0}
            onPointerDown={handleSidebarResizeStart}
            onPointerMove={handleSidebarResizeMove}
            onPointerUp={stopSidebarResize}
            onPointerCancel={stopSidebarResize}
            onLostPointerCapture={stopSidebarResize}
            onKeyDown={handleSidebarResizeKeyDown}
            className="hidden md:flex flex-none items-center justify-center cursor-col-resize touch-none group focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
            style={{ width: SIDEBAR_RESIZER_WIDTH }}
            title="Drag to resize; use arrow keys, Home, or End"
          >
            <span aria-hidden="true" className="h-10 w-1 rounded-full bg-border group-hover:bg-primary/60 group-focus-visible:bg-primary" />
          </div>
        )}

        {/* Mobile sidebar backdrop */}
        {sidebarOpen && (
          <div
            className="md:hidden fixed inset-0 bg-black/50 z-30"
            onClick={() => setSidebarOpen(false)}
          />
        )}

        <main className="flex-1 overflow-auto bg-background">
          {tab === "explore" && <ExploreView sidebarWidth={sidebarCollapsed ? COLLAPSED_SIDEBAR_WIDTH : sidebarWidth + SIDEBAR_RESIZER_WIDTH} audienceMode={audienceMode} />}
          {tab === "taxonomy" && <div className="p-4 md:p-8"><TaxonomyExplorer /></div>}
          {tab === "compare" && (
            <div className="p-4 md:p-8 space-y-6 md:space-y-8">
              <ComparisonMode runLocalExperiment={runCataloguedLocal} cancelLocalExperiment={cancelLocalRequest} />
              <div className="border-t border-border pt-6 md:pt-8">
                <HyperparameterComparison
                  algorithm={algorithm}
                  datasetName={datasetName}
                  noise={noise}
                  nSamples={nSamples}
                  runLocalExperiment={runCataloguedLocal}
                  cancelLocalExperiment={cancelLocalRequest}
                />
              </div>
              <div className="border-t border-border pt-6 md:pt-8">
                <AlgorithmRace datasetName={datasetName} noise={noise} nSamples={nSamples} localFirstMode={true} runLocalExperiment={runCataloguedLocal} cancelLocalExperiment={cancelLocalRequest} />
              </div>
              <div className="border-t border-border pt-6 md:pt-8">
                <BenchmarkSuite runLocalExperiment={runCataloguedLocal} cancelLocalExperiment={cancelLocalRequest} />
              </div>
            </div>
          )}
          {tab === "stream" && (
            <div className="flex items-center justify-center p-4 max-md:p-3 md:p-8">
              <div className="w-full max-w-[600px]">
                <StreamingViz algorithm={algorithm} datasetName={datasetName} hyperparameters={hyperparameters} resolution={resolution} noise={noise} nSamples={nSamples} width={streamSize} height={streamSize} localFirstMode={true} />
              </div>
            </div>
          )}
          {tab === "playground" && (
            <div className="p-4 md:p-8 max-w-4xl mx-auto">
              <TrainingPlayground
                algorithm={algorithm}
                datasetName={datasetName}
                hyperparameters={hyperparameters}
                noise={noise}
                nSamples={nSamples}
                localFirstMode={true}
              />
            </div>
          )}
          {tab === "tools" && (
            <div className="p-4 md:p-8 max-w-4xl mx-auto space-y-6 md:space-y-8">
              <PCAExplorer datasetName={datasetName} noise={noise} nSamples={nSamples}
                runLocal={runCataloguedLocal} cancelLocal={cancelLocalRequest} />
              <div className="border-t border-border pt-6 md:pt-8">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 md:gap-8">
                  <div>
                    <CodeGenerator algorithm={algorithm} datasetName={datasetName} hyperparameters={hyperparameters} noise={noise} nSamples={nSamples} resolution={resolution} />
                  </div>
                  <div className="h-72 md:h-96">
                    <AIAssistant algorithm={algorithm} datasetName={datasetName} />
                  </div>
                </div>
              </div>
            </div>
          )}
          {tab === "help" && (
            <div className="flex-1 flex items-center justify-center p-4 md:p-8">
              <div className="text-center max-w-md">
                <div className="text-4xl mb-4">?</div>
                <h2 className="text-lg font-semibold text-foreground mb-2">Confluence Help</h2>
                <p className="text-sm text-muted-foreground mb-4">
                  Browse the help topics in the left panel to learn how to use the visualization tool, understand algorithm outputs, and master the analysis tools.
                </p>
                <div className="flex flex-wrap gap-2 justify-center">
                  <button onClick={() => setTab("explore")} className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 transition-colors">
                    Start Exploring
                  </button>
                  <button onClick={() => setTab("compare")} className="px-3 py-1.5 rounded-md border border-border text-foreground text-xs font-medium hover:bg-accent transition-colors">
                    Compare Algorithms
                  </button>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default function AppPage() {
  return (
    <QueryClientProvider client={queryClient}>
      <AppContent />
    </QueryClientProvider>
  );
}
