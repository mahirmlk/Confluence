"use client";

import React, { useCallback, useState, useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { useAppStore, ALGORITHMS } from "@confluence/ui-core/store";
import { UploadPanel, type LocalCsvRunInput } from "@/components/controls/UploadPanel";
import { InlineDataEditor } from "@/components/controls/InlineDataEditor";
import { RecommendPanel } from "@/components/controls/RecommendPanel";
import { getLabTheme } from "@confluence/visualization/lab-theme";
import { HeatmapCanvas } from "@/components/canvas/HeatmapCanvas";
import { PlotLegend } from "@/components/canvas/PlotLegend";
import { regressionColormap } from "@/components/canvas/HeatmapCanvas";
import { ClusteringCanvas } from "@/components/canvas/ClusteringCanvas";
import { DimReductionCanvas } from "@/components/canvas/DimReductionCanvas";
import { PointEditor } from "@/components/canvas/PointEditor";
import { boundsFromPoints } from "@/components/canvas/plot-model";
import { DataGeneratorStudio } from "@/components/controls/DataGeneratorStudio";
import { PredictionExplainer, LearningModeToggle, MetricExplainerModal, TreeBuilder } from "@/components/explain";
import { WrongPredictionExplorer } from "@/components/training";
import type { ExplainPredictionResponse } from "@confluence/api-core/client";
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
import dynamic from "next/dynamic";
// Three.js loads only when the 3D view is opened, keeping it out of the /app initial bundle.
const Scene3D = dynamic(() => import("@/components/three/Scene3D").then((m) => m.Scene3D), {
  ssr: false,
  loading: () => <div className="flex h-full items-center justify-center text-sm text-muted-foreground" role="status">Loading 3D view…</div>,
});
import { chooseCanvasDimension } from "@/components/layout/workspace-layout-contract.cjs";
import type {
  PredictionResponse,
  ClassificationMetrics,
  RegressionResponse,
  RegressionMetricsResponse,
  ClusteringResponse,
  DimReductionResponse,
  CrossValidationResponse,
  ClassificationCrossValidationResponse,
  RegressionCrossValidationResponse,
  CoefficientResponse,
  LearningCurveResponse,
  DecisionPathResponse,
  ModelAutopsyResponse,
  PermutationImportanceResponse,
} from "@confluence/api-core/client";
import { ExportButton, ShareButton } from "@/components/ui/UrlState";
import { LocalMlWorkerClient, type LocalCalibrationRequest, type LocalCalibrationResult, type LocalClassificationCoefficientsRequest, type LocalClassificationCrossValidationRequest, type LocalClassificationLearningCurveRequest, type LocalClassificationMetricsRequest, type LocalClusteringRequest, type LocalComputeResponse, type LocalDimReductionRequest, type LocalFairnessRequest, type LocalFairnessResult, type LocalLegacyKMeansRequest, type CounterfactualResult, type LocalCounterfactualRequest, type MulticlassCounterfactualResult, type LocalMulticlassCounterfactualRequest, type LocalUploadedMulticlassTemperatureCalibrationRequest, type LocalUploadedMulticlassShapleyRequest, type LocalUploadedMulticlassPartialDependenceRequest, type LocalUploadedMulticlassCounterfactualRequest, type LocalPartialDependenceRequest, type PartialDependenceResult, type MulticlassPartialDependenceResult, type LocalMulticlassPartialDependenceRequest, type ImbalanceResult, type LocalImbalanceRequest, type AnomalyResult, type LocalAnomalyRequest, type ActiveLearningResult, type LocalActiveLearningRequest, type ShapleyResult, type LocalShapleyRequest, type MulticlassShapleyResult, type LocalMulticlassShapleyRequest, type FittedCalibrationResult, type LocalFittedCalibrationRequest, type MulticlassTemperatureCalibrationResult, type LocalMulticlassTemperatureCalibrationRequest, type HyperparameterSearchResult, type LocalHyperparameterSearchRequest, type HyperparameterGridResult, type LocalHyperparameterGridSearchRequest, type BiasVarianceResult, type LocalBiasVarianceRequest, type LocalPermutationImportanceRequest, type LocalRegressionRequest, type LocalRegressionCrossValidationRequest, type LocalRegressionLearningCurveRequest, type LocalRobustnessRequest, type LocalRobustnessResult, type LocalRuntimeProvenance, type LocalSyntheticClassificationRequest, type LocalUploadedAutopsyRequest, type LocalUploadedCalibrationRequest, type LocalUploadedClassificationRequest, type LocalUploadedFairnessRequest, type LocalUploadedPermutationImportanceRequest, type LocalUploadedRobustnessRequest } from "@confluence/compute-core/local-ml";
import { PyodideRunCoordinator } from "@confluence/compute-core/pyodide-run-coordinator";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { isLocalFirstCandidate, localClassificationCoefficientsLimitReason, localClassificationCrossValidationLimitReason, localClassificationLearningCurveLimitReason, localCustomPointsLimitReason, localFirstRunLimitReason, localRegressionEvaluationLimitReason, supportsLocalFirstRun, supportsLocalHeldoutMetrics, localUploadedClassificationLimitReason, supportsLocalUploadedHoldout, supportsLocalUploadedCalibration, supportsLocalUploadedFairness, supportsLocalUploadedPermutationImportance, supportsLocalUploadedRobustness, supportsLocalPermutationImportance, supportsLocalCounterfactual, supportsLocalPartialDependence, supportsLocalImbalance, supportsLocalHyperparameterSearch, supportsLocalCalibration, supportsLocalFairness, supportsLocalRobustness } from "@confluence/compute-core/local-first-routing";
import { localAutopsyUsesStandardScaling, localClassifierParameterKeys } from "@confluence/compute-core/local-classifier-capabilities";
import { isLocalBinarySyntheticClassificationDataset, isLocalBuiltinClassificationDataset, isLocalDimReductionDataset, isLocalMulticlassSyntheticClassificationDataset, isLocalSyntheticClassificationDataset, localBuiltin2dDatasetCapability, localBuiltinClassificationCapability } from "@confluence/compute-core/local-dataset-capabilities";
import { describeApiCacheStatus, describeApiResultMode } from "@confluence/visualization/provenance-copy";
import { guestRunRequestMatchesConfig, guestCustomPointsEvidenceDataset, guestUploadedCsvEvidenceDataset, type GuestClassificationRunConfig, type GuestCustomPointsClassificationRunConfig, type GuestUploadedClassificationRunConfig, type GuestClusteringRunResult, type GuestRunConfig, type GuestRunSnapshot } from "@confluence/storage-core/guest-runs";
import { type AudienceMode } from "@confluence/app-core/audience-mode";
import { consumeCsvHandoff } from "@confluence/datasets-core/csv-handoff";

import { useNotebookPublish, type DatasetStagingSnapshot, type NotebookWorkspaceProps } from "@/components/lab/LabSession";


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
export const AUDIENCE_MODE_OPTIONS: { value: AudienceMode; label: string }[] = [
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

export function useWindowSize() {
  const [size, setSize] = useState({ width: typeof window !== "undefined" ? window.innerWidth : 1200, height: typeof window !== "undefined" ? window.innerHeight : 800 });
  useEffect(() => {
    const update = () => setSize({ width: window.innerWidth, height: window.innerHeight });
    window.addEventListener("resize", update);
    update();
    return () => window.removeEventListener("resize", update);
  }, []);
  return size;
}

export function ExploreView({ sidebarWidth, audienceMode, onAudienceModeChange, onNotebookProps, onOpenNotebook }: { sidebarWidth: number; audienceMode: AudienceMode; onAudienceModeChange?: (mode: AudienceMode) => void; onNotebookProps?: (props: NotebookWorkspaceProps) => void; onOpenNotebook?: () => void }) {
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
  // Post-fit editing (§3 state ownership): Live updates recompute after the
  // first fit (current behaviour); off = explicit Run changes with a Dirty
  // banner. High contrast removes chart fills in every renderer.
  const [liveUpdatesEnabled, setLiveUpdatesEnabled] = useState(true);
  const [highContrastEnabled, setHighContrastEnabled] = useState(false);
  const committedSnapshotRef = useRef<{ snapshot: DatasetStagingSnapshot; key: string } | null>(null);
  const [localProgress, setLocalProgress] = useState("");
  const [localComputeEstimate, setLocalComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [localError, setLocalError] = useState("");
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
  // Dataset-picker tab (Samples shares the synthetic source with Real data,
  // so the selected tab is tracked explicitly — design §4).
  const [datasetPickerTab, setDatasetPickerTab] = useState<"samples" | "real" | "import" | "create">("samples");
  // Phone dataset picker (§4/§7): bottom sheet with Back/Cancel/Use data.
  const [datasetSheetOpen, setDatasetSheetOpen] = useState(false);
  useEffect(() => {
    if (dataSource === "upload" || dataSource === "inline") setDatasetPickerTab("import");
    else if (dataSource === "custom" || dataSource === "generator") setDatasetPickerTab("create");
  }, [dataSource]);
  // Staged dataset semantics (§4): exploring another source snapshots the
  // active configuration; the displayed result is retained until Use data
  // commits, and Cancel restores the snapshot exactly (including mapped CSV).
  const datasetStagingRef = useRef<DatasetStagingSnapshot | null>(null);
  const [datasetStagingActive, setDatasetStagingActive] = useState(false);
  const beginDatasetStaging = (next: DataSource) => {
    if (datasetStagingRef.current || next === dataSource) return;
    const state = useAppStore.getState();
    datasetStagingRef.current = {
      dataSource,
      family: state.family,
      algorithm: state.algorithm,
      hyperparameters: { ...state.hyperparameters },
      datasetName: state.datasetName,
      noise: state.noise,
      nSamples: state.nSamples,
      resolution: state.resolution,
      uploadedDatasetId: state.uploadedDatasetId,
      customDatasetId: state.customDatasetId,
      localCsvInput,
      customPoints,
    };
    setDatasetStagingActive(true);
  };
  const commitStagedData = () => {
    if (!datasetStagingRef.current) return;
    if (dataSource !== "upload") {
      setLocalCsvInput(null);
      setLocalCsvMode(false);
    }
    setShowPointEditor(dataSource === "custom");
    datasetStagingRef.current = null;
    setDatasetStagingActive(false);
  };
  const cancelStagedData = () => {
    const snapshot = datasetStagingRef.current;
    if (!snapshot) return;
    useAppStore.setState({
      family: snapshot.family,
      algorithm: snapshot.algorithm,
      hyperparameters: snapshot.hyperparameters,
      datasetName: snapshot.datasetName,
      noise: snapshot.noise,
      nSamples: snapshot.nSamples,
      resolution: snapshot.resolution,
      uploadedDatasetId: snapshot.uploadedDatasetId,
      customDatasetId: snapshot.customDatasetId,
    });
    setDataSource(snapshot.dataSource);
    setLocalCsvInput(snapshot.localCsvInput);
    setCustomPoints(snapshot.customPoints);
    setShowPointEditor(snapshot.dataSource === "custom");
    datasetStagingRef.current = null;
    setDatasetStagingActive(false);
  };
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
  const [resultsTab, setResultsTab] = useState<"overview" | "performance" | "model" | "diagnostics" | "explanation">("overview");
  const [experimentTitle, setExperimentTitle] = useState("");
  const experimentTitleTouchedRef = useRef(false);
  const resultsPanelGroup = (panel: AnalysisPanel | null): "performance" | "model" | "diagnostics" | "explanation" => {
    if (panel === "metrics" || panel === "calibration" || panel === "fitted-calibration" || panel === "multiclass-temperature-calibration" || panel === "uploaded-multiclass-temperature-calibration" || panel === "fairness" || panel === "robustness" || panel === "imbalance") return "performance";
    if (panel === "cv" || panel === "coefficients" || panel === "learning" || panel === "tree-build" || panel === "hyperparameter-search" || panel === "hyperparameter-grid-search" || panel === "bias-variance" || panel === "elbow") return "model";
    if (panel === "importance" || panel === "anomaly" || panel === "active-learning") return "diagnostics";
    return "explanation";
  };
  useEffect(() => {
    if (activePanel) setResultsTab(resultsPanelGroup(activePanel));
  }, [activePanel]);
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
      setLocalMetricsProgress("Metrics request canceled.");
    }
  }, [activePanel]);
  useEffect(() => {
    if (legacyAnalysisControllerRef.current && legacyAnalysisPanelRef.current !== activePanel) {
      legacyAnalysisControllerRef.current.abort();
      legacyAnalysisControllerRef.current = null;
      legacyAnalysisPanelRef.current = null;
      analysisGenerationRef.current++;
      setAnalysisLoading(false);
      setAnalysisProgress("Analysis request canceled.");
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
  const [explainProvenance, setExplainProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const explainRequestRef = useRef<number | string | null>(null);
  const explainGenerationRef = useRef(0);
  const [learningMode, setLearningMode] = useState(false);
  const [metricExplainTarget, setMetricExplainTarget] = useState<{ name: string; value: number } | null>(null);
  const [showWrongPredictions, setShowWrongPredictions] = useState(false);
  // Point inspector (ML_LAB_DESIGN §5): stable row selection preserved across
  // destination switches; a new fit clears it so stale rows never linger.
  const [selectedPointIndex, setSelectedPointIndex] = useState<number | null>(null);
  const [showMistakes, setShowMistakes] = useState(false);
  const [pointRowDraft, setPointRowDraft] = useState("");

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

  useEffect(() => {
    setSelectedPointIndex(null);
    setShowMistakes(false);
    setPointRowDraft("");
  }, [result]);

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
        setResultProvenance(makeLocalResultProvenance("logistic-regression", { C: hyperparameters.C ?? 1 }, noise, nSamples, resolution, output.provenance, `synthetic ${datasetName}`));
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
    } else if (family === "classification" && dataSource === "synthetic" && !uploadedDatasetId && !customDatasetId
      && (isLocalBuiltinClassificationDataset(datasetName) || isLocalSyntheticClassificationDataset(datasetName))) {
      // Every classifier fits the SELECTED dataset here. The legacy preview
      // runners below always fit generated blobs; they remain only for the
      // blobs-gated toolbar preview buttons outside the local-first budget.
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
  }, [family, algorithm, datasetName, dataSource, uploadedDatasetId, customDatasetId, runLocalCustomPointsPreview, runLocalDimReductionPreview, runLocalRegressionPreview, runLocalKMeansPreview, runLocalClassificationPreview, runLocalGaussianNBPreview, runLocalDecisionTreePreview, runLocalKNNPreview, runLocalRandomForestPreview, runLocalPreview]);

  const startLocalFirstRun = useCallback(() => {
    setLocalFirstMode(true);
    setLocalFirstArmed(true);
  }, []);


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


  const fetchClassMetrics = useCallback(async () => {
    const localMetricClassifiers = ["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron"];
    const localMetricDatasets = ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"];
    if (localFirstMode && (!localFirstEligible || !localMetricClassifiers.includes(algorithm) || !localMetricDatasets.includes(datasetName))) {
      setClassMetrics(null);
      setClassMetricsLocal(false);
      setLocalMetricsError("Local classification metrics support the nine seeded synthetic datasets and 13 bounded classifiers. Reduce the settings or choose a supported preset.");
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
    localMetricsGenerationRef.current++;
    if (localMetricsRequestRef.current !== null) cancelLocalRequest(localMetricsRequestRef.current);
    localMetricsRequestRef.current = null;
    setClassMetrics(null);
    setClassMetricsLocal(false);
    setLocalMetricsLoading(false);
    setLocalMetricsProgress("");
    setLocalMetricsError("Classification metrics run locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("metrics");
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstEligible, runCataloguedLocal, cancelLocalRequest]);

  const fetchRegMetrics = useCallback(async () => {
    if (localFirstMode && (!localFirstEligible || !["sine", "diabetes", "diabetes-full"].includes(datasetName))) {
      setRegMetrics(null);
      setRegMetricsLocal(false);
      setLocalMetricsError("Local regression metrics support the seeded sine and bundled Diabetes datasets. Reduce the settings or choose a supported preset.");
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
    localMetricsGenerationRef.current++;
    if (localMetricsRequestRef.current !== null) cancelLocalRequest(localMetricsRequestRef.current);
    localMetricsRequestRef.current = null;
    setRegMetrics(null);
    setRegMetricsLocal(false);
    setLocalMetricsLoading(false);
    setLocalMetricsProgress("");
    setLocalMetricsError("Regression metrics run locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("metrics");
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
    setAnalysisError("Classification cross-validation runs locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("cv");
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest]);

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
    setAnalysisError("Coefficient analysis runs locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("coefficients");
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest]);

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
    setAnalysisError("Learning curves run locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("learning");
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest]);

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
    setAnalysisError("Learning curves run locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("learning");
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest]);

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
    setAnalysisError("Regression cross-validation runs locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("cv");
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, localFirstMode, localFirstSelection, runCataloguedLocal, cancelLocalRequest]);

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
    setAnalysisProgress("Preparing the elbow analysis…");
    setAnalysisLoading(true);
    setActivePanel("elbow");
    const controller = new AbortController();
    elbowAbortRef.current = controller;
    try {
      void controller;
      setAnalysisError("Elbow analysis is available for the supported local presets. Choose a bounded preset or reduce the settings, then run the local analysis.");
      setAnalysisProgress("Elbow analysis is not available for this configuration.");
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError") && generation === analysisGenerationRef.current) {
        setAnalysisProgress("Legacy FastAPI elbow analysis failed.");
        setAnalysisError(err instanceof Error ? err.message : "The legacy elbow analysis could not be completed.");
      }
    } finally {
      if (elbowAbortRef.current === controller) elbowAbortRef.current = null;
      if (generation === analysisGenerationRef.current) setAnalysisLoading(false);
    }
  }, [datasetName, noise, nSamples, localFirstMode, runCataloguedLocal, cancelLocalRequest]);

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
    setAnalysisError("Decision paths run locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    setActivePanel("decision");
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, dataSource, uploadedDatasetId, customDatasetId, localFirstMode, runCataloguedLocal, cancelLocalRequest]);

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
    if (!liveUpdatesEnabled && (localCsvMode || localFirstArmed)) {
      setLocalProgress("Live updates off — the previous result stays on screen. Choose Run changes to fit the new settings, or Revert to restore them.");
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
        : "This local preset exceeds the worker's current input or compute limits. Reduce the settings or choose a supported preset.");
      return;
    }
    setLocalProgress("This configuration is not supported by the local worker. Reduce the settings or choose a supported preset.");
  }, [previewConfigKey, localFirstCandidate, localFirstEligible, localFirstMode, localFirstArmed, liveUpdatesEnabled, runLocalForCurrentConfig, dataSource, family, localCsvInput, localCsvMode, localCsvRunEligible, localCsvRunReason, runLocalCsvPreview, localCustomPointsRunEligible, localCustomPointsRunReason, runLocalCustomPointsPreview]);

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
  const derivedExperimentTitle = `${algorithmInfo?.label ?? algorithm} on ${datasetName}`;
  useEffect(() => {
    if (!experimentTitleTouchedRef.current) setExperimentTitle(derivedExperimentTitle);
  }, [derivedExperimentTitle]);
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
    datasetStagingRef.current = null;
    setDatasetStagingActive(false);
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
    datasetStagingRef.current = null;
    setDatasetStagingActive(false);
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

  // Notebook lift-out (§6): publish the live workspace props to the shell so
  // Notebook renders the single GuestRunWorkspace instance. Stable callback
  // wrappers forward to the latest replay/restore closures via refs.
  const notebookSourceData = useMemo(
    () => (guestRunConfig?.family === "classification" && guestRunConfig.dataset_name === "uploaded-csv" && localCsvInput
      ? { X: localCsvInput.X, y: localCsvInput.y, row_ids: localCsvInput.rowIds }
      : null),
    [guestRunConfig, localCsvInput],
  );
  const notebookWorkspaceResult = isClass(result) || isReg(result) || (result !== null && "embedding" in result) ? result : isClust(result) ? asGuestClusteringResult(result) : null;
  useNotebookPublish({
    onNotebookProps,
    result: notebookWorkspaceResult,
    config: guestRunConfig,
    provenance: guestRunRequestMatchesDisplayedResult ? localProvenance : null,
    sourceData: notebookSourceData,
    onReplay: replayGuestRun,
    onRestoreConfig: restoreGuestConfig,
  });

  // Dirty tracking (§3): snapshot the draft at each observed fit/replay so
  // later edits can be labelled Dirty with Run changes / Revert actions.
  const draftConfigKey = (snapshot: DatasetStagingSnapshot) => JSON.stringify([
    snapshot.family, snapshot.algorithm, snapshot.hyperparameters, snapshot.datasetName,
    snapshot.noise, snapshot.nSamples, snapshot.resolution, snapshot.dataSource,
    snapshot.localCsvInput?.sha256 ?? null, snapshot.customPoints,
  ]);
  useEffect(() => {
    if (!result || !resultProvenance) return;
    const state = useAppStore.getState();
    const snapshot: DatasetStagingSnapshot = {
      dataSource,
      family: state.family,
      algorithm: state.algorithm,
      hyperparameters: { ...state.hyperparameters },
      datasetName: state.datasetName,
      noise: state.noise,
      nSamples: state.nSamples,
      resolution: state.resolution,
      uploadedDatasetId: state.uploadedDatasetId,
      customDatasetId: state.customDatasetId,
      localCsvInput,
      customPoints,
    };
    committedSnapshotRef.current = { snapshot, key: draftConfigKey(snapshot) };
    // Capture once per observed result; the draft at that render is the fit.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resultProvenance?.observedAt]);
  const currentDraftSnapshot: DatasetStagingSnapshot = {
    dataSource,
    family,
    algorithm,
    hyperparameters,
    datasetName,
    noise,
    nSamples,
    resolution,
    uploadedDatasetId,
    customDatasetId,
    localCsvInput,
    customPoints,
  };
  const isDirtyDraft = Boolean(
    result
    && committedSnapshotRef.current
    && draftConfigKey(currentDraftSnapshot) !== committedSnapshotRef.current.key,
  );
  const revertDraftToCommitted = () => {
    const committed = committedSnapshotRef.current?.snapshot;
    if (!committed) return;
    useAppStore.setState({
      family: committed.family,
      algorithm: committed.algorithm,
      hyperparameters: { ...committed.hyperparameters },
      datasetName: committed.datasetName,
      noise: committed.noise,
      nSamples: committed.nSamples,
      resolution: committed.resolution,
      uploadedDatasetId: committed.uploadedDatasetId,
      customDatasetId: committed.customDatasetId,
    });
    setDataSource(committed.dataSource);
    setLocalCsvInput(committed.localCsvInput);
    setCustomPoints(committed.customPoints);
    setShowPointEditor(committed.dataSource === "custom");
    datasetStagingRef.current = null;
    setDatasetStagingActive(false);
  };
  const runDirtyChanges = () => {
    const button = document.getElementById("ml-run-button");
    button?.focus();
    button?.click();
  };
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

  const handleUploadedDatasetReady = (dataset: LocalCsvRunInput) => {
    clearUploadedCsv();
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
        setExplainError("Point explanations are unavailable for this data source because the plotted axes do not preserve the fitted model's original feature space.");
        setExplainLoading(false);
        setActivePanel("explain");
        return;
      }
      const point: [number, number] = [dataX, dataY];
      void point;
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
      explainGenerationRef.current++;
      setExplainLoading(false);
      setExplainError("Explanations run locally now — choose Run locally with a supported preset. The legacy server path was retired.");
    } else if (showPointEditor) {
      if (hasMappedLocalCsv || dataSource === "custom") setActivePanel("decision");
      else fetchDecisionPath([dataX, dataY]);
    }
  };


  // Point-inspector evidence (design §5): predicted class comes from the
  // nearest fitted grid cell at the row's coordinates — never inferred as a
  // row-level error from a distant pixel. Binary grids are probabilities
  // (contour present); multiclass grids are integer class surfaces.
  const classResultForInspector = result && isClass(result) ? result : null;
  const inspectorClassNames = (() => {
    if (!classResultForInspector) return [] as string[];
    const meta = (classResultForInspector as { viz_metadata?: { class_names?: string[] } }).viz_metadata;
    const labels = [...new Set(classResultForInspector.points.y)].sort((a, b) => a - b);
    return labels.map((label) => meta?.class_names?.[label] ?? `Class ${label}`);
  })();
  const inspectorPredictedFor = useCallback((point: number[]): number | null => {
    const current = classResultForInspector;
    if (!current || !current.grid_bounds || !current.grid.length) return null;
    const { x_min, x_max, y_min, y_max } = current.grid_bounds;
    const rows = current.grid.length;
    const cols = current.grid[0]?.length ?? 0;
    if (cols === 0 || x_max === x_min || y_max === y_min) return null;
    const column = Math.max(0, Math.min(cols - 1, Math.floor(((point[0] - x_min) / (x_max - x_min)) * cols)));
    const rowFromBottom = Math.max(0, Math.min(rows - 1, Math.floor(((point[1] - y_min) / (y_max - y_min)) * rows)));
    const value = current.grid[rows - 1 - rowFromBottom]?.[column];
    if (typeof value !== "number" || !Number.isFinite(value)) return null;
    if (current.contour_lines.length > 0) return value >= 0.5 ? 1 : 0;
    return Math.round(value);
  }, [classResultForInspector]);
  const inspectorMistakeIndices = useMemo(() => {
    if (!classResultForInspector) return [] as number[];
    const mistakes: number[] = [];
    classResultForInspector.points.X.forEach((point, index) => {
      const predicted = inspectorPredictedFor(point);
      if (predicted !== null && predicted !== classResultForInspector.points.y[index]) mistakes.push(index);
      return undefined;
    });
    return mistakes;
  }, [classResultForInspector, inspectorPredictedFor]);
  const selectedPoint = classResultForInspector && selectedPointIndex !== null
    ? {
        index: selectedPointIndex,
        features: classResultForInspector.points.X[selectedPointIndex] ?? [],
        observed: classResultForInspector.points.y[selectedPointIndex],
        predicted: (() => {
          const point = classResultForInspector.points.X[selectedPointIndex];
          return point ? inspectorPredictedFor(point) : null;
        })(),
      }
    : null;
  const setTabFromInspector = (index: number) => {
    setSelectedPointIndex(index);
    window.setTimeout(() => {
      document.querySelector<HTMLElement>("[data-point-inspector]")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 60);
  };
  const darkModeForLab = typeof document !== "undefined" && document.documentElement.classList.contains("dark");
  const showMetricsBtn = family === "classification" || family === "regression" || family === "clustering";
  const learnAccuracyAnswer = family === "classification" && classMetrics && Number.isFinite(classMetrics.accuracy)
    && classMetrics.accuracy >= 0 && classMetrics.accuracy <= 1
    ? classMetrics.accuracy
    : null;

  // Sidebar and its resize handle use their current desktop width. There is
  // no permanent right rail in the redesigned workspace.
  const sidebarW = winW >= 768 ? sidebarWidth : 0;
  const rightPanelW = 0;
  // Fallback only (measured container wins): 72–80px header.
  const navbarH = 88;
  const toolbarH = 56; // p-3 top+bottom + ~32px buttons
  const padX = 48;
  const padY = 48;
  const audienceContextH = audienceMode === "learn"
    ? (winW < 640 ? 128 : 104)
    : audienceMode === "research"
      ? (winW < 1024 ? 440 : 256)
      : 0;
  // Before-training data preview (§9): render the actual rows when they are
  // already in the browser (drawn points or a mapped CSV). Built-in seeded
  // datasets are generated inside the worker, so their exact rows appear
  // with the fitted result; the preview then stays a labelled summary.
  const previewPoints: { x: number; y: number; label: number }[] | null = dataSource === "custom"
    ? customPoints
    : dataSource === "upload" && localCsvInput
      ? localCsvInput.X.slice(0, 400).map((row, index) => ({ x: row[0], y: row[1], label: localCsvInput.y[index] }))
      : null;
  const previewTheme = getLabTheme(darkModeForLab);
  // Degenerate-safe bounds: a constant feature (or a single point) expands
  // to a window around the value instead of projecting off-canvas.
  const previewBounds = previewPoints && previewPoints.length > 0
    ? boundsFromPoints(previewPoints.map((p) => [p.x, p.y]))
    : null;

  const canvasW = chooseCanvasDimension(canvasViewport.width, winW - sidebarW - rightPanelW - padX);
  const canvasH = chooseCanvasDimension(canvasViewport.height, winH - navbarH - audienceContextH - toolbarH - padY);

  // "What happened?" interpretation (§14): generated only from the actual
  // configuration, the displayed result, fitted-set disagreement counts and
  // evaluated metrics when present. Nothing here invents an observation.
  const LINEAR_CLASSIFIERS = ["logistic-regression"];
  const LINEAR_REGRESSORS = ["linear-regression", "ridge", "lasso", "elastic-net"];
  const isLinearModel = LINEAR_CLASSIFIERS.includes(algorithm) || LINEAR_REGRESSORS.includes(algorithm);
  const datasetNameLower = datasetName.toLowerCase();
  const isCurvedDataset = datasetNameLower.includes("moon") || datasetNameLower.includes("circle") || datasetNameLower.includes("xor") || datasetNameLower.includes("spiral");
  const heldoutAccuracyValue = (() => {
    const metrics = localHeldoutMetrics?.metrics as Record<string, unknown> | undefined;
    const accuracy = metrics?.accuracy;
    return typeof accuracy === "number" && Number.isFinite(accuracy) ? accuracy : null;
  })();
  const whatHappened: { learned: string; struggled: string | null; why: string | null; next: string | null; tryNonlinearModel: boolean } | null = !result
    ? null
    : family === "classification"
      ? {
          learned: `${algorithmInfo?.label ?? algorithm} fitted the displayed ${datasetName} points and produced the colored regions and boundary above.${heldoutAccuracyValue !== null ? ` On held-out examples it classified ${(heldoutAccuracyValue * 100).toFixed(1)}% correctly.` : ""} ${algorithmInfo?.description ?? ""}`.trim(),
          struggled: inspectorMistakeIndices.length > 0
            ? `${inspectorMistakeIndices.length} displayed (fitted) point${inspectorMistakeIndices.length === 1 ? "" : "s"} disagree with the fitted prediction. Fitted points were seen during training, so this is a fit diagnostic — not held-out evidence.`
            : "No displayed (fitted) point disagrees with the fitted prediction. That does not guarantee held-out accuracy; open Performance for held-out metrics.",
          why: isLinearModel && isCurvedDataset
            ? "The class groups curve around each other, while this model produces a straight decision boundary in the current feature space, which limits how closely it can follow those curves."
            : noise > 0
              ? `Generator noise (${noise.toFixed(2)}) places some observations from each class inside the other class's region, so overlapping areas cannot be separated perfectly by any boundary.`
              : "Any remaining errors reflect how well this model's boundary shape matches the arrangement of the classes in feature space.",
          next: isLinearModel && isCurvedDataset
            ? "Keep the dataset and evaluation unchanged, then try a nonlinear model (for example a decision tree) and compare held-out metrics."
            : "Change one thing at a time — for example the dataset noise or a model parameter — rerun, and compare the same held-out metric.",
          tryNonlinearModel: isLinearModel && isCurvedDataset,
        }
      : family === "regression"
        ? {
            learned: `${algorithmInfo?.label ?? algorithm} fitted the displayed ${datasetName} observations; the surface shows its predicted target value across the feature grid. ${algorithmInfo?.description ?? ""}`.trim(),
            struggled: "The plot alone does not show prediction error. Open Performance for held-out MAE, RMSE and R², and inspect where residuals are largest.",
            why: noise > 0 ? `Generator noise (${noise.toFixed(2)}) was added to the target, so even a well-fitting model cannot predict the noise component of individual observations.` : "Residuals reflect both model bias (a shape the model cannot represent) and observation noise that no model can predict from these features.",
            next: "Keep the data and split unchanged, then try a more flexible model or a different regularization strength and compare held-out RMSE.",
            tryNonlinearModel: false,
          }
        : family === "clustering"
          ? {
              learned: `${algorithmInfo?.label ?? algorithm} assigned the displayed ${datasetName} points to clusters; the colored regions show where each cluster is closest. ${algorithmInfo?.description ?? ""}`.trim(),
              struggled: "Cluster assignments are descriptions of this dataset, not verified ground truth. Open Model details for the elbow/inspection views where available.",
              why: "Clusters are formed from distance in feature space, so elongated or differently scaled groups may be split or merged in ways that do not match human groupings.",
              next: "Try a different number of clusters, or a density-based method for non-spherical groups, keeping the dataset unchanged.",
              tryNonlinearModel: false,
            }
          : {
              learned: `${algorithmInfo?.label ?? algorithm} projected the ${datasetName} data into the displayed coordinates. ${algorithmInfo?.description ?? ""}`.trim(),
              struggled: "A two-dimensional projection can omit information; nearby points here may differ in the omitted dimensions.",
              why: "Projection methods preserve different properties (variance, neighborhoods, or class separation), so the apparent structure depends on the method.",
              next: "Compare with a different projection method on the same data and check the explained-variance information shown with the chart.",
              tryNonlinearModel: false,
            };

  return (
    <div className="mx-auto flex w-full min-w-0 max-w-[1540px] flex-1 flex-col gap-3 px-4 py-3 md:px-6 md:py-4">
      <header className="space-y-2 border-b border-border pb-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0 max-w-2xl">
            <h1 className="text-xl font-semibold leading-tight tracking-[-0.025em] text-foreground md:text-2xl">Machine Learning Lab</h1>
            <p className="mt-0.5 text-xs leading-5 text-muted-foreground md:text-sm">See how a model learns from data, then change a setting to test it.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div role="group" aria-label="Learning mode" className="flex rounded-md border border-border bg-card p-0.5">
              {AUDIENCE_MODE_OPTIONS.map((option) => (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={audienceMode === option.value}
                  onClick={() => onAudienceModeChange?.(option.value)}
                  className={`inline-flex min-h-11 items-center rounded px-3 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring md:min-h-9 md:text-sm ${audienceMode === option.value ? "bg-accent text-accent-foreground" : "text-muted-foreground hover:bg-accent/50 hover:text-foreground"}`}
                >
                  {option.label}
                </button>
              ))}
            </div>
            <details className="relative">
              <summary className="inline-flex min-h-11 cursor-pointer list-none items-center rounded-md border border-border bg-card px-3 text-xs font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring md:min-h-9 [&::-webkit-details-marker]:hidden">About modes</summary>
              <div className="absolute right-0 z-30 mt-2 w-80 max-w-[calc(100vw-2rem)] rounded-xl border border-border bg-card p-4 text-sm leading-relaxed shadow-lg">
                <p><strong className="text-foreground">Learn</strong> <span className="text-muted-foreground">— guided steps, plain-language explanations and a prediction question for beginners.</span></p>
                <p className="mt-2"><strong className="text-foreground">Explore</strong> <span className="text-muted-foreground">— the full experiment workspace for independent investigation.</span></p>
                <p className="mt-2"><strong className="text-foreground">Research</strong> <span className="text-muted-foreground">— raw output values, runtime provenance and complete configuration evidence.</span></p>
                <p className="mt-2 text-[13px] text-muted-foreground">Switching modes keeps your dataset, configuration and current result.</p>
              </div>
            </details>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <label className="flex w-full min-w-0 items-center gap-2 sm:w-auto sm:flex-1 sm:max-w-md">
            <span className="sr-only">Experiment name</span>
            <input
              aria-label="Experiment name"
              value={experimentTitle}
              onChange={(event) => {
                experimentTitleTouchedRef.current = true;
                setExperimentTitle(event.target.value);
              }}
              className="min-h-11 w-full rounded-md border border-transparent bg-transparent px-2 text-base font-medium text-foreground transition-colors hover:border-border focus:border-border focus:bg-card focus:outline-none focus:ring-2 focus:ring-ring md:min-h-9"
            />
          </label>
          <p className="w-full text-xs text-muted-foreground lg:w-auto">
            {datasetName} · {algorithmInfo?.label ?? algorithm} ·{" "}
            {localLoading ? "Running locally…" : result ? (isDirtyDraft ? "Previous configuration — settings changed" : "Result ready") : "Not run yet"}
          </p>
          <span className="ml-auto flex flex-wrap items-center gap-2">
            <ShareButton />
            <button
              type="button"
              disabled={!guestRunRequestMatchesDisplayedResult}
              title={guestRunRequestMatchesDisplayedResult ? "Open Notebook at the save action for the current run" : "Run a model first — only a displayed run can be saved"}
              onClick={() => {
                onOpenNotebook?.();
                window.setTimeout(() => {
                  const saveButton = document.getElementById("guest-run-save-current");
                  saveButton?.scrollIntoView({ behavior: "smooth", block: "nearest" });
                  saveButton?.focus();
                }, 80);
              }}
              className="inline-flex min-h-11 items-center rounded-md bg-primary px-3 text-xs font-semibold text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring md:min-h-9"
            >
              Save run
            </button>
          </span>
        </div>
      </header>
      {audienceMode === "learn" && (
        <section aria-labelledby="learn-context-title" className="border border-border border-l-[3px] border-l-primary bg-card/80 px-4 py-3 md:px-5">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <h2 id="learn-context-title" className="text-sm font-semibold">Learn this experiment</h2>
            <p className="text-xs text-muted-foreground">{algorithmInfo?.label ?? algorithm}: {algorithmInfo?.description ?? "The selected algorithm computes an output from the chosen data."}</p>
          </div>
          <ol className="mt-3 grid gap-2 text-xs leading-[1.45] sm:grid-cols-3" aria-label="Guided experiment steps">
            <li><span className="font-semibold text-primary">01 · Notice</span><span className="block text-muted-foreground">Choose data and model. What pattern should the plot preserve?</span></li>
            <li><span className="font-semibold text-primary">02 · Predict</span><span className="block text-muted-foreground">Will accuracy on examples kept out of model fitting reach 80%?</span></li>
            <li><span className="font-semibold text-primary">03 · Check</span><span className="block text-muted-foreground">Run, open Metrics, change one setting, then compare.</span></li>
          </ol>
          <div className="mt-3 border-t border-border pt-2 text-xs leading-[1.45]" aria-label="Prediction question">
            <p><span className="font-semibold">Prediction question:</span> Did the current classifier correctly classify at least 80% of held-out examples?</p>
            {learnAccuracyAnswer === null
              ? <p className="mt-1 text-muted-foreground">Answer unavailable until current classification metrics finish. Open Metrics to calculate it.</p>
              : <details className="mt-1">
                  <summary className="w-fit cursor-pointer font-medium underline underline-offset-2">Reveal answer from this run</summary>
                  <p className="mt-1">{learnAccuracyAnswer >= 0.8 ? "Yes" : "No"}: accuracy, the share classified correctly in the examples kept out of model fitting, is {(learnAccuracyAnswer * 100).toFixed(1)}% ({learnAccuracyAnswer >= 0.8 ? "at least" : "below"} 80%). Accuracy can hide poor results for a less common class, so also inspect per-class precision and recall.</p>
                </details>}
          </div>
          {family === "classification" && <details className="mt-2 text-[11px] text-muted-foreground">
            <summary className="w-fit cursor-pointer underline underline-offset-2">Glossary</summary>
            <dl className="mt-1 grid gap-x-3 gap-y-1 sm:grid-cols-[max-content_1fr]">
              <dt className="font-medium text-foreground">Held-out examples</dt><dd>Examples excluded from model fitting and used afterward to evaluate predictions.</dd>
              <dt className="font-medium text-foreground">Accuracy</dt><dd>Correct predictions divided by all evaluated examples. With uneven class counts, this can hide weak results for a smaller class.</dd>
              <dt className="font-medium text-foreground">Precision</dt><dd>Of the examples predicted as a class, the share that truly belong to that class.</dd>
              <dt className="font-medium text-foreground">Recall</dt><dd>Of the examples that truly belong to a class, the share the model finds.</dd>
            </dl>
          </details>}
          <p className="mt-1 text-[11px] text-muted-foreground">Explore sigmoid and thresholds in <a className="underline underline-offset-2" href="/learn">Learn</a>.</p>
        </section>
      )}
      {audienceMode === "research" && (
        <section aria-labelledby="research-evidence-title" className="rounded-xl border border-border bg-card p-5">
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
      <section aria-labelledby="experiment-controls-title" className="border border-border bg-card p-4 md:p-5">
        <h2 id="experiment-controls-title" className="text-base font-semibold tracking-tight text-foreground">Experiment controls</h2>
        <p className="mt-0.5 text-xs leading-5 text-muted-foreground">Choose a dataset source, then run the model. Adjust the dataset and model in Setup.</p>
        <div className="mt-3 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-foreground">Dataset source</h3>
            <div className="mt-2 flex flex-wrap items-center gap-2">
        {/* Single dataset picker (ML_LAB_DESIGN §4): Samples · Real data ·
            Import · Create. Switching panels never refits or discards the
            displayed result; the active run changes only when Run executes.
            Samples/Real data resolve in the setup sidebar dataset picker. */}
        <button
          type="button"
          onClick={() => setDatasetSheetOpen(true)}
          aria-expanded={datasetSheetOpen}
          aria-controls="dataset-picker-sheet"
          className="min-h-11 rounded-md border border-border px-3 py-1.5 text-xs font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring md:hidden"
        >
          Dataset: {datasetPickerTab === "samples" ? "Samples" : datasetPickerTab === "real" ? "Real data" : datasetPickerTab === "import" ? "Import" : "Create"} — Change
        </button>
        {datasetSheetOpen && (
          <div className="fixed inset-0 z-40 bg-black/50 md:hidden" onClick={() => setDatasetSheetOpen(false)} aria-hidden="true" />
        )}
        <div
          id="dataset-picker-sheet"
          role="group"
          aria-label="Dataset source"
          className={datasetSheetOpen
            ? "fixed inset-x-0 bottom-0 z-50 max-h-[92dvh] space-y-1 overflow-y-auto rounded-t-2xl border-t border-border bg-card p-4 pb-[calc(1rem+env(safe-area-inset-bottom))] shadow-xl md:static md:z-auto md:max-h-none md:overflow-visible md:rounded-none md:border-0 md:bg-transparent md:p-0 md:pb-0 md:shadow-none"
            : "space-y-1 max-md:hidden"}
        >
          <div className="mb-2 flex items-center justify-between gap-2 md:hidden">
            <span className="text-sm font-semibold text-foreground">Choose data</span>
            <span className="flex gap-2">
              <button type="button" onClick={() => setDatasetSheetOpen(false)} className="min-h-11 rounded-md border border-border px-3 py-1.5 text-xs font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                Back
              </button>
              {datasetStagingActive && (
                <button
                  type="button"
                  onClick={() => { cancelStagedData(); setDatasetSheetOpen(false); }}
                  className="min-h-11 rounded-md border border-border px-3 py-1.5 text-xs font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  Cancel
                </button>
              )}
              {datasetStagingActive && (
                <button
                  type="button"
                  onClick={() => { commitStagedData(); setDatasetSheetOpen(false); }}
                  className="min-h-11 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground transition-colors duration-150 hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  Use data
                </button>
              )}
            </span>
          </div>
          <div className="flex rounded-md border border-border overflow-hidden" role="tablist" aria-label="Dataset source tabs">
            {([
              { id: "samples", label: "Samples", sources: ["synthetic"] as DataSource[] },
              { id: "real", label: "Real data", sources: ["synthetic"] as DataSource[] },
              { id: "import", label: "Import", sources: ["upload", "inline"] as DataSource[] },
              { id: "create", label: "Create", sources: ["custom", "generator"] as DataSource[] },
            ]).map((tabItem) => {
              const active = datasetPickerTab === tabItem.id;
              return (
                <button
                  key={tabItem.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => {
                    setDatasetPickerTab(tabItem.id as "samples" | "real" | "import" | "create");
                    const next = tabItem.sources[0];
                    beginDatasetStaging(next);
                    setDataSource(next);
                    setShowPointEditor(next === "custom");
                  }}
                  className={`min-h-11 px-2.5 md:px-3 py-1.5 text-[11px] md:text-xs font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring ${
                    active ? "bg-primary text-primary-foreground" : "text-foreground hover:bg-accent"
                  }`}
                >
                  {tabItem.label}
                </button>
              );
            })}
          </div>
          {(dataSource === "upload" || dataSource === "inline") && (
            <div className="flex gap-1" role="group" aria-label="Import method">
              {([
                { value: "upload" as DataSource, label: "File" },
                { value: "inline" as DataSource, label: "Paste table" },
              ]).map((option) => (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={dataSource === option.value}
                  onClick={() => {
                    beginDatasetStaging(option.value);
                    setDataSource(option.value);
                    setShowPointEditor(false);
                  }}
                  className={`min-h-11 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${dataSource === option.value ? "border-primary bg-primary/10 text-foreground" : "border-border text-muted-foreground hover:bg-accent"}`}
                >
                  {option.label}
                </button>
              ))}
            </div>
          )}
          {(dataSource === "custom" || dataSource === "generator") && (
            <div className="flex gap-1" role="group" aria-label="Create method">
              {([
                { value: "custom" as DataSource, label: "Draw points" },
                { value: "generator" as DataSource, label: "Generate data" },
              ]).map((option) => (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={dataSource === option.value}
                  onClick={() => {
                    beginDatasetStaging(option.value);
                    setDataSource(option.value);
                    setShowPointEditor(option.value === "custom");
                  }}
                  className={`min-h-11 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${dataSource === option.value ? "border-primary bg-primary/10 text-foreground" : "border-border text-muted-foreground hover:bg-accent"}`}
                >
                  {option.label}
                </button>
              ))}
            </div>
          )}
          <p className="max-w-md text-[10px] leading-4 text-muted-foreground" role="status">
            {dataSource === "synthetic"
              ? `Samples/Real data: ${datasetName} from the setup dataset picker, ${nSamples} rows. Counts, source and compatibility are shown beside the picker.`
              : dataSource === "upload"
                ? localCsvInput
                  ? `Import: mapped CSV ready in this browser — ${localCsvInput.X.length} usable rows. Review exclusions before running.`
                  : "Import a file, review mapped rows and exclusions, then Run locally. Values stay in this browser."
                : dataSource === "inline"
                  ? "Paste a table, map features and target, review exclusions, then Run locally."
                  : dataSource === "custom"
                    ? `Create by drawing: ${customPoints.length} points placed. Undo/clear and keyboard entry live in the draw panel.`
                    : "Create by generating: tune the generator, then use the generated set as drawn points."}
          </p>
          {datasetStagingActive && (
            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Staged data source">
              <span role="status" className="text-[10px] text-muted-foreground">
                Previewing {dataSource} — your current result is unchanged.
              </span>
              <button type="button" onClick={commitStagedData} className="min-h-11 rounded-md bg-primary px-3 py-1.5 text-[11px] font-medium text-primary-foreground transition-colors duration-150 hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                Use data
              </button>
              <button type="button" onClick={cancelStagedData} className="min-h-11 rounded-md border border-border px-3 py-1.5 text-[11px] font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                Cancel
              </button>
            </div>
          )}
        </div>

            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3">

        <button id="ml-run-button" aria-label="Run model locally in this browser" onClick={localLoading ? cancelLocalPreview : datasetStagingActive ? undefined : localCsvInput ? localCsvRunEligible ? startLocalCsvRun : undefined : dataSource === "custom" ? localCustomPointsRunEligible ? startLocalCustomPointsRun : undefined : localFirstEligible ? startLocalFirstRun : undefined} disabled={loading || (!localLoading && (datasetStagingActive || Boolean(localCsvInput && !localCsvRunEligible) || Boolean(dataSource === "custom" && !localCustomPointsRunEligible) || (!localCsvInput && dataSource !== "custom" && !localFirstEligible)))} title={datasetStagingActive ? "Choose Use data or Cancel in the dataset picker first" : undefined} className="inline-flex min-h-[50px] items-center justify-center rounded-lg bg-primary px-6 text-[15px] font-semibold text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
          {loading ? "Computing..." : localLoading ? "Cancel local run" : datasetStagingActive ? "Use data first" : localCsvInput ? localCsvRunEligible ? "Run model" : "Choose supported classifier" : dataSource === "custom" ? localCustomPointsRunEligible ? "Run model" : "Add points to continue" : localFirstEligible ? "Run model" : "Unsupported configuration"}
        </button>
        {datasetStagingActive && <span className="max-w-xl text-[10px] text-muted-foreground" role="status">Staged data is not running yet — choose Use data to switch source, or Cancel to restore the previous data.</span>}
        <label className="inline-flex min-h-11 items-center gap-1.5 text-[11px] text-muted-foreground">
          <input
            type="checkbox"
            checked={liveUpdatesEnabled}
            onChange={(event) => setLiveUpdatesEnabled(event.target.checked)}
            className="h-4 w-4 accent-primary"
          />
          Live updates
        </label>
        {localCsvInput && localCsvRunEligible && <details className="w-full text-sm text-muted-foreground"><summary className="cursor-pointer font-medium text-foreground underline underline-offset-2">Execution details</summary><p className="mt-1 max-w-3xl leading-relaxed">Mapped CSV rows stay in this browser. The pinned Pyodide runtime preloads during idle time when your connection allows; otherwise the first local run downloads it. After starting, configuration changes recompute locally.</p></details>}
        {localCsvInput && !localCsvRunEligible && <span className="max-w-xl text-[10px] text-muted-foreground">{localCsvRunReason}</span>}
        {dataSource === "custom" && <span className="max-w-xl text-[10px] text-muted-foreground">{localCustomPointsRunEligible ? "Local runs fit the classifier from the plotted points in this browser. Once started, point or configuration changes recompute locally." : localCustomPointsRunReason}</span>}
        {localFirstCandidate && !localFirstEligible && <span className="max-w-xl text-sm text-muted-foreground">{localFirstLimitReason ?? "This configuration is not supported by the local worker."}</span>}
        {localFirstCandidate && localFirstEligible && <details className="w-full text-sm text-muted-foreground"><summary className="cursor-pointer font-medium text-foreground underline underline-offset-2">Execution details</summary><p className="mt-1 max-w-3xl leading-relaxed">This bounded preset runs in a browser worker. The pinned Pyodide runtime preloads during idle time when your connection allows; otherwise the first run downloads it. After choosing Run model, setting changes in this view stay on-device.</p></details>}

        {!localFirstEligible && family === "regression" && ["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor", "knn-regressor", "random-forest-regressor", "gradient-boosting-regressor", "gaussian-process-regressor", "mlp-regressor"].includes(algorithm) && dataSource === "synthetic" && ["sine", "diabetes", "diabetes-full"].includes(datasetName) && !uploadedDatasetId && !customDatasetId && nSamples <= 1000 && resolution <= 120 && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalRegressionPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local regression preview" : `Run ${algorithm === "decision-tree-regressor" ? "Decision Tree Regressor" : algorithm === "svr-linear" ? "Linear SVR" : algorithm === "svr-rbf" ? "RBF SVR" : algorithm === "svr-poly" ? "Polynomial SVR" : algorithm === "random-forest-regressor" ? "Random Forest Regressor" : algorithm === "gradient-boosting-regressor" ? "Gradient Boosting Regressor" : algorithm === "gaussian-process-regressor" ? "Gaussian Process Regressor" : algorithm === "mlp-regressor" ? "MLP Regressor" : algorithm} locally with Pyodide`}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <details className="w-full text-sm text-muted-foreground"><summary className="cursor-pointer font-medium text-foreground underline underline-offset-2">About this preview run</summary><span className="mt-1 block max-w-3xl leading-relaxed">{datasetName === "sine" ? "Seeded sine-cosine observations with controlled Gaussian target noise." : datasetName === "diabetes" ? "The 442-row sklearn Diabetes dataset uses standardized BMI and S5 to predict a quantitative progression measure. No synthetic noise is added; this model is for a teaching dataset, not diagnosis." : "The same 442-row sklearn Diabetes dataset uses all 10 standardized inputs; PCA projects them to two displayed axes before fitting. No synthetic noise is added; this model is for a teaching dataset, not diagnosis."} Linear regression fits a plane, Ridge uses L2 regularization, Lasso encourages sparse coefficients with L1 regularization, ElasticNet mixes L1/L2 penalties, SVR fits an epsilon-insensitive tube (epsilon fixed at 0.1), a decision tree partitions feature space into constant predictions, and KNN averages the selected number of nearest training targets. Random Forest averages seeded trees fitted to bootstrap samples; Gradient Boosting adds shallow trees sequentially to reduce residual error. Gaussian Process returns a posterior mean and latent-function standard deviation using a fixed Constant×RBF kernel; alpha regularizes the training covariance. MLP Regressor learns a one-hidden-layer nonlinear mapping over 500 iterations with a fixed seed. SVR, KNN, ensembles, Gaussian Process and MLP enforce local compute caps.</span></details>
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


          </div>
        </div>
      </section>

      {(localLoading || localProgress || localError || localProvenance) && (
        <div className="rounded-lg border border-border bg-surface-2 px-4 py-3 text-sm leading-relaxed" role="status" aria-live="polite" aria-busy={localLoading}>
          {localLoading && <p>{localProgress}</p>}
          {localError && <><p className="text-destructive">Local preview failed: {localError}</p><button onClick={localCsvInput ? runLocalCsvPreview : runLocalForCurrentConfig} className="mt-1 rounded border border-border px-2 py-1 hover:bg-accent">Retry local preview</button></>}
          {localProvenance && <p>Local computation completed. See result provenance below.</p>}
          {!localLoading && !localError && !localProvenance && localProgress && <p>{localProgress}</p>}
        </div>
      )}
      {localComputeEstimate && (
        <details className="rounded-lg border border-border bg-card px-4 py-3 text-sm text-muted-foreground">
          <summary className="cursor-pointer font-medium text-foreground">Compute estimate</summary>
          <div className="mt-2"><ComputeEstimateNote estimate={localComputeEstimate} /></div>
        </details>
      )}

      {result && (
        <>
        {isDirtyDraft && (
          <div role="status" className="flex min-h-11 flex-wrap items-center gap-3 rounded-lg border border-amber-600/40 bg-amber-500/10 px-4 py-3 text-sm">
            <strong className="text-foreground">Previous result shown — settings changed since this run.</strong>
            <span className="text-muted-foreground">{liveUpdatesEnabled ? "Recomputing locally…" : "Live updates are off, so nothing refitted yet."} Analysis stays tied to the previous run.</span>
            <button type="button" onClick={runDirtyChanges} className="min-h-11 rounded-md bg-primary px-3 py-1.5 font-medium text-primary-foreground transition-colors duration-150 hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
              Run changes
            </button>
            <button type="button" onClick={revertDraftToCommitted} className="min-h-11 rounded-md border border-border px-3 py-1.5 font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
              Revert
            </button>
          </div>
        )}
        <details className="rounded-xl border border-border bg-card p-5 text-sm leading-relaxed">
          <summary id="result-provenance-title" className="cursor-pointer text-base font-semibold text-foreground">Result provenance and runtime details</summary>
          <p className="mt-2 text-[13px] text-muted-foreground">A plotted output is computed over the current view; it is not a held-out performance score. Evaluate generalization with an appropriate split, and remember that a two-dimensional projection can omit information.</p>
          <div className="mt-3">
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
          </div>
        </details>
        </>
      )}
      {/* Full saved-runs management lives in Notebook (§6 lift-out); the
          experiment keeps only a slim hand-off so the plot stays first. */}
      <div id="guest-run-workspace-bar" className="flex min-h-11 flex-wrap items-center gap-3 rounded-xl border border-border bg-card px-4 py-3">
        <span className="text-sm font-medium text-foreground">Saved runs &amp; projects</span>
        <span className="text-sm text-muted-foreground">
          {guestRunRequestMatchesDisplayedResult ? "Current run is ready to save in Notebook." : "Save, reopen, annotate or export work in Notebook — your experiment stays as-is."}
        </span>
        <button
          type="button"
          onClick={() => onOpenNotebook?.()}
          className="min-h-11 rounded-md border border-border px-3 py-1.5 text-sm font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          Open Notebook
        </button>
      </div>

      {classResultForInspector && (
        <div className="border-b border-border bg-card/30 px-3 md:px-5" data-ml-chart-key>
          <PlotLegend
            dark={darkModeForLab}
            showBoundary={classResultForInspector.contour_lines.length > 0}
            total={classResultForInspector.points.y.length}
            entries={[...new Set(classResultForInspector.points.y)].sort((a, b) => a - b).map((label) => ({
              label,
              name: inspectorClassNames[label] ?? `Class ${label}`,
              count: classResultForInspector.points.y.filter((value) => value === label).length,
            }))}
          />
          <div className="flex flex-wrap items-center gap-2 pb-2 text-xs">
            <label className="inline-flex min-h-11 items-center gap-1.5">
              View data row
              <input
                type="number"
                min={1}
                max={classResultForInspector.points.y.length}
                step={1}
                value={pointRowDraft}
                onChange={(event) => setPointRowDraft(event.target.value)}
                placeholder="1–150"
                aria-label={`Row number from 1 to ${classResultForInspector.points.y.length}`}
                className="w-20 rounded-md border border-border bg-background px-2 py-1.5 text-xs tabular-nums"
              />
            </label>
            <button
              type="button"
              className="min-h-11 rounded-md border border-border px-3 py-1.5 font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              onClick={() => {
                const row = Number.parseInt(pointRowDraft, 10);
                if (Number.isInteger(row) && row >= 1 && row <= classResultForInspector.points.y.length) setSelectedPointIndex(row - 1);
              }}
            >
              Open row
            </button>
            <button
              type="button"
              aria-pressed={showMistakes}
              className="min-h-11 rounded-md border border-border px-3 py-1.5 font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              onClick={() => setShowMistakes((value) => !value)}
            >
              {showMistakes ? "Hide mistakes" : `Show mistakes (${inspectorMistakeIndices.length})`}
            </button>
            <label className="inline-flex min-h-11 items-center gap-1.5">
              <input
                type="checkbox"
                checked={highContrastEnabled}
                onChange={(event) => setHighContrastEnabled(event.target.checked)}
                className="h-4 w-4 accent-primary"
              />
              High contrast
            </label>
            {showMistakes && inspectorMistakeIndices.length === 0 && (
              <span role="status" className="text-muted-foreground">
                No mistakes among these displayed points. <button type="button" className="underline underline-offset-2" onClick={() => { setShowMistakes(false); fetchClassMetrics(); }}>Evaluate</button> to check held-out evidence.
              </span>
            )}
          </div>
          {selectedPoint && (
            <section aria-labelledby="point-inspector-title" className="mb-3 rounded-lg border border-border bg-background p-3 text-xs leading-5" data-point-inspector>
              <div className="flex flex-wrap items-start justify-between gap-2">
                <h3 id="point-inspector-title" className="text-sm font-semibold text-foreground">
                  Row {selectedPoint.index + 1} of {classResultForInspector.points.y.length}
                </h3>
                <button
                  type="button"
                  aria-label="Close point inspector"
                  className="min-h-11 rounded-md px-2 py-1 font-medium text-muted-foreground transition-colors duration-150 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => setSelectedPointIndex(null)}
                >
                  Close
                </button>
              </div>
              <dl className="mt-1 grid gap-x-4 gap-y-1 sm:grid-cols-2">
                <div><dt className="inline font-medium text-foreground">Observed: </dt><dd className="inline">{inspectorClassNames[selectedPoint.observed] ?? `Class ${selectedPoint.observed}`}</dd></div>
                <div><dt className="inline font-medium text-foreground">Source: </dt><dd className="inline">Fitted display set — not a held-out split. Use Evaluate for holdout evidence.</dd></div>
                <div><dt className="inline font-medium text-foreground">Predicted here: </dt><dd className="inline">{selectedPoint.predicted === null ? "Unavailable for this grid" : (inspectorClassNames[selectedPoint.predicted] ?? `Class ${selectedPoint.predicted}`)}</dd></div>
                {selectedPoint.features.map((value, featureIndex) => (
                  <div key={featureIndex}><dt className="inline font-medium text-foreground">{`x${featureIndex + 1}: `}</dt><dd className="inline tabular-nums">{Number.isFinite(value) ? value.toPrecision(4) : "Missing — not in this row"}</dd></div>
                ))}
              </dl>
              <p className="mt-1.5 text-muted-foreground" role="status">
                {selectedPoint.predicted === null
                  ? "This row has no fitted-grid prediction in the displayed result, so no correctness claim is made."
                  : selectedPoint.predicted === selectedPoint.observed
                    ? "This displayed point matches its fitted prediction. That is not held-out evidence — use Evaluate for generalisation."
                    : "This displayed point differs from its fitted prediction. Use Evaluate for held-out counts, or Show mistakes to see every such row."}
              </p>
            </section>
          )}
        </div>
      )}

      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-xl font-semibold text-foreground">{algorithmInfo?.label ?? algorithm} — {datasetName}</h2>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-muted-foreground">
            {result
              ? family === "classification"
                ? "Fitted decision regions over the current feature grid. Displayed points are the fitted set — use Performance below for held-out metrics."
                : family === "regression"
                  ? "Fitted prediction surface over the current feature grid. Use Performance below for held-out error metrics."
                  : family === "clustering"
                    ? "Cluster assignments and regions over the displayed points."
                    : "Projected coordinates produced by the selected method."
              : "Data preview — the selected dataset before fitting. No boundary or metrics are shown until you run the model."}
          </p>
        </div>
        <div data-chart-tools className="flex flex-wrap items-center gap-2">
          {(family === "classification" || family === "regression") && result && isClass(result) && (
            <button type="button" onClick={() => setShow3D(!show3D)} aria-pressed={show3D} className="inline-flex min-h-11 items-center rounded-lg border border-border bg-card px-3 text-sm font-medium text-foreground transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
              {show3D ? "Show 2D" : "Show 3D"}
            </button>
          )}
          <button type="button" onClick={() => { canvasContainerRef.current?.requestFullscreen?.().catch(() => undefined); }} className="inline-flex min-h-11 items-center rounded-lg border border-border bg-card px-3 text-sm font-medium text-foreground transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Expand</button>
          <div className="flex gap-1">
            <ExportButton
              canvasRef={canvasRef}
              metrics={(localHeldoutMetrics?.metrics ?? classMetrics ?? regMetrics ?? undefined) as Record<string, unknown> | undefined}
              config={{ algorithm, hyperparameters, datasetName }}
            />
          </div>
        </div>
      </div>

      <div className="flex flex-col items-start gap-6 md:flex-row">
        {/* Data source panels */}
        {dataSource === "upload" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <UploadPanel onDatasetReady={handleUploadedDatasetReady} onClear={() => clearUploadedCsv()} onStartRead={handleCsvHandoffReadStart} initialHandoff={csvHandoff} />
          </div>
        )}
        {dataSource === "inline" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <InlineDataEditor onLocalHandoff={handleInlineCsvHandoff} />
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
                  onClick={() => { if (localCustomPointsRunEligible) startLocalCustomPointsRun(); }}
                  disabled={!localCustomPointsRunEligible || localLoading}
                  className="w-full mt-3 px-3 py-2 rounded-md bg-primary text-primary-foreground text-sm font-medium hover:bg-primary/90 transition-colors disabled:opacity-50"
                >
                  {localCustomPointsRunEligible ? "Run locally" : "Local limits not met"}
                </button>
                <p className="mt-2 text-[10px] text-muted-foreground">Local classification fits the plotted points in this browser when the displayed point and classifier limits are met.</p>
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
          className="relative flex h-[min(62dvh,640px)] min-h-[340px] flex-1 items-center justify-center overflow-hidden rounded-xl border border-border bg-card p-4 mobile-canvas-wrap"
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
                showCanvasLegend={false}
                selectedPointIndex={selectedPointIndex}
                highlightPointIndices={showMistakes ? inspectorMistakeIndices : undefined}
                onPointSelect={(index) => setSelectedPointIndex(index < 0 ? null : index)}
                highContrast={highContrastEnabled}
                zoomable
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
                colormap={highContrastEnabled ? undefined : regressionColormap}
                highContrast={highContrastEnabled}
                zoomable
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
          {!show3D && result && "embedding" in (result as unknown as Record<string, unknown>) && (
            <ErrorBoundary>
              <div className="space-y-2">
                <DimReductionCanvas embedding={(result as unknown as DimReductionResponse).embedding} points={(result as unknown as DimReductionResponse).points} width={canvasW} height={canvasH} info={(result as unknown as DimReductionResponse).info} />
                {(() => {
                  const embeddingResult = result as unknown as DimReductionResponse;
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

          {result && !isClass(result) && !isReg(result) && !isClust(result) && !("embedding" in (result as unknown as Record<string, unknown>)) && (
            <div className="max-w-lg space-y-3 text-center" role="status">
              <p className="text-base font-semibold text-foreground">This result could not be plotted</p>
              <p className="text-sm leading-relaxed text-muted-foreground">
                The run finished, but its output does not match a known plot shape (classification surface, regression surface, cluster field, or embedding). Metrics elsewhere in the workspace still describe the run. Re-run the experiment to regenerate a plottable result.
              </p>
            </div>
          )}

          {!result && !loading && (
            <div className="max-w-lg space-y-3 text-center" role="status">
              {previewPoints && previewBounds && previewPoints.length > 0 && (
                <svg viewBox="0 0 360 240" className="mx-auto h-56 w-full max-w-md rounded-lg border border-border" role="img" aria-label={`Preview of ${previewPoints.length} observations from the selected data, before fitting`} style={{ background: previewTheme.plot }}>
                  {previewPoints.map((point, index) => {
                    const rangeX = previewBounds.x_max - previewBounds.x_min || 1;
                    const rangeY = previewBounds.y_max - previewBounds.y_min || 1;
                    const cx = 16 + ((point.x - previewBounds.x_min) / rangeX) * 328;
                    const cy = 224 - ((point.y - previewBounds.y_min) / rangeY) * 208;
                    return <circle key={index} cx={cx} cy={cy} r={4} fill={previewTheme.classInk[Math.abs(point.label) % previewTheme.classInk.length]} stroke={previewTheme.plot} strokeWidth={0.75} />;
                  })}
                </svg>
              )}
              <p className="text-base font-semibold text-foreground">Data preview — {datasetName}</p>
              <p className="text-sm leading-relaxed text-muted-foreground">
                {family === "classification" ? "Classification" : family === "regression" ? "Regression" : family === "clustering" ? "Clustering" : "Dimensionality reduction"} · {algorithm} · {dataSource === "synthetic" ? `${nSamples} seeded samples${family === "classification" ? `, noise ${noise.toFixed(2)}` : ""}` : dataSource === "upload" ? "mapped CSV rows in this browser" : dataSource === "custom" ? `${customPoints.length} drawn points` : dataSource}. The same seeded rows are fitted when you run — no model is fitted yet, so no boundary, metrics or accuracy is shown.
              </p>
              <p className="text-sm text-muted-foreground">Choose Run locally to fit in this browser. The first local run loads the browser runtime (once — later runs reuse it); if nothing plots, check the status message above the workspace, then try again.</p>
            </div>
          )}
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

        </div>
      </div>
      {whatHappened && (
        <section aria-labelledby="what-happened-title" className="rounded-xl border border-border bg-card p-5 md:p-6">
          <h2 id="what-happened-title" className="text-xl font-semibold text-foreground">What happened?</h2>
          <div className="mt-4 space-y-4 text-[15px] leading-[1.7] text-muted-foreground">
            <div>
              <h3 className="text-sm font-semibold text-foreground">What the model learned</h3>
              <p className="mt-1">{whatHappened.learned}</p>
            </div>
            {whatHappened.struggled && (
              <div>
                <h3 className="text-sm font-semibold text-foreground">Where it struggled</h3>
                <p className="mt-1">{whatHappened.struggled}</p>
              </div>
            )}
            {whatHappened.why && (
              <div>
                <h3 className="text-sm font-semibold text-foreground">Why this might happen</h3>
                <p className="mt-1">{whatHappened.why}</p>
              </div>
            )}
            {whatHappened.next && (
              <div>
                <h3 className="text-sm font-semibold text-foreground">What to try next</h3>
                <p className="mt-1">{whatHappened.next}</p>
                {whatHappened.tryNonlinearModel && (
                  <button type="button" onClick={() => setAlgorithm("decision-tree")} className="mt-3 inline-flex min-h-11 items-center rounded-lg border border-primary/50 bg-card px-4 text-sm font-medium text-foreground transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                    Switch to Decision Tree
                  </button>
                )}
              </div>
            )}
          </div>
        </section>
      )}

      <section aria-labelledby="results-title" className="rounded-xl border border-border bg-card p-5 md:p-6">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 id="results-title" className="text-xl font-semibold text-foreground">Results</h2>
            <p className="mt-1 text-sm text-muted-foreground">Metrics below come from held-out evaluation where available — never from the plotted fitted surface alone.</p>
          </div>
          <div role="tablist" aria-label="Results views" className="flex flex-wrap gap-1 rounded-lg border border-border bg-background p-1">
            {([["overview", "Overview"], ["performance", "Performance"], ["model", "Model details"], ["diagnostics", "Diagnostics"], ["explanation", "Explanation"]] as const).map(([id, label]) => (
              <button key={id} type="button" role="tab" aria-selected={resultsTab === id} onClick={() => setResultsTab(id)} className={`inline-flex min-h-11 items-center rounded-md px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${resultsTab === id ? "bg-accent text-accent-foreground" : "text-muted-foreground hover:text-foreground"}`}>
                {label}
              </button>
            ))}
          </div>
        </div>

        {resultsTab === "overview" && (
          <div className="mt-5 space-y-4">
            {family === "classification" && guestRunRequestMatchesDisplayedResult && localHeldoutMetrics ? (
              <LocalHeldoutMetrics
                result={localHeldoutMetrics}
                classNames={localHeldoutClassNames}
                dataDescription={localHeldoutDataDescription}
                preprocessingNote={localHeldoutPreprocessingNote}
                onSelectSample={(sampleId, expected) => {
                  const plotted = classResultForInspector;
                  if (!plotted || sampleId < 0 || sampleId >= plotted.points.y.length) return;
                  if (plotted.points.y[sampleId] !== expected) return;
                  setTabFromInspector(sampleId);
                }}
              />
            ) : family === "classification" && classMetrics ? (
              <MetricsDashboard metrics={classMetrics} local={classMetricsLocal} datasetName={datasetName} />
            ) : family === "regression" && regMetrics ? (
              <RegressionMetricsDashboard metrics={regMetrics} local={regMetricsLocal} datasetName={datasetName} />
            ) : family === "clustering" && result && isClust(result) ? (
              <dl className="grid gap-3 sm:grid-cols-3">
                {Object.entries(result.metrics as Record<string, unknown>).filter((entry): entry is [string, number] => typeof entry[1] === "number" && Number.isFinite(entry[1])).slice(0, 6).map(([name, value]) => (
                  <div key={name} className="rounded-lg border border-border bg-background px-4 py-3">
                    <dt className="text-sm text-muted-foreground">{name.replaceAll("_", " ")}</dt>
                    <dd className="mt-1 text-xl font-semibold tabular-nums text-foreground">{value.toPrecision(4)}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <p className="text-sm leading-relaxed text-muted-foreground">
                {result
                  ? "No evaluated metrics are loaded for this run yet. Open Performance and choose Metrics to compute held-out evaluation for the displayed configuration."
                  : "Run the model to see results here. The chart above is a data preview until then."}
              </p>
            )}
            <details className="rounded-lg border border-border bg-background px-4 py-3">
              <summary className="cursor-pointer text-sm font-medium text-foreground">How to read these metrics</summary>
              <dl className="mt-3 grid gap-x-6 gap-y-3 text-sm leading-relaxed text-muted-foreground sm:grid-cols-2">
                {family === "classification" && <>
                  <div><dt className="font-medium text-foreground">Accuracy</dt><dd>Share of evaluated examples classified correctly. With uneven class counts it can hide weak results for a smaller class.</dd></div>
                  <div><dt className="font-medium text-foreground">Precision</dt><dd>Of the examples predicted as a class, the share that truly belong to that class. High precision means few false alarms for that class.</dd></div>
                  <div><dt className="font-medium text-foreground">Recall</dt><dd>Of the examples that truly belong to a class, the share the model finds. A high recall means fewer positive cases were missed; it does not say how many predicted positives were wrong.</dd></div>
                  <div><dt className="font-medium text-foreground">F1 score</dt><dd>Harmonic mean of precision and recall. Useful when both false alarms and missed cases matter.</dd></div>
                </>}
                {family === "regression" && <>
                  <div><dt className="font-medium text-foreground">MAE (mean absolute error)</dt><dd>Average absolute difference between predicted and actual values, in target units. Typical error size.</dd></div>
                  <div><dt className="font-medium text-foreground">RMSE (root mean squared error)</dt><dd>Square root of the average squared error. Penalizes large errors more than MAE.</dd></div>
                  <div><dt className="font-medium text-foreground">R²</dt><dd>Share of target variance explained by the model on evaluated data. 1 is perfect; 0 means no better than predicting the mean.</dd></div>
                </>}
                {family === "clustering" && <>
                  <div><dt className="font-medium text-foreground">Silhouette score</dt><dd>How close each point is to its own cluster versus the next-best cluster, from −1 to 1. Higher means better-separated clusters.</dd></div>
                </>}
              </dl>
            </details>
          </div>
        )}

        <h3 className="mt-6 text-base font-semibold text-foreground">Detailed analysis</h3>
        <p className="mt-1 text-sm text-muted-foreground">Computed on request for the displayed run. Results stay tied to the configuration that produced them.</p>
        <div data-results-chips className="mt-3 flex flex-wrap gap-2 [&>button]:inline-flex [&>button]:min-h-11 [&>button]:items-center [&>button]:rounded-lg [&>button]:border [&>button]:border-border [&>button]:bg-card [&>button]:px-3 [&>button]:text-sm [&>button]:font-medium [&>button]:text-foreground [&>button]:transition-colors [&>button]:duration-150 [&>button]:hover:bg-accent [&>button]:focus-visible:outline-none [&>button]:focus-visible:ring-2 [&>button]:focus-visible:ring-ring">
        <button type="button" onClick={() => setActivePanel("recommend")} aria-expanded={activePanel === "recommend"} aria-controls="analysis-inspector" aria-label="Recommend a model for this data">Related algorithms</button>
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
              Feature importance
            </button>
            <button onClick={fetchLocalCalibration} aria-expanded={activePanel === "calibration"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute held-out reliability and calibration diagnostics locally">
              Calibration
            </button>
            <button onClick={fetchLocalFairness} aria-expanded={activePanel === "fairness"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compare held-out classifier metrics for user-selected exploratory feature slices locally">
              Group metrics
            </button>
            {(guestRunConfig.dataset_name !== "uploaded-csv" || hasMappedLocalCsv) &&
              <button onClick={fetchLocalRobustness} aria-expanded={activePanel === "robustness"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Measure classification performance before and after a controlled local distribution shift">
                Distribution shift
              </button>
            }
            <button onClick={fetchLocalCounterfactual} aria-expanded={activePanel === "counterfactual"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Find a single-feature counterfactual for the first misclassified held-out sample locally">
              Counterfactual
            </button>
            <button onClick={fetchLocalMulticlassCounterfactual} aria-expanded={activePanel === "multiclass-counterfactual"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Find a single-feature counterfactual toward the true class for the first misclassified multiclass held-out sample locally">
              Multiclass counterfactual
            </button>
            <button onClick={fetchLocalPartialDependence} aria-expanded={activePanel === "partial-dependence"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute held-out partial dependence and ICE curves locally">
              Partial dependence
            </button>
            <button onClick={fetchLocalMulticlassPartialDependence} aria-expanded={activePanel === "multiclass-partial-dependence"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute per-class held-out partial dependence and ICE curves locally">
              Multiclass partial dependence
            </button>
            <button onClick={fetchLocalImbalance} aria-expanded={activePanel === "imbalance"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Measure prevalence, resampling and threshold effects on held-out precision, recall and cost locally">
              Imbalance analysis
            </button>
            <button onClick={fetchLocalHyperparameterSearch} aria-expanded={activePanel === "hyperparameter-search"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Sweep one hyperparameter on validation and report untouched-test metrics locally">
              Parameter search
            </button>
            <button onClick={fetchLocalHyperparameterGridSearch} aria-expanded={activePanel === "hyperparameter-grid-search"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Sweep a two-parameter grid on validation and report untouched-test metrics locally">
              Grid search
            </button>
            <button onClick={fetchLocalBiasVariance} aria-expanded={activePanel === "bias-variance"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Decompose holdout Brier score into bias, variance, and residual over bootstrap refits locally">
              Bias–variance
            </button>
            <button onClick={fetchLocalAnomaly} aria-expanded={activePanel === "anomaly"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Fit a novelty detector on clean training rows and score planted anomalies on the holdout locally">
              Anomaly detection
            </button>
            <button onClick={fetchLocalActiveLearning} aria-expanded={activePanel === "active-learning"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compare uncertainty sampling against random querying on holdout accuracy locally">
              Active learning
            </button>
            <button onClick={fetchLocalShapley} aria-expanded={activePanel === "shapley"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute exact interventional Shapley attributions for one holdout sample locally">
              SHAP attributions
            </button>
            <button onClick={fetchLocalMulticlassShapley} aria-expanded={activePanel === "multiclass-shapley"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute exact per-class interventional Shapley attributions for one multiclass holdout sample locally">
              Multiclass SHAP attributions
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
              Multiclass SHAP attributions (CSV)
            </button>
            <button onClick={fetchLocalUploadedMulticlassPartialDependence} aria-expanded={activePanel === "uploaded-multiclass-partial-dependence"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute per-class partial dependence and ICE curves for a mapped multiclass CSV target locally">
              Multiclass partial dependence (CSV)
            </button>
            <button onClick={fetchLocalUploadedMulticlassCounterfactual} aria-expanded={activePanel === "uploaded-multiclass-counterfactual"} aria-controls="analysis-inspector" className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Find a single-feature counterfactual toward the true class for the first misclassified mapped multiclass CSV holdout sample locally">
              Multiclass counterfactual (CSV)
            </button>
          </>
        )}

        {family === "classification" && (
          <>
            {!(dataSource === "upload" && localCsvInput) && <>
              <button onClick={fetchCV} aria-expanded={activePanel === "cv"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Cross-validation</button>
              <button onClick={fetchCoef} aria-expanded={activePanel === "coefficients"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Model coefficients</button>
              <button onClick={fetchLC} aria-expanded={activePanel === "learning"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Learning curve</button>
              <LearningModeToggle
              enabled={learningMode}
              onToggle={setLearningMode}
              />
            </>}
            {algorithm === "decision-tree" && !(dataSource === "upload" && localCsvInput) && (
              <button onClick={() => setActivePanel("tree-build")} aria-expanded={activePanel === "tree-build"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Decision tree</button>
            )}
            <button onClick={() => setShowWrongPredictions(true)} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Incorrect predictions</button>
          </>
        )}

        {family === "regression" && (
          <>
          <button onClick={fetchRegCV} aria-expanded={activePanel === "cv"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Cross-validation</button>
            <button onClick={fetchRegLC} aria-expanded={activePanel === "learning"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Learning curve</button>
          </>
        )}

        {family === "clustering" && (
          <button onClick={fetchElbow} aria-expanded={activePanel === "elbow"} aria-controls="analysis-inspector" className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Elbow plot</button>
        )}
      </div>
      {resultsTab !== "overview" && (!activePanel || resultsPanelGroup(activePanel) !== resultsTab) && (
        <p className="mt-4 text-sm text-muted-foreground">Choose a detailed analysis above to populate this view.</p>
      )}
      {activePanel && resultsTab !== "overview" && resultsPanelGroup(activePanel) === resultsTab && (
        <div data-results-inspector className="mt-5">
            <div
              id="analysis-inspector"
              role="region"
              aria-labelledby="analysis-inspector-title"
              tabIndex={-1}
              onClick={(event) => event.stopPropagation()}
              className="w-full rounded-xl border border-border bg-background p-5 mobile-analysis-inspector"
            >
              <div className="max-md:mx-auto max-md:mb-2 max-md:h-1 max-md:w-10 max-md:rounded-full max-md:bg-border md:hidden" aria-hidden="true" />
              <div className="flex items-center justify-between mb-3">
                <span id="analysis-inspector-title" className="text-base font-semibold text-foreground">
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
              {activePanel === "metrics" && guestRunRequestMatchesDisplayedResult && localHeldoutMetrics && (
                <LocalHeldoutMetrics
                  result={localHeldoutMetrics}
                  classNames={localHeldoutClassNames}
                  dataDescription={localHeldoutDataDescription}
                  preprocessingNote={localHeldoutPreprocessingNote}
                  onSelectSample={(sampleId, expected) => {
                    const plotted = classResultForInspector;
                    if (!plotted || sampleId < 0 || sampleId >= plotted.points.y.length) return;
                    if (plotted.points.y[sampleId] !== expected) return;
                    setTabFromInspector(sampleId);
                  }}
                />
              )}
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
        </div>
      )}
      </section>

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
