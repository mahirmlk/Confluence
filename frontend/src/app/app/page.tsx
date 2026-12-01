"use client";

import React, { useCallback, useState, useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useAppStore, ALGORITHMS } from "@/lib/store";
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
import { explainPrediction, type ExplainPredictionResponse } from "@/lib/api/client";
import { ErrorBoundary } from "@/components/canvas/ErrorBoundary";
import { MetricsDashboard } from "@/components/metrics/MetricsDashboard";
import { LocalHeldoutMetrics } from "@/components/metrics/LocalHeldoutMetrics";
import { PermutationImportancePanel, type PermutationScoring } from "@/components/metrics/PermutationImportancePanel";
import { LocalCalibrationPanel } from "@/components/metrics/LocalCalibrationPanel";
import { LocalFairnessPanel } from "@/components/metrics/LocalFairnessPanel";
import { LocalRobustnessPanel } from "@/components/metrics/LocalRobustnessPanel";
import { RegressionMetricsDashboard } from "@/components/metrics/RegressionMetricsDashboard";
import { ClusteringMetricsDashboard, ElbowPlot } from "@/components/metrics/ClusteringMetricsDashboard";
import { CrossValidationView } from "@/components/metrics/CrossValidationView";
import { CoefficientInspector } from "@/components/metrics/CoefficientInspector";
import { LearningCurvePlot } from "@/components/metrics/LearningCurvePlot";
import { DecisionPathView } from "@/components/metrics/DecisionPathView";
import { TaxonomyExplorer } from "@/components/taxonomy/TaxonomyExplorer";
import { ComparisonMode } from "@/components/comparison/ComparisonMode";
import { StreamingViz } from "@/components/streaming/StreamingViz";
import { Scene3D } from "@/components/three/Scene3D";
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
  type CoefficientResponse,
  type LearningCurveResponse,
  type DecisionPathResponse,
  type ModelAutopsyResponse,
  type PermutationImportanceResponse,
} from "@/lib/api/client";
import { useUrlState, ShareButton, ExportButton, ThemeToggle } from "@/components/ui/UrlState";
import { API_URL } from "@/lib/config";
import { LocalMlWorkerClient, type LocalCalibrationResult, type LocalFairnessResult, type LocalRobustnessResult, type LocalRuntimeProvenance, type LocalUploadedClassificationRequest } from "@/lib/compute/local-ml";
import { isLocalFirstCandidate, supportsLocalFirstRun, supportsLocalHeldoutMetrics, supportsLocalPermutationImportance, supportsLocalCalibration, supportsLocalFairness, supportsLocalRobustness } from "@/lib/compute/local-first-routing";
import { describeApiCacheStatus, describeApiResultMode } from "@/lib/visualization/provenance-copy.mjs";
import { GuestRunWorkspace } from "@/components/workspace/GuestRunWorkspace";
import { guestRunRequestMatchesConfig, type GuestRunConfig, type GuestRunSnapshot } from "@/lib/workspace/guest-runs";
import { loadAudienceMode, saveAudienceMode, type AudienceMode } from "@/lib/audience-mode.mjs";

const queryClient = new QueryClient();

type Tab = "explore" | "compare" | "taxonomy" | "stream" | "playground" | "tools" | "help";
type DataSource = "synthetic" | "upload" | "custom" | "inline" | "generator";
type AnalysisPanel = "metrics" | "importance" | "calibration" | "fairness" | "robustness" | "cv" | "coefficients" | "learning" | "decision" | "elbow" | "recommend" | "explain" | "tree-build" | "metric-explain";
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
      request: { hyperparameters: Record<string, unknown>; noise: number; n_samples: number; resolution: number };
      runtime: LocalRuntimeProvenance;
    }
  | {
      mode: "saved-replay";
      observedAt: string;
      createdAt: string;
      runId: string;
      algorithm: string;
      dataset: string;
      request: { hyperparameters: Record<string, unknown>; noise: number; n_samples: number; resolution: number };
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
): ResultProvenance {
  return {
    mode: "local-computation",
    observedAt: new Date().toISOString(),
    algorithm,
    dataset,
    request: { hyperparameters, noise, n_samples: nSamples, resolution },
    runtime,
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
  const [calibrationResult, setCalibrationResult] = useState<LocalCalibrationResult | null>(null);
  const [calibrationProvenance, setCalibrationProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [calibrationBins, setCalibrationBins] = useState(10);
  const [calibrationLoading, setCalibrationLoading] = useState(false);
  const [calibrationError, setCalibrationError] = useState("");
  const [calibrationProgress, setCalibrationProgress] = useState("");
  const [fairnessResult, setFairnessResult] = useState<LocalFairnessResult | null>(null);
  const [fairnessProvenance, setFairnessProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [fairnessFeature, setFairnessFeature] = useState<"feature-1" | "feature-2">("feature-1");
  const [fairnessQuantile, setFairnessQuantile] = useState(0.5);
  const [fairnessLoading, setFairnessLoading] = useState(false);
  const [fairnessError, setFairnessError] = useState("");
  const [fairnessProgress, setFairnessProgress] = useState("");
  const [robustnessResult, setRobustnessResult] = useState<LocalRobustnessResult | null>(null);
  const [robustnessProvenance, setRobustnessProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [robustnessShiftKind, setRobustnessShiftKind] = useState<"covariate" | "label">("covariate");
  const [robustnessFeature, setRobustnessFeature] = useState<"feature-1" | "feature-2">("feature-1");
  const [robustnessShiftValue, setRobustnessShiftValue] = useState(1);
  const [robustnessPositivePrevalence, setRobustnessPositivePrevalence] = useState(0.7);
  const [robustnessLoading, setRobustnessLoading] = useState(false);
  const [robustnessError, setRobustnessError] = useState("");
  const [robustnessProgress, setRobustnessProgress] = useState("");
  const [regMetrics, setRegMetrics] = useState<RegressionMetricsResponse | null>(null);
  const [clustMetrics, setClustMetrics] = useState<{ silhouette?: number; davies_bouldin?: number; inertia?: number; grid_assignment?: string } | null>(null);
  const [cvResult, setCvResult] = useState<CrossValidationResponse | null>(null);
  const [coefResult, setCoefResult] = useState<CoefficientResponse | null>(null);
  const [lcResult, setLcResult] = useState<LearningCurveResponse | null>(null);
  const [dpResult, setDpResult] = useState<DecisionPathResponse | null>(null);
  const [elbowResult, setElbowResult] = useState<{ k_values: number[]; inertias: number[]; silhouettes: number[] } | null>(null);
  const [loading, setLoading] = useState(false);
  const [localLoading, setLocalLoading] = useState(false);
  const [localFirstMode, setLocalFirstMode] = useState(false);
  const [localProgress, setLocalProgress] = useState("");
  const [localError, setLocalError] = useState("");
  const [localProvenance, setLocalProvenance] = useState<LocalRuntimeProvenance | null>(null);
  const [resultProvenance, setResultProvenance] = useState<ResultProvenance | null>(null);
  const localWorkerRef = useRef<LocalMlWorkerClient | null>(null);
  const localRequestRef = useRef<number | null>(null);
  const localMetricsRequestRef = useRef<number | null>(null);
  const localMetricsGenerationRef = useRef(0);
  const permutationRequestRef = useRef<number | null>(null);
  const permutationGenerationRef = useRef(0);
  const calibrationRequestRef = useRef<number | null>(null);
  const calibrationGenerationRef = useRef(0);
  const fairnessRequestRef = useRef<number | null>(null);
  const fairnessGenerationRef = useRef(0);
  const robustnessRequestRef = useRef<number | null>(null);
  const robustnessGenerationRef = useRef(0);
  const resultGenerationRef = useRef(0);
  const [show3D, setShow3D] = useState(false);
  const [dataSource, setDataSource] = useState<DataSource>("synthetic");
  const [localCsvInput, setLocalCsvInput] = useState<LocalCsvRunInput | null>(null);
  const previewConfigKey = JSON.stringify([
    family, algorithm, hyperparameters, datasetName, noise, nSamples, resolution,
    dataSource, uploadedDatasetId, customDatasetId,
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
  const [activePanel, setActivePanel] = useState<AnalysisPanel | null>(null);
  const [customPoints, setCustomPoints] = useState<CustomPoint[]>([]);
  const [showPointEditor, setShowPointEditor] = useState(false);
  const [explainResult, setExplainResult] = useState<ExplainPredictionResponse | null>(null);
  const [learningMode, setLearningMode] = useState(false);
  const [metricExplainTarget, setMetricExplainTarget] = useState<{ name: string; value: number } | null>(null);
  const [showWrongPredictions, setShowWrongPredictions] = useState(false);
  const [showMore, setShowMore] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasContainerRef = useRef<HTMLDivElement>(null);
  const [canvasViewport, setCanvasViewport] = useState({ width: 0, height: 0 });
  const { width: winW, height: winH } = useWindowSize();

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
      localWorkerRef.current?.cancel(localRequestRef.current);
      localRequestRef.current = null;
      setLocalLoading(false);
      setLocalProgress("Local preview superseded by a server-backed run.");
    }
    const generation = ++resultGenerationRef.current;
    setLoading(true);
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
          const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
          const run = workerClient.runUploadedClassification({
            operation: "uploaded-classification", algorithm: algorithm as LocalUploadedClassificationRequest["algorithm"],
            hyperparameters: Object.fromEntries(Object.entries(hyperparameters).filter((entry): entry is [string, number] => typeof entry[1] === "number")),
            X: localCsvInput.X, y: localCsvInput.y, class_names: localCsvInput.classNames, resolution: Math.max(20, Math.min(120, resolution)),
          }, (message) => setLocalProgress(message));
          const next = await run.promise;
          if (generation === resultGenerationRef.current) {
            setResult(next.result);
            setLocalProvenance(next.provenance);
            setResultProvenance(makeLocalResultProvenance(algorithm, hyperparameters, 0, localCsvInput.X.length, Math.max(20, Math.min(120, resolution)), next.provenance, `${localCsvInput.fileName} · ${localCsvInput.featureNames.join(" + ")} → ${localCsvInput.targetName} · SHA-256 ${localCsvInput.sha256.slice(0, 12)}`));
            setLocalProgress(`Local run used ${localCsvInput.X.length} complete rows; ${localCsvInput.excludedRows} incomplete rows were excluded.`);
            setLocalError("");
          }
          return;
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
      console.error(err);
      if (dataSource === "upload" && localCsvInput) setLocalError(err instanceof Error ? err.message : "The local CSV run failed.");
    }
    finally {
      if (generation === resultGenerationRef.current) setLoading(false);
    }
  }, [family, algorithm, datasetName, hyperparameters, noise, nSamples, dataSource, uploadedDatasetId, customDatasetId, localCsvInput, resolution]);

  const runLocalPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.run({
        algorithm: "logistic-regression",
        dataset_name: "blobs",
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
  }, [hyperparameters.C, noise, nSamples, resolution]);

  const runLocalRegressionPreview = useCallback(async () => {
    if (family !== "regression" || !["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"].includes(algorithm) || datasetName !== "sine" || dataSource !== "synthetic" || uploadedDatasetId || customDatasetId) return;
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local regression worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.runRegression({
        operation: "regression",
        algorithm: algorithm as "linear-regression" | "ridge" | "lasso" | "elastic-net" | "svr-linear" | "svr-rbf" | "svr-poly" | "decision-tree-regressor",
        dataset_name: "sine",
        hyperparameters: ["ridge", "lasso"].includes(algorithm) ? { alpha: hyperparameters.alpha ?? 1 } : algorithm === "elastic-net" ? { alpha: hyperparameters.alpha ?? 1, l1_ratio: hyperparameters.l1_ratio ?? 0.5 } : ["svr-linear", "svr-rbf"].includes(algorithm) ? { C: hyperparameters.C ?? 1 } : algorithm === "svr-poly" ? { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 } : algorithm === "decision-tree-regressor" ? { max_depth: hyperparameters.max_depth ?? 5 } : {},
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
        setResultProvenance(makeLocalResultProvenance(algorithm, ["ridge", "lasso"].includes(algorithm) ? { alpha: hyperparameters.alpha ?? 1 } : algorithm === "elastic-net" ? { alpha: hyperparameters.alpha ?? 1, l1_ratio: hyperparameters.l1_ratio ?? 0.5 } : ["svr-linear", "svr-rbf"].includes(algorithm) ? { C: hyperparameters.C ?? 1 } : algorithm === "svr-poly" ? { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 } : algorithm === "decision-tree-regressor" ? { max_depth: hyperparameters.max_depth ?? 5 } : {}, noise, nSamples, resolution, output.provenance, "synthetic sine"));
        setLocalProgress(`Local ${algorithm === "decision-tree-regressor" ? "Decision Tree Regressor" : algorithm === "svr-linear" ? "Linear SVR" : algorithm === "svr-rbf" ? "RBF SVR" : algorithm === "svr-poly" ? "Polynomial SVR" : algorithm} preview completed.`);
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
  }, [family, algorithm, hyperparameters.alpha, hyperparameters.l1_ratio, hyperparameters.C, hyperparameters.degree, hyperparameters.max_depth, datasetName, dataSource, uploadedDatasetId, customDatasetId, noise, nSamples, resolution]);

  const runLocalKMeansPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local K-Means worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.run({
        algorithm: "kmeans",
        dataset_name: "blobs",
        hyperparameters: { n_clusters: hyperparameters.n_clusters ?? 3 },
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
        setResultProvenance(makeLocalResultProvenance("kmeans", { n_clusters: hyperparameters.n_clusters ?? 3 }, noise, nSamples, resolution, output.provenance));
        setLocalProgress("Local K-Means preview completed.");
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
  }, [hyperparameters.n_clusters, noise, nSamples, resolution]);

  const runLocalGaussianNBPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local Gaussian Naive Bayes worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.run({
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
  }, [hyperparameters.var_smoothing, noise, nSamples, resolution]);

  const runLocalKNNPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local KNN worker...");
    const generation = ++resultGenerationRef.current;
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.run({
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
  }, [hyperparameters.n_neighbors, noise, nSamples, resolution]);

  const runLocalDecisionTreePreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local decision-tree worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.run({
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
  }, [hyperparameters.max_depth, noise, nSamples, resolution]);

  const runLocalRandomForestPreview = useCallback(async () => {
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalLoading(true);
    setLoading(false);
    setLocalProgress("Starting local Random Forest worker…");
    const generation = ++resultGenerationRef.current;
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.run({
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
  }, [hyperparameters.n_estimators, noise, nSamples, resolution]);

  const cancelLocalPreview = useCallback(() => {
    if (localRequestRef.current !== null) {
      resultGenerationRef.current++;
      localWorkerRef.current?.cancel(localRequestRef.current);
      localRequestRef.current = null;
    }
    setLocalLoading(false);
    setLocalProgress("Local run canceled.");
  }, []);

  const runLocalForCurrentConfig = useCallback(() => {
    if (family === "regression") {
      void runLocalRegressionPreview();
    } else if (family === "clustering" && algorithm === "kmeans") {
      void runLocalKMeansPreview();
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
  }, [family, algorithm, runLocalRegressionPreview, runLocalKMeansPreview, runLocalGaussianNBPreview, runLocalDecisionTreePreview, runLocalKNNPreview, runLocalRandomForestPreview, runLocalPreview]);

  const startLocalFirstRun = useCallback(() => {
    if (!localFirstMode) {
      skipNextAutoRunRef.current = true;
      setLocalFirstMode(true);
    }
    runLocalForCurrentConfig();
  }, [localFirstMode, runLocalForCurrentConfig]);

  const startServerRun = useCallback(() => {
    if (localFirstMode) {
      skipNextAutoRunRef.current = true;
      setLocalFirstMode(false);
    }
    void fetchPrediction();
  }, [fetchPrediction, localFirstMode]);

  useLayoutEffect(() => {
    if (previousPreviewConfigKeyRef.current === previewConfigKey) return;
    previousPreviewConfigKeyRef.current = previewConfigKey;
    if (replayAutoFetchKeyRef.current === previewConfigKey) return;
    replayAutoFetchKeyRef.current = null;
    resultGenerationRef.current++;
    setResult(null);
    setClassMetrics(null);
    setRegMetrics(null);
    setClustMetrics(null);
    setLocalHeldoutMetrics(null);
    setLocalMetricsError("");
    setLocalMetricsProgress("");
    localMetricsGenerationRef.current++;
    if (localMetricsRequestRef.current !== null) {
      localWorkerRef.current?.cancel(localMetricsRequestRef.current);
      localMetricsRequestRef.current = null;
      setLocalMetricsLoading(false);
    }
    setPermutationImportance(null);
    setPermutationProvenance(null);
    setPermutationError("");
    setPermutationProgress("");
    permutationGenerationRef.current++;
    if (permutationRequestRef.current !== null) {
      localWorkerRef.current?.cancel(permutationRequestRef.current);
      permutationRequestRef.current = null;
      setPermutationLoading(false);
    }
    setCalibrationResult(null);
    setCalibrationProvenance(null);
    setCalibrationError("");
    setCalibrationProgress("");
    calibrationGenerationRef.current++;
    if (calibrationRequestRef.current !== null) {
      localWorkerRef.current?.cancel(calibrationRequestRef.current);
      calibrationRequestRef.current = null;
      setCalibrationLoading(false);
    }
    setFairnessResult(null);
    setFairnessProvenance(null);
    setFairnessError("");
    setFairnessProgress("");
    fairnessGenerationRef.current++;
    if (fairnessRequestRef.current !== null) {
      localWorkerRef.current?.cancel(fairnessRequestRef.current);
      fairnessRequestRef.current = null;
      setFairnessLoading(false);
    }
    setRobustnessResult(null);
    setRobustnessProvenance(null);
    setRobustnessError("");
    setRobustnessProgress("");
    robustnessGenerationRef.current++;
    if (robustnessRequestRef.current !== null) {
      localWorkerRef.current?.cancel(robustnessRequestRef.current);
      robustnessRequestRef.current = null;
      setRobustnessLoading(false);
    }
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalError("");
    setLoading(false);
    if (localRequestRef.current !== null) {
      localWorkerRef.current?.cancel(localRequestRef.current);
      localRequestRef.current = null;
      setLocalLoading(false);
      setLocalProgress("Local preview superseded by updated settings.");
    } else {
      setLocalProgress("");
    }
  }, [previewConfigKey]);

  useEffect(() => () => localWorkerRef.current?.dispose(), []);

  const fetchClassMetrics = useCallback(async () => {
    try {
      const data = await getClassificationMetrics({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples });
      setClassMetrics(data);
      setActivePanel("metrics");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

  const fetchRegMetrics = useCallback(async () => {
    try {
      const data = await getRegressionMetrics({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples });
      setRegMetrics(data);
      setActivePanel("metrics");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

  const fetchClustMetrics = useCallback(async () => {
    if (result && "metrics" in result) {
      setClustMetrics((result as ClusteringResponse).metrics);
      setActivePanel("metrics");
    }
  }, [result]);

  const fetchCV = useCallback(async () => {
    try {
      const data = await getCrossValidation({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples });
      setCvResult(data);
      setActivePanel("cv");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

  const fetchCoef = useCallback(async () => {
    try {
      const data = await getCoefficients({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples });
      setCoefResult(data);
      setActivePanel("coefficients");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

  const fetchLC = useCallback(async () => {
    try {
      const data = await getLearningCurve({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples });
      setLcResult(data);
      setActivePanel("learning");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

  const fetchRegLC = useCallback(async () => {
    try {
      const data = await getRegressionLearningCurve({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples });
      setLcResult(data);
      setActivePanel("learning");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

  const fetchRegCV = useCallback(async () => {
    try {
      const data = await getRegressionCrossValidation({ algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples });
      setCvResult(data);
      setActivePanel("cv");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

  const fetchElbow = useCallback(async () => {
    try {
      const res = await fetch(`${API_URL}/api/clustering/elbow`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ algorithm: "kmeans", dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples }),
      });
      const data = await res.json();
      setElbowResult(data);
      setActivePanel("elbow");
    } catch (err) { console.error(err); }
  }, [datasetName, hyperparameters, noise, nSamples]);

  const fetchDecisionPath = useCallback(async (point: number[]) => {
    try {
      const data = await getDecisionPath({ algorithm, dataset_name: datasetName, hyperparameters, point, noise, n_samples: nSamples });
      setDpResult(data);
      setActivePanel("decision");
    } catch (err) { console.error(err); }
  }, [algorithm, datasetName, hyperparameters, noise, nSamples]);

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
  }, [fetchPrediction, previewConfigKey, localFirstEligible, localFirstMode, runLocalForCurrentConfig]);

  const isClass = (r: unknown): r is PredictionResponse => r !== null && "contour_lines" in (r as Record<string, unknown>);
  const isReg = (r: unknown): r is RegressionResponse => r !== null && "uncertainty_grid" in (r as Record<string, unknown>);
  const isClust = (r: unknown): r is ClusteringResponse => r !== null && "label_grid" in (r as Record<string, unknown>);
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
    const nextKey = JSON.stringify([
      config.family, config.algorithm, config.hyperparameters, config.dataset_name,
      config.noise, config.n_samples, config.resolution, "synthetic", null, null,
    ]);
    const changed = nextKey !== previewConfigKey;
    replayAutoFetchKeyRef.current = changed ? nextKey : null;
    resultGenerationRef.current++;
    if (localRequestRef.current !== null) {
      localWorkerRef.current?.cancel(localRequestRef.current);
      localRequestRef.current = null;
      setLocalLoading(false);
    }
    setDataSource("synthetic");
    useAppStore.setState({
      family: config.family,
      algorithm: config.algorithm,
      hyperparameters: config.hyperparameters,
      datasetName: config.dataset_name,
      noise: config.noise,
      nSamples: config.n_samples,
      resolution: config.resolution,
      uploadedDatasetId: null,
      customDatasetId: null,
    });
    setLoading(false);
    setResult({ ...run.result, viz_metadata: run.result.viz_metadata ?? undefined });
    setLocalError("");
    setLocalProvenance(run.provenance);
    setResultProvenance({
      mode: "saved-replay",
      observedAt: new Date().toISOString(),
      createdAt: run.created_at,
      runId: run.id,
      algorithm: run.config.algorithm,
      dataset: run.config.dataset_name,
      request: {
        hyperparameters: run.config.hyperparameters,
        noise: run.config.noise,
        n_samples: run.config.n_samples,
        resolution: run.config.resolution,
      },
      runtime: run.provenance,
    });
    setLocalProgress("Replayed the saved local result. Metrics were not recomputed.");
  };

  const restoreGuestConfig = (config: GuestRunConfig) => {
    const nextKey = JSON.stringify([
      config.family, config.algorithm, config.hyperparameters, config.dataset_name,
      config.noise, config.n_samples, config.resolution, "synthetic", null, null,
    ]);
    replayAutoFetchKeyRef.current = nextKey;
    resultGenerationRef.current++;
    if (localRequestRef.current !== null) {
      localWorkerRef.current?.cancel(localRequestRef.current);
      localRequestRef.current = null;
    }
    setLocalLoading(false);
    setDataSource("synthetic");
    useAppStore.setState({
      family: config.family,
      algorithm: config.algorithm,
      hyperparameters: config.hyperparameters,
      datasetName: config.dataset_name,
      noise: config.noise,
      nSamples: config.n_samples,
      resolution: config.resolution,
      uploadedDatasetId: null,
      customDatasetId: null,
    });
    setLoading(false);
    setResult(null);
    setLocalError("");
    setLocalProvenance(null);
    setResultProvenance(null);
    setLocalProgress("Draft settings restored. Run the local preview to compute a new result.");
  };

  const guestRunConfig: GuestRunConfig | null = useMemo(() => family === "regression"
    ? datasetName === "sine" && dataSource === "synthetic" && !uploadedDatasetId && !customDatasetId
      && ["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"].includes(algorithm)
      ? {
          family: "regression",
          algorithm: algorithm as Extract<GuestRunConfig, { family: "regression" }>["algorithm"],
          dataset_name: "sine",
          hyperparameters: ["ridge", "lasso"].includes(algorithm) ? { alpha: hyperparameters.alpha ?? 1 }
            : algorithm === "elastic-net" ? { alpha: hyperparameters.alpha ?? 1, l1_ratio: hyperparameters.l1_ratio ?? 0.5 }
              : ["svr-linear", "svr-rbf"].includes(algorithm) ? { C: hyperparameters.C ?? 1 }
                : algorithm === "svr-poly" ? { C: hyperparameters.C ?? 1, degree: hyperparameters.degree ?? 3 }
                  : algorithm === "decision-tree-regressor" ? { max_depth: hyperparameters.max_depth ?? 5 } : {},
          noise, n_samples: nSamples, resolution, seed: 42,
        }
      : null
    : datasetName === "blobs" && dataSource === "synthetic" && !uploadedDatasetId && !customDatasetId
      && ["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest"].includes(algorithm)
      ? {
          family: "classification",
          algorithm: algorithm as Extract<GuestRunConfig, { family: "classification" }>["algorithm"],
          dataset_name: "blobs",
          hyperparameters: algorithm === "gaussian-nb" ? { var_smoothing: hyperparameters.var_smoothing ?? 1e-9 }
            : algorithm === "decision-tree" ? { max_depth: hyperparameters.max_depth ?? 5 }
              : algorithm === "knn" ? { n_neighbors: hyperparameters.n_neighbors ?? 5 }
                : algorithm === "random-forest" ? { n_estimators: hyperparameters.n_estimators ?? 100 }
                  : { C: hyperparameters.C ?? 1 },
          noise, n_samples: nSamples, resolution, seed: 42,
        }
      : null, [family, algorithm, hyperparameters, datasetName, noise, nSamples, resolution, dataSource, uploadedDatasetId, customDatasetId]);

  const guestRunRequestMatchesDisplayedResult = resultProvenance?.mode === "local-computation"
    && guestRunRequestMatchesConfig(guestRunConfig, resultProvenance);

  const fetchLocalHeldoutMetrics = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (!supportsLocalHeldoutMetrics(localFirstSelection)) {
      const trainRows = Math.floor(guestRunConfig.n_samples * 0.75);
      setLocalMetricsError(`This configuration exceeds the local held-out evaluation limits. For KNN, use fewer than ${trainRows} neighbors for the 75/25 split; otherwise reduce the sample or grid workload.`);
      setActivePanel("metrics");
      return;
    }

    const generation = ++localMetricsGenerationRef.current;
    setLocalHeldoutMetrics(null);
    setClassMetrics(null);
    setLocalMetricsError("");
    setLocalMetricsProgress("Starting local held-out evaluation…");
    setLocalMetricsLoading(true);
    setActivePanel("metrics");
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.runAutopsy({
        operation: "autopsy",
        algorithm: guestRunConfig.algorithm,
        dataset_name: "blobs",
        hyperparameters: guestRunConfig.hyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        test_fraction: 0.25,
        random_state: 42,
        max_cases: 1,
        neighbor_count: 1,
      }, (message) => {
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
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection]);

  const fetchLocalPermutationImportance = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (!supportsLocalPermutationImportance(localFirstSelection)) {
      const message = guestRunConfig.n_samples < 12
        ? "Local permutation importance needs at least 12 samples for its stratified held-out split. Increase the sample count and rerun locally."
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
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.runPermutationImportance({
        operation: "permutation",
        algorithm: guestRunConfig.algorithm,
        dataset_name: "blobs",
        hyperparameters: guestRunConfig.hyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        scoring: permutationScoring,
        n_repeats: permutationRepeats,
        random_state: 42,
      }, (message) => {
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
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, permutationScoring, permutationRepeats]);

  const cancelLocalPermutationImportance = useCallback(() => {
    permutationGenerationRef.current++;
    if (permutationRequestRef.current !== null) localWorkerRef.current?.cancel(permutationRequestRef.current);
    permutationRequestRef.current = null;
    setPermutationLoading(false);
    setPermutationProgress("Local permutation importance canceled.");
  }, []);

  const fetchLocalCalibration = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (!supportsLocalCalibration(localFirstSelection)) {
      const message = guestRunConfig.n_samples < 12
        ? "Local calibration diagnostics need at least 12 samples for a stratified held-out split. Increase the sample count and rerun locally."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local calibration limits.";
      setCalibrationError(message);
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
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.runCalibration({
        operation: "calibration",
        algorithm: guestRunConfig.algorithm,
        dataset_name: "blobs",
        hyperparameters: guestRunConfig.hyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        n_bins: calibrationBins,
        random_state: 42,
      }, (message) => {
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
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, calibrationBins]);

  const cancelLocalCalibration = useCallback(() => {
    calibrationGenerationRef.current++;
    if (calibrationRequestRef.current !== null) localWorkerRef.current?.cancel(calibrationRequestRef.current);
    calibrationRequestRef.current = null;
    setCalibrationLoading(false);
    setCalibrationProgress("Local calibration diagnostics canceled.");
  }, []);

  const fetchLocalFairness = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (!supportsLocalFairness(localFirstSelection)) {
      const message = guestRunConfig.n_samples < 40
        ? "Exploratory subgroup diagnostics need at least 40 generated samples. Increase the sample count and rerun locally."
        : guestRunConfig.algorithm === "knn"
          ? `KNN needs fewer than ${Math.floor(guestRunConfig.n_samples * 0.75)} neighbors for this held-out training split.`
          : "This configuration exceeds the supported local subgroup limits.";
      setFairnessError(message);
      setActivePanel("fairness");
      return;
    }

    const generation = ++fairnessGenerationRef.current;
    setFairnessResult(null);
    setFairnessProvenance(null);
    setFairnessError("");
    setFairnessProgress("Starting local subgroup evaluation…");
    setFairnessLoading(true);
    setActivePanel("fairness");
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.runFairness({
        operation: "fairness",
        algorithm: guestRunConfig.algorithm,
        dataset_name: "blobs",
        hyperparameters: guestRunConfig.hyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        group_feature: fairnessFeature,
        group_quantile: fairnessQuantile,
        random_state: 42,
      }, (message) => {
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
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, fairnessFeature, fairnessQuantile]);

  const cancelLocalFairness = useCallback(() => {
    fairnessGenerationRef.current++;
    if (fairnessRequestRef.current !== null) localWorkerRef.current?.cancel(fairnessRequestRef.current);
    fairnessRequestRef.current = null;
    setFairnessLoading(false);
    setFairnessProgress("Local subgroup diagnostics canceled.");
  }, []);

  const fetchLocalRobustness = useCallback(async () => {
    if (!guestRunRequestMatchesDisplayedResult || !guestRunConfig || guestRunConfig.family !== "classification") return;
    if (!supportsLocalRobustness(localFirstSelection)) {
      setRobustnessError(guestRunConfig.n_samples < 40
        ? "Robustness diagnostics need at least 40 generated samples. Increase the sample count and rerun locally."
        : "This classifier configuration exceeds the supported local robustness limits.");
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
    let requestId: number | null = null;
    try {
      const workerClient = localWorkerRef.current ?? (localWorkerRef.current = new LocalMlWorkerClient());
      const run = workerClient.runRobustness({
        operation: "robustness",
        algorithm: guestRunConfig.algorithm,
        dataset_name: "blobs",
        hyperparameters: guestRunConfig.hyperparameters,
        noise: guestRunConfig.noise,
        n_samples: guestRunConfig.n_samples,
        shift_kind: robustnessShiftKind,
        shift_feature: robustnessFeature,
        shift_value: robustnessShiftValue,
        positive_prevalence: robustnessPositivePrevalence,
        random_state: 42,
      }, (message) => {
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
  }, [guestRunConfig, guestRunRequestMatchesDisplayedResult, localFirstSelection, robustnessShiftKind, robustnessFeature, robustnessShiftValue, robustnessPositivePrevalence]);

  const cancelLocalRobustness = useCallback(() => {
    robustnessGenerationRef.current++;
    if (robustnessRequestRef.current !== null) localWorkerRef.current?.cancel(robustnessRequestRef.current);
    robustnessRequestRef.current = null;
    setRobustnessLoading(false);
    setRobustnessProgress("Local robustness analysis canceled.");
  }, []);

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

  const handleUploadedDatasetReady = (dataset: LocalCsvRunInput | { source: "legacy-api"; datasetId: string; fileName: string }) => {
    if (dataset.source === "legacy-api") {
      setLocalCsvInput(null);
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
      try {
        const res = await explainPrediction({
          algorithm,
          dataset_name: datasetName,
          hyperparameters,
          point: [dataX, dataY],
          noise,
          n_samples: nSamples,
        });
        setExplainResult(res);
        setActivePanel("explain");
      } catch (err) { console.error(err); }
    } else if (showPointEditor) {
      fetchDecisionPath([dataX, dataY]);
    }
  };

  const showMetricsBtn = family === "classification" || family === "regression" || family === "clustering";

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
          <p className="mt-1 text-xs leading-5">Try it: predict one change, run the current setup, then change one setting and run again. Compare the same visible output before drawing a conclusion.</p>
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
                <div><dt className="text-muted-foreground">Data selection</dt><dd>{dataSource} · {datasetName}{uploadedDatasetId ? ` · ${uploadedDatasetId}` : customDatasetId ? ` · ${customDatasetId}` : ""}</dd></div>
                <div><dt className="text-muted-foreground">Rows / grid resolution</dt><dd>{nSamples} · {resolution} × {resolution}</dd></div>
                <div><dt className="text-muted-foreground">Hyperparameters</dt><dd className="break-all font-mono">{JSON.stringify(hyperparameters)}</dd></div>
              </dl>
            </div>
            <div className="w-full min-w-0 lg:w-[min(48%,34rem)]">
              <h2 className="text-xs font-semibold">Current response values</h2>
              <pre className="mt-1 max-h-40 overflow-auto rounded border border-border bg-background p-2 text-[10px] leading-4">{JSON.stringify(researchOutput, null, 2)}</pre>
              <p className="mt-1 break-words text-[10px] text-muted-foreground">
                {localProvenance
                  ? `Runtime provenance: Pyodide ${localProvenance.pyodide_version}, Python ${localProvenance.python_version}, scikit-learn ${localProvenance.scikit_learn_version}, NumPy ${localProvenance.numpy_version}, seed ${localProvenance.seed}, core SHA-256 ${localProvenance.ml_core_sha256}.`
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
                if (ds !== "upload") setLocalCsvInput(null);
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

        <button onClick={localLoading ? cancelLocalPreview : localFirstEligible ? startLocalFirstRun : startServerRun} disabled={loading} className="px-2.5 md:px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-[10px] md:text-xs font-medium hover:bg-primary/90 disabled:opacity-50 transition-colors">
          {loading ? "Computing..." : localLoading ? "Cancel local run" : localCsvInput || localFirstEligible ? "Run locally" : localFirstMode || localFirstCandidate ? "Run with server" : "Run"}
        </button>
        {localFirstCandidate && <button type="button" onClick={startServerRun} disabled={loading || localLoading} className="px-2.5 md:px-3 py-1.5 rounded-md border border-border text-foreground text-[10px] md:text-xs font-medium hover:bg-accent disabled:opacity-50" aria-label="Use the existing server-backed run for this configuration">Use server</button>}
        {localFirstCandidate && <span className="max-w-xl text-[10px] text-muted-foreground">{localFirstEligible ? "This bounded preset runs in a browser worker. Its first run may download pinned Pyodide and the shared Python package. After choosing Run locally, setting changes in this view stay on-device; the existing server path remains available by choice." : "The local worker's current limits are exceeded. Reduce samples, grid size, or work parameters; the existing server path is available by explicit choice."}</span>}

        {!localFirstEligible && family === "regression" && ["linear-regression", "ridge", "lasso", "elastic-net", "svr-linear", "svr-rbf", "svr-poly", "decision-tree-regressor"].includes(algorithm) && dataSource === "synthetic" && datasetName === "sine" && !uploadedDatasetId && !customDatasetId && nSamples <= 1000 && resolution <= 120 && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalRegressionPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local regression preview" : `Run ${algorithm === "decision-tree-regressor" ? "Decision Tree Regressor" : algorithm === "svr-linear" ? "Linear SVR" : algorithm === "svr-rbf" ? "RBF SVR" : algorithm === "svr-poly" ? "Polynomial SVR" : algorithm} locally with Pyodide`}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">Seeded sine-cosine data; linear regression fits a plane, Ridge uses L2 regularization, Lasso encourages sparse coefficients with L1 regularization, ElasticNet mixes L1/L2 penalties, SVR fits an epsilon-insensitive tube (epsilon fixed at 0.1) with the selected kernel, and a decision tree partitions feature space into constant predictions. SVR also has a local prediction-work cap. Local preview caps samples at 1,000 and grid resolution at 120.</span>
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

        {!localFirstEligible && family === "clustering" && algorithm === "kmeans" && dataSource === "synthetic" && datasetName === "blobs" && !uploadedDatasetId && !customDatasetId && (
          <>
            <button onClick={localLoading ? cancelLocalPreview : runLocalKMeansPreview} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label={localLoading ? "Cancel local K-Means preview" : "Run K-Means locally with Pyodide"}>
              {localLoading ? "Cancel local" : "Run locally · preview"}
            </button>
            <span className="text-[10px] text-muted-foreground">Local K-Means uses generated blobs; first run downloads pinned Python runtime files from jsDelivr.</span>
          </>
        )}

        {showMetricsBtn && (
          <button
            onClick={() => {
              if (family === "classification" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification") fetchLocalHeldoutMetrics();
              else if (family === "classification") fetchClassMetrics();
              else if (family === "regression") fetchRegMetrics();
              else fetchClustMetrics();
            }}
            className="px-2.5 md:px-3 py-1.5 rounded-md border border-border text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors"
          >
            Metrics
          </button>
        )}

        {family === "classification" && guestRunRequestMatchesDisplayedResult && guestRunConfig?.family === "classification" && (
          <>
            <button onClick={fetchLocalPermutationImportance} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute held-out permutation importance locally">
              Importance
            </button>
            <button onClick={fetchLocalCalibration} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compute held-out reliability and calibration diagnostics locally">
              Reliability
            </button>
            <button onClick={fetchLocalFairness} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Compare held-out classifier metrics for user-selected exploratory feature slices locally">
              Groups
            </button>
            <button onClick={fetchLocalRobustness} className="px-2.5 md:px-3 py-1.5 rounded-md border border-primary/50 text-foreground text-[10px] md:text-xs font-medium hover:bg-accent transition-colors" aria-label="Measure classification performance before and after a synthetic distribution shift locally">
              Shift
            </button>
          </>
        )}

        {family === "classification" && (
          <>
            <button onClick={fetchCV} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">CV</button>
            <button onClick={fetchCoef} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Coef</button>
            <button onClick={fetchLC} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">LC</button>
            <LearningModeToggle
              enabled={learningMode}
              onToggle={setLearningMode}
            />
            {algorithm === "decision-tree" && (
              <button onClick={() => setActivePanel("tree-build")} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Tree</button>
            )}
            <button onClick={() => setShowWrongPredictions(true)} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Wrong</button>
          </>
        )}

        {family === "regression" && (
          <>
            <button onClick={fetchRegCV} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">CV</button>
            <button onClick={fetchRegLC} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">LC</button>
          </>
        )}

        {family === "clustering" && (
          <button onClick={fetchElbow} className="px-1.5 md:px-2 py-1.5 rounded-md border border-border text-foreground text-[9px] md:text-[10px] font-medium hover:bg-accent transition-colors hidden sm:inline-flex">Elbow</button>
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
            metrics={(classMetrics ?? regMetrics ?? undefined) as Record<string, unknown> | undefined}
            config={{ algorithm, hyperparameters, datasetName }}
          />
        </div>
      </div>

      {(localLoading || localProgress || localError || localProvenance) && (
        <div className="px-3 py-2 border-b border-border bg-muted/40 text-xs" role="status" aria-live="polite" aria-busy={localLoading}>
          {localLoading && <p>{localProgress}</p>}
          {localError && <><p className="text-destructive">Local preview failed: {localError} Retry the local run or choose Use server for this configuration.</p><button onClick={runLocalForCurrentConfig} className="mt-1 rounded border border-border px-2 py-1 hover:bg-accent">Retry local preview</button></>}
          {localProvenance && <p>Local computation completed. See result provenance below.</p>}
          {!localLoading && !localError && !localProvenance && localProgress && <p>{localProgress}</p>}
        </div>
      )}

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
              <p><span className="font-medium text-foreground">Mode:</span> live local computation · <span className="font-medium text-foreground">Source:</span> Pyodide Web Worker</p>
              <p>Algorithm: {resultProvenance.algorithm} · Dataset: {resultProvenance.dataset}</p>
              <p>Request: {JSON.stringify(resultProvenance.request)}</p>
              <p>Observed by this browser: <time dateTime={resultProvenance.observedAt}>{new Date(resultProvenance.observedAt).toLocaleString()}</time> (client completion time)</p>
              <p>Pyodide {resultProvenance.runtime.pyodide_version} · Python {resultProvenance.runtime.python_version} · scikit-learn {resultProvenance.runtime.scikit_learn_version} · scikit-image {resultProvenance.runtime.scikit_image_version} · NumPy {resultProvenance.runtime.numpy_version} · seed {resultProvenance.runtime.seed} · ml-core SHA-256 {resultProvenance.runtime.ml_core_sha256}</p>
              <p>This is worker-reported provenance for the displayed local result. It does not include a saved-run ID or server timestamp.</p>
            </div>
          ) : (
            <div className="mt-1 space-y-1 text-muted-foreground">
              <p><span className="font-medium text-foreground">Mode:</span> saved local replay · computation was not rerun</p>
              <p>Run ID: {resultProvenance.runId} · Algorithm: {resultProvenance.algorithm} · Dataset: {resultProvenance.dataset}</p>
              <p>Saved at: <time dateTime={resultProvenance.createdAt}>{new Date(resultProvenance.createdAt).toLocaleString()}</time> · Replayed by this browser at: <time dateTime={resultProvenance.observedAt}>{new Date(resultProvenance.observedAt).toLocaleString()}</time></p>
              <p>Request: {JSON.stringify(resultProvenance.request)}</p>
              <p>Worker: {resultProvenance.runtime.engine} · Pyodide {resultProvenance.runtime.pyodide_version} · Python {resultProvenance.runtime.python_version} · scikit-learn {resultProvenance.runtime.scikit_learn_version} · scikit-image {resultProvenance.runtime.scikit_image_version ?? "not loaded"} · NumPy {resultProvenance.runtime.numpy_version} · seed {resultProvenance.runtime.seed} · ml-core SHA-256 {resultProvenance.runtime.ml_core_sha256}</p>
            </div>
          )}
        </section>
      )}
      <GuestRunWorkspace
        result={isClass(result) || isReg(result) ? result : null}
        config={guestRunConfig}
        provenance={guestRunRequestMatchesDisplayedResult ? localProvenance : null}
        onReplay={replayGuestRun}
        onRestoreConfig={restoreGuestConfig}
      />

      {/* Mobile-only overflow actions — same callbacks as desktop hidden buttons */}
      {showMore && (
        <div className="sm:hidden flex flex-wrap gap-1.5 px-2 pb-2 border-b border-border bg-card/50">
          {family === "classification" && (
            <>
              <button onClick={() => { fetchCV(); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Cross-Val</button>
              <button onClick={() => { fetchCoef(); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Coefficients</button>
              <button onClick={() => { fetchLC(); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Learn Curve</button>
              {algorithm === "decision-tree" && (
                <button onClick={() => { setActivePanel("tree-build"); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Tree</button>
              )}
              <button onClick={() => { setShowWrongPredictions(true); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Wrong Preds</button>
            </>
          )}
          {family === "regression" && (
            <>
              <button onClick={() => { fetchRegCV(); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Cross-Val</button>
              <button onClick={() => { fetchRegLC(); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Learn Curve</button>
            </>
          )}
          {family === "clustering" && (
            <button onClick={() => { fetchElbow(); setShowMore(false); }} className="px-3 py-2 rounded-md border border-border text-foreground text-[11px] font-medium hover:bg-accent min-h-[40px]">Elbow</button>
          )}
        </div>
      )}

      <div className="flex flex-1 overflow-hidden flex-col md:flex-row">
        {/* Data source panels */}
        {dataSource === "upload" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <UploadPanel onDatasetReady={handleUploadedDatasetReady} onClear={() => { setLocalCsvInput(null); useAppStore.getState().setUploadedDatasetId(null); useAppStore.getState().setDatasetName("blobs"); setDataSource("synthetic"); setResult(null); }} />
          </div>
        )}
        {dataSource === "inline" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <InlineDataEditor onDatasetReady={handleCustomDatasetReady} />
          </div>
        )}
        {dataSource === "custom" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <PointEditor
              width={250}
              height={250}
              nClasses={2}
              points={customPoints}
              onPointsChange={setCustomPoints}
            />
            {customPoints.length >= 4 && (
              <button
                onClick={async () => {
                  const points = customPoints.map(p => [p.x, p.y]);
                  const labels = customPoints.map(p => p.label);
                  try {
                    const res = await fetch(`${API_URL}/api/datasets/custom`, {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({ points, labels, dataset_name: "custom" }),
                    });
                    const data = await res.json();
                    handleCustomDatasetReady(data.dataset_id, "custom");
                  } catch (err) { console.error(err); }
                }}
                className="w-full mt-3 px-3 py-2 rounded-md bg-primary text-primary-foreground text-sm font-medium hover:bg-primary/90 transition-colors"
              >
                Use This Dataset
              </button>
            )}
          </div>
        )}
        {dataSource === "generator" && (
          <div className="w-full md:w-72 border-b md:border-b-0 md:border-r border-border bg-card p-4 overflow-y-auto max-h-[30vh] md:max-h-none flex-shrink-0">
            <DataGeneratorStudio
              onDatasetReady={(X, y, name) => {
                useAppStore.getState().setDatasetName(name);
                setDataSource("synthetic");
              }}
            />
          </div>
        )}

        {/* Main canvas area */}
        <div
          ref={canvasContainerRef}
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
                ref={canvasRef}
                grid={result.grid}
                contourLines={result.contour_lines}
                points={result.points}
                gridBounds={result.grid_bounds}
                width={canvasW}
                height={canvasH}
                vizMetadata={"viz_metadata" in result ? (result as { viz_metadata?: { original_features: number; displayed_dimensions: number; scaled: boolean; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null } }).viz_metadata : null}
              />
            </ErrorBoundary>
          )}
          {!show3D && result && isReg(result) && (
            <ErrorBoundary>
              <HeatmapCanvas
                ref={canvasRef}
                grid={result.grid}
                points={result.points}
                gridBounds={result.grid_bounds}
                width={canvasW}
                height={canvasH}
                colormap={regressionColormap}
                vizMetadata={"viz_metadata" in result ? (result as { viz_metadata?: { original_features: number; displayed_dimensions: number; scaled: boolean; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null } }).viz_metadata : null}
              />
            </ErrorBoundary>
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
                vizMetadata={"viz_metadata" in result ? (result as { viz_metadata?: { original_features: number; displayed_dimensions: number; scaled: boolean; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null } }).viz_metadata : null}
              />
            </ErrorBoundary>
          )}
          {!show3D && result && "embedding" in (result as Record<string, unknown>) && (
            <ErrorBoundary>
              <DimReductionCanvas embedding={(result as DimReductionResponse).embedding} points={(result as DimReductionResponse).points} width={canvasW} height={canvasH} info={(result as DimReductionResponse).info} />
            </ErrorBoundary>
          )}

          {!result && !loading && <div className="text-muted-foreground text-sm">Click Run to visualize</div>}
          {loading && <div className="text-muted-foreground text-sm animate-pulse">Computing...</div>}

          {/* Visualization metadata badge */}
          {result && "viz_metadata" in result && (() => {
            const meta = (result as { viz_metadata?: { original_features: number; pca_applied: boolean; explained_variance_ratio: number[] | null; total_variance_explained: number | null; scaled: boolean } }).viz_metadata;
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
            <div className="absolute top-2 left-2 md:top-4 md:left-4 w-[calc(100%-16px)] md:w-72 bg-card border border-border rounded-lg p-3 md:p-4 max-h-[70vh] md:max-h-[80vh] overflow-y-auto z-20 shadow-lg max-md:mobile-sheet">
              <div className="max-md:mx-auto max-md:mb-2 max-md:h-1 max-md:w-10 max-md:rounded-full max-md:bg-border md:hidden" aria-hidden="true" />
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-semibold text-foreground uppercase tracking-wide">
                  {activePanel === "metrics" ? "Metrics" : activePanel === "importance" ? "Permutation Importance" : activePanel === "calibration" ? "Reliability" : activePanel === "fairness" ? "Group Metrics" : activePanel === "robustness" ? "Robustness & Shift" : activePanel === "cv" ? "Cross-Validation" : activePanel === "coefficients" ? "Coefficients" : activePanel === "learning" ? "Learning Curve" : activePanel === "decision" ? "Decision Path" : activePanel === "elbow" ? "Elbow Plot" : activePanel === "explain" ? "Prediction Explanation" : activePanel === "tree-build" ? "Tree Builder" : "Recommend"}
                </span>
                <button onClick={() => setActivePanel(null)} className="text-xs text-muted-foreground hover:text-foreground max-md:min-w-[44px] max-md:min-h-[44px] max-md:flex max-md:items-center max-md:justify-center">x</button>
              </div>
              {activePanel === "metrics" && classMetrics && <MetricsDashboard metrics={classMetrics} />}
              {activePanel === "metrics" && guestRunRequestMatchesDisplayedResult && localMetricsLoading && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{localMetricsProgress || "Computing held-out metrics locally…"}</p>}
              {activePanel === "metrics" && guestRunRequestMatchesDisplayedResult && localMetricsError && <p className="text-xs text-destructive" role="alert">Local held-out evaluation failed: {localMetricsError}</p>}
              {activePanel === "metrics" && guestRunRequestMatchesDisplayedResult && localHeldoutMetrics && <LocalHeldoutMetrics result={localHeldoutMetrics} />}
              {activePanel === "importance" && guestRunRequestMatchesDisplayedResult && <PermutationImportancePanel result={permutationImportance} provenance={permutationProvenance} scoring={permutationScoring} repeats={permutationRepeats} loading={permutationLoading} error={permutationError} progress={permutationProgress} onScoringChange={setPermutationScoring} onRepeatsChange={setPermutationRepeats} onRun={fetchLocalPermutationImportance} onCancel={cancelLocalPermutationImportance} />}
              {activePanel === "importance" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before computing permutation importance.</p>}
              {activePanel === "calibration" && guestRunRequestMatchesDisplayedResult && <LocalCalibrationPanel result={calibrationResult} provenance={calibrationProvenance} bins={calibrationBins} loading={calibrationLoading} error={calibrationError} progress={calibrationProgress} onBinsChange={setCalibrationBins} onRun={fetchLocalCalibration} onCancel={cancelLocalCalibration} />}
              {activePanel === "calibration" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before computing reliability diagnostics.</p>}
              {activePanel === "fairness" && guestRunRequestMatchesDisplayedResult && <LocalFairnessPanel result={fairnessResult} provenance={fairnessProvenance} feature={fairnessFeature} quantile={fairnessQuantile} loading={fairnessLoading} error={fairnessError} progress={fairnessProgress} onFeatureChange={setFairnessFeature} onQuantileChange={setFairnessQuantile} onRun={fetchLocalFairness} onCancel={cancelLocalFairness} />}
              {activePanel === "fairness" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before comparing feature slices.</p>}
              {activePanel === "robustness" && guestRunRequestMatchesDisplayedResult && <LocalRobustnessPanel result={robustnessResult} provenance={robustnessProvenance} shiftKind={robustnessShiftKind} feature={robustnessFeature} shiftValue={robustnessShiftValue} positivePrevalence={robustnessPositivePrevalence} loading={robustnessLoading} error={robustnessError} progress={robustnessProgress} onShiftKindChange={setRobustnessShiftKind} onFeatureChange={setRobustnessFeature} onShiftValueChange={setRobustnessShiftValue} onPositivePrevalenceChange={setRobustnessPositivePrevalence} onRun={fetchLocalRobustness} onCancel={cancelLocalRobustness} />}
              {activePanel === "robustness" && !guestRunRequestMatchesDisplayedResult && <p className="text-xs text-muted-foreground" role="status">This analysis is tied to the previous configuration. Run a supported classification locally before measuring a shift.</p>}
              {activePanel === "metrics" && regMetrics && <RegressionMetricsDashboard metrics={regMetrics} />}
              {activePanel === "metrics" && clustMetrics && <ClusteringMetricsDashboard metrics={clustMetrics} />}
              {activePanel === "cv" && cvResult && <CrossValidationView folds={cvResult.folds} meanAccuracy={cvResult.mean_accuracy} stdAccuracy={cvResult.std_accuracy} />}
              {activePanel === "coefficients" && coefResult && <CoefficientInspector coefficients={coefResult.coefficients} intercept={coefResult.intercept} featureNames={coefResult.feature_names} modelType={coefResult.model_type} />}
              {activePanel === "learning" && lcResult && <LearningCurvePlot trainSizes={lcResult.train_sizes} trainScores={lcResult.train_scores} validationScores={lcResult.validation_scores} />}
              {activePanel === "decision" && dpResult && <DecisionPathView path={dpResult.path} prediction={dpResult.prediction} modelType={dpResult.model_type} />}
              {activePanel === "elbow" && elbowResult && <ElbowPlot kValues={elbowResult.k_values} inertias={elbowResult.inertias} silhouettes={elbowResult.silhouettes} />}
              {activePanel === "explain" && explainResult && <PredictionExplainer result={explainResult} />}
              {activePanel === "tree-build" && (
                <TreeBuilder
                  datasetName={datasetName}
                  hyperparameters={hyperparameters}
                  noise={noise}
                  nSamples={nSamples}
                />
              )}
              {activePanel === "recommend" && <RecommendPanel onAlgorithmSelect={(name) => { setAlgorithm(name); setActivePanel(null); }} />}
            </div>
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
          algorithm={algorithm}
          datasetName={datasetName}
          hyperparameters={hyperparameters}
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
  const { width: appWinW } = useWindowSize();
  const streamSize = Math.max(280, Math.min(600, (appWinW || 360) - 32));
  useUrlState();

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
              <ComparisonMode />
              <div className="border-t border-border pt-6 md:pt-8">
                <HyperparameterComparison
                  algorithm={algorithm}
                  datasetName={datasetName}
                  noise={noise}
                  nSamples={nSamples}
                />
              </div>
              <div className="border-t border-border pt-6 md:pt-8">
                <AlgorithmRace datasetName={datasetName} noise={noise} nSamples={nSamples} />
              </div>
              <div className="border-t border-border pt-6 md:pt-8">
                <BenchmarkSuite />
              </div>
            </div>
          )}
          {tab === "stream" && (
            <div className="flex items-center justify-center p-4 max-md:p-3 md:p-8">
              <div className="w-full max-w-[600px]">
                <StreamingViz algorithm={algorithm} datasetName={datasetName} hyperparameters={hyperparameters} resolution={resolution} noise={noise} nSamples={nSamples} width={streamSize} height={streamSize} />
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
              />
            </div>
          )}
          {tab === "tools" && (
            <div className="p-4 md:p-8 max-w-4xl mx-auto space-y-6 md:space-y-8">
              <PCAExplorer datasetName={datasetName} noise={noise} nSamples={nSamples} />
              <div className="border-t border-border pt-6 md:pt-8">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 md:gap-8">
                  <div>
                    <CodeGenerator algorithm={algorithm} datasetName={datasetName} hyperparameters={hyperparameters} />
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
