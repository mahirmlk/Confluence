"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { api, getModelAutopsy, type ModelAutopsyResponse } from "@confluence/api-core/client";
import { LocalMlWorkerClient, type LocalAutopsyRequest, type LocalUploadedAutopsyRequest } from "@confluence/compute-core/local-ml";
import type { LocalRuntimeProvenance } from "@confluence/schemas/worker-contract";
import { PyodideRunCoordinator } from "@confluence/compute-core/pyodide-run-coordinator";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { createModelAutopsyArtifactPayload, MODEL_AUTOPSY_ARTIFACT_VERSION, modelAutopsyEvaluatorId, validateModelAutopsyArtifactEnvelope, type ModelAutopsyArtifactConfig, type ModelAutopsyRunRole } from "@confluence/compute-core/model-autopsy-artifact";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { localAutopsyLimitReason, supportsLocalUploadedHoldout } from "@confluence/compute-core/local-first-routing";
import { isLocalBuiltinClassificationDataset, localBuiltinClassificationCapability } from "@confluence/compute-core/local-dataset-capabilities";

interface UploadedCsvAutopsyData {
  X: number[][];
  y: number[];
  featureNames: string[];
  classNames: string[];
  sourceSha256: string;
  rowIds: string[];
  targetName: string;
}

interface LocalAutopsyArtifactContext {
  runId: string;
  provenance: LocalRuntimeProvenance;
  source: ModelAutopsyArtifactConfig["source"];
}

interface WrongPredictionExplorerProps {
  algorithm: string;
  datasetName: string;
  hyperparameters: Record<string, number>;
  noise: number;
  nSamples: number;
  dataSource: string;
  uploadedCsv?: UploadedCsvAutopsyData;
  onClose: () => void;
}

interface WrongPrediction {
  index: number;
  features: number[];
  expected_class: number;
  predicted_class: number;
  probability: number;
  class_probabilities: number[];
  decision_path: string[];
  nearest_correct: Array<{ index: number; distance: number; label: number; features: number[] }>;
  confidence_gap: number;
}

interface WrongPredictionsResult {
  total_wrong: number;
  total_samples: number;
  error_rate: number;
  analyses: WrongPrediction[];
}

interface ConfusionMatrixCellSelection {
  expectedClass: number;
  predictedClass: number;
}

const card = "rounded-md border border-border bg-muted/30 p-3";
const label = "text-muted-foreground";
const focusRing = "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-card";
const fixed = (value: number, digits = 4) => new Intl.NumberFormat(undefined, {
  minimumFractionDigits: digits,
  maximumFractionDigits: digits,
  useGrouping: false,
}).format(value);
const percent = (value: number) => new Intl.NumberFormat(undefined, {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
}).format(value);

async function buildAutopsySourceContext(result: ModelAutopsyResponse, uploadedCsv?: UploadedCsvAutopsyData): Promise<ModelAutopsyArtifactConfig["source"]> {
  const kind = uploadedCsv ? "uploaded-csv" : result.config.dataset_name === "iris" || result.config.dataset_name === "wine" || result.config.dataset_name === "breast-cancer" ? "registered" : "builtin";
  const classNames = uploadedCsv?.classNames ?? (isLocalBuiltinClassificationDataset(result.config.dataset_name)
    ? localBuiltinClassificationCapability(result.config.dataset_name)?.classNames
    : undefined) ?? result.metrics.per_class.map((item) => `Class ${item.class_label}`);
  if (uploadedCsv && (!/^[a-f0-9]{64}$/u.test(uploadedCsv.sourceSha256)
    || uploadedCsv.rowIds.length !== result.config.n_samples
    || !uploadedCsv.rowIds.every((rowId) => typeof rowId === "string" && rowId.length > 0 && rowId.length <= 128)
    || new Set(uploadedCsv.rowIds).size !== uploadedCsv.rowIds.length
    || JSON.stringify(uploadedCsv.featureNames) !== JSON.stringify(result.feature_names)
    || uploadedCsv.classNames.length !== result.metrics.per_class.length)) {
    throw new Error("The local Autopsy result does not match the exact uploaded source mapping.");
  }
  const holdoutRowIds = result.split.holdout_sample_ids.map((sampleId) => {
    if (!Number.isInteger(sampleId) || sampleId < 0 || sampleId >= result.config.n_samples) throw new Error("The local Autopsy holdout identity is outside the saved source rows.");
    const rowId = uploadedCsv ? uploadedCsv.rowIds[sampleId] : String(sampleId);
    if (typeof rowId !== "string" || rowId.length === 0 || rowId.length > 128) throw new Error("The local Autopsy holdout source row identity is invalid.");
    return rowId;
  });
  const identity = uploadedCsv ? {
    kind,
    sourceSha256: uploadedCsv.sourceSha256,
    rowIds: uploadedCsv.rowIds,
    featureNames: result.feature_names,
    classNames: [...classNames],
    targetName: uploadedCsv.targetName,
  } : {
    kind,
    datasetName: result.config.dataset_name,
    noise: result.config.noise,
    sampleCount: result.config.n_samples,
    requestedSampleCount: result.config.requested_n_samples,
    randomState: result.config.random_state,
  };
  const identityText = JSON.stringify(identity);
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(identityText));
  const fingerprint = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  return {
    kind,
    fingerprint,
    label: result.config.dataset_name,
    rowCount: result.config.n_samples,
    featureNames: result.feature_names,
    classNames: [...classNames],
    holdoutRowIds,
  };
}

function createAutopsyArtifactEnvelope(
  result: ModelAutopsyResponse,
  context: LocalAutopsyArtifactContext,
  role: ModelAutopsyRunRole,
  parentRunId: string | null,
) {
  const config: ModelAutopsyArtifactConfig = {
    artifactVersion: MODEL_AUTOPSY_ARTIFACT_VERSION,
    evaluatorId: modelAutopsyEvaluatorId(context.provenance),
    source: context.source,
    role,
    parentRunId,
  };
  return createRunArtifactEnvelope({
    run_id: context.runId,
    module_id: "model-autopsy",
    execution_mode: "live-local",
    created_at: new Date(result.provenance.computed_at).toISOString(),
    engine_id: "PyodideEngine",
    config_field: "config",
    provenance: { ...context.provenance },
    payload: createModelAutopsyArtifactPayload(config, result) as unknown as Record<string, unknown>,
  }).then((envelope) => {
    if (!validateModelAutopsyArtifactEnvelope(envelope)) throw new Error("The local Autopsy runtime provenance does not match its saved evidence.");
    return envelope;
  });
}

export function WrongPredictionExplorer({
  algorithm,
  datasetName,
  hyperparameters,
  noise,
  nSamples,
  dataSource,
  uploadedCsv,
  onClose,
}: WrongPredictionExplorerProps) {
  const [view, setView] = useState<"training" | "held-out">("training");
  const [result, setResult] = useState<WrongPredictionsResult | null>(null);
  const [trainingError, setTrainingError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [selectedMatrixCell, setSelectedMatrixCell] = useState<ConfusionMatrixCellSelection | null>(null);
  const [selectedCaseSampleId, setSelectedCaseSampleId] = useState<number | null>(null);
  const [baseline, setBaseline] = useState<ModelAutopsyResponse | null>(null);
  const [candidate, setCandidate] = useState<ModelAutopsyResponse | null>(null);
  const [baselineArtifactContext, setBaselineArtifactContext] = useState<LocalAutopsyArtifactContext | null>(null);
  const [candidateArtifactContext, setCandidateArtifactContext] = useState<LocalAutopsyArtifactContext | null>(null);
  const [artifactSaveUnavailable, setArtifactSaveUnavailable] = useState<string | null>(null);
  const [autopsyError, setAutopsyError] = useState<string | null>(null);
  const [autopsyLoading, setAutopsyLoading] = useState(false);
  const [localProgress, setLocalProgress] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const localClientRef = useRef<LocalMlWorkerClient | null>(null);
  const localCoordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const localRunIdRef = useRef<string | null>(null);
  const dialogRef = useRef<HTMLElement | null>(null);
  const failureDetailsRef = useRef<HTMLDivElement | null>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    dialogRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab" || !dialogRef.current) return;
      const focusable = Array.from(dialogRef.current.querySelectorAll<HTMLElement>(
        'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      ));
      if (focusable.length === 0) {
        event.preventDefault();
        dialogRef.current.focus();
      } else if (event.shiftKey && document.activeElement === focusable[0]) {
        event.preventDefault();
        focusable.at(-1)?.focus();
      } else if (!event.shiftKey && document.activeElement === focusable.at(-1)) {
        event.preventDefault();
        focusable[0].focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      previousFocus?.focus();
    };
  }, []);

  const request = useMemo(() => ({
    algorithm,
    dataset_name: datasetName,
    hyperparameters,
    noise,
    n_samples: nSamples,
    test_fraction: 0.25,
    random_state: 42,
    max_cases: 10,
    neighbor_count: 3,
  }), [algorithm, datasetName, hyperparameters, noise, nSamples, uploadedCsv?.X, uploadedCsv?.y, uploadedCsv?.featureNames, uploadedCsv?.classNames]);

  useEffect(() => {
    const controller = new AbortController();
    controllerRef.current?.abort();
    if (localRunIdRef.current !== null) void localCoordinatorRef.current?.cancel(localRunIdRef.current);
    localRunIdRef.current = null;
    setLoading(dataSource === "synthetic" && !uploadedCsv);
    setResult(null);
    setTrainingError(null);
    setLocalProgress("");
    setComputeEstimate(null);
    setCurrentIndex(0);
    setSelectedMatrixCell(null);
    setSelectedCaseSampleId(null);
    if (dataSource !== "synthetic" || uploadedCsv) return () => controller.abort();
    const client = localClientRef.current ?? (localClientRef.current = new LocalMlWorkerClient());
    const coordinator = localCoordinatorRef.current ?? (localCoordinatorRef.current = new PyodideRunCoordinator(client));
    const run = coordinator.start<WrongPredictionsResult>({
      operation: "training-errors", algorithm, dataset_name: datasetName,
      hyperparameters, noise, n_samples: nSamples,
    }, setLocalProgress, undefined, setComputeEstimate);
    localRunIdRef.current = run.requestId;
    run.promise.then((output) => {
      setResult(output.result);
      setLocalProgress(`Training-set resubstitution analysis · Pyodide ${output.provenance.pyodide_version} · seed 42.`);
    }).catch((error: unknown) => {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setTrainingError(error instanceof Error ? error.message : String(error));
      }
    }).finally(() => {
      if (localRunIdRef.current === run.requestId) {
        localRunIdRef.current = null;
        setLoading(false);
      }
    });
    return () => {
      controller.abort();
      void coordinator.cancel(run.requestId);
    };
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, dataSource, uploadedCsv?.X, uploadedCsv?.y, uploadedCsv?.featureNames, uploadedCsv?.classNames]);

  const runServerTrainingFallback = async () => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    setLoading(true);
    setResult(null);
    setTrainingError(null);
    try {
      const response = await api.post<WrongPredictionsResult>("/wrong-predictions", {
        algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples,
      }, { signal: controller.signal });
      if (!controller.signal.aborted) {
        setResult(response.data);
        setLocalProgress("Training-set resubstitution analysis · existing API fallback.");
      }
    } catch {
      if (!controller.signal.aborted) setTrainingError("The server fallback could not complete. Check the API connection and retry.");
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  };

  useEffect(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    if (localRunIdRef.current !== null) {
      void localCoordinatorRef.current?.cancel(localRunIdRef.current);
      localRunIdRef.current = null;
    }
    setBaseline(null);
    setCandidate(null);
    setBaselineArtifactContext(null);
    setCandidateArtifactContext(null);
    setArtifactSaveUnavailable(null);
    setAutopsyError(null);
    setAutopsyLoading(false);
    setLocalProgress("");
    setCurrentIndex(0);
    setSelectedMatrixCell(null);
    setSelectedCaseSampleId(null);
  }, [request]);

  useEffect(() => () => controllerRef.current?.abort(), []);
  useEffect(() => () => {
    if (localRunIdRef.current !== null) void localCoordinatorRef.current?.cancel(localRunIdRef.current);
    localClientRef.current?.dispose();
  }, []);

  const runAutopsy = async (
    parameters: Record<string, number>,
    asCandidate: boolean,
  ) => {
    controllerRef.current?.abort();
    if (localRunIdRef.current !== null) {
      void localCoordinatorRef.current?.cancel(localRunIdRef.current);
      localRunIdRef.current = null;
    }
    const controller = new AbortController();
    controllerRef.current = controller;
    setAutopsyLoading(true);
    setAutopsyError(null);
    setArtifactSaveUnavailable(null);
    if (asCandidate) {
      setCandidate(null);
      setCandidateArtifactContext(null);
    }
    else {
      setBaselineArtifactContext(null);
      setCandidateArtifactContext(null);
    }
    try {
      const response = await getModelAutopsy(
        { ...request, hyperparameters: parameters },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      if (asCandidate) setCandidate(response);
      else {
        setBaseline(response);
        setCandidate(null);
        setCurrentIndex(0);
        setSelectedMatrixCell(null);
        setSelectedCaseSampleId(null);
      }
    } catch {
      if (!controller.signal.aborted) {
        setAutopsyError("The held-out run could not be completed. Check the API connection and try again.");
      }
    } finally {
      if (!controller.signal.aborted) setAutopsyLoading(false);
    }
  };

  const runLocalAutopsy = async (parameters: Record<string, number>, asCandidate: boolean) => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    if (localRunIdRef.current !== null) {
      void localCoordinatorRef.current?.cancel(localRunIdRef.current);
      localRunIdRef.current = null;
    }
    setAutopsyLoading(true);
    setAutopsyError(null);
    setLocalProgress("Starting local worker…");
    setComputeEstimate(null);
    setArtifactSaveUnavailable(null);
    if (asCandidate) {
      setCandidate(null);
      setCandidateArtifactContext(null);
    }
    else {
      setBaselineArtifactContext(null);
      setCandidateArtifactContext(null);
    }
    let runId: string | null = null;
    try {
      const client = localClientRef.current ?? (localClientRef.current = new LocalMlWorkerClient());
      const coordinator = localCoordinatorRef.current ?? (localCoordinatorRef.current = new PyodideRunCoordinator(client));
      const uploadedRequest: LocalUploadedAutopsyRequest | null = uploadedCsv ? {
        operation: "uploaded-autopsy", algorithm: algorithm as LocalUploadedAutopsyRequest["algorithm"],
        hyperparameters: parameters, X: uploadedCsv.X, y: uploadedCsv.y,
        feature_names: uploadedCsv.featureNames, class_names: uploadedCsv.classNames,
        source_sha256: uploadedCsv.sourceSha256, row_ids: uploadedCsv.rowIds,
        test_fraction: request.test_fraction, random_state: 42,
        max_cases: request.max_cases, neighbor_count: request.neighbor_count,
      } : null;
      const localRequest: LocalAutopsyRequest | LocalUploadedAutopsyRequest = uploadedRequest ?? {
        operation: "autopsy", algorithm: algorithm as LocalAutopsyRequest["algorithm"],
        dataset_name: datasetName, hyperparameters: parameters, noise, n_samples: nSamples,
        test_fraction: request.test_fraction, random_state: request.random_state,
        max_cases: request.max_cases, neighbor_count: request.neighbor_count,
      };
      const run = coordinator.start<ModelAutopsyResponse>(localRequest as unknown as Record<string, unknown>, setLocalProgress, undefined, setComputeEstimate);
      localRunIdRef.current = run.requestId;
      runId = run.requestId;
      const output = await run.promise;
      let artifactContext: LocalAutopsyArtifactContext | null = null;
      try {
        artifactContext = {
          runId: `autopsy-${crypto.randomUUID()}`,
          provenance: output.provenance,
          source: await buildAutopsySourceContext(output.result, uploadedCsv),
        };
      } catch (error) {
        setArtifactSaveUnavailable(error instanceof Error ? error.message : "A bounded source identity could not be prepared for saving.");
      }
      if (asCandidate) setCandidate(output.result);
      else {
        setBaseline(output.result);
        setCandidate(null);
        setCurrentIndex(0);
        setSelectedMatrixCell(null);
        setSelectedCaseSampleId(null);
      }
      if (asCandidate) setCandidateArtifactContext(artifactContext);
      else setBaselineArtifactContext(artifactContext);
      setLocalProgress(`Local Pyodide fit completed; metrics use the untouched holdout. ${output.provenance.scikit_learn_version ? `scikit-learn ${output.provenance.scikit_learn_version}.` : ""}`);
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setAutopsyError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (runId !== null && localRunIdRef.current === runId) {
        localRunIdRef.current = null;
        setAutopsyLoading(false);
      }
    }
  };

  const cancelAutopsy = () => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    if (localRunIdRef.current !== null) {
      void localCoordinatorRef.current?.cancel(localRunIdRef.current);
      localRunIdRef.current = null;
    }
    setAutopsyLoading(false);
    setLocalProgress("Run canceled.");
  };

  const cancelTrainingAnalysis = () => {
    if (localRunIdRef.current !== null) {
      void localCoordinatorRef.current?.cancel(localRunIdRef.current);
      localRunIdRef.current = null;
    }
    setLoading(false);
    setLocalProgress("Training-error analysis canceled.");
  };

  const analysis = result?.analyses[currentIndex];
  const displayed = candidate ?? baseline;
  const failure = selectedCaseSampleId !== null
    ? baseline?.failures.find((item) => item.sample_id === selectedCaseSampleId)
    : selectedMatrixCell !== null
      ? baseline?.failures.find((item) => item.expected_class === selectedMatrixCell.expectedClass
        && item.predicted_class === selectedMatrixCell.predictedClass)
      : baseline?.failures[currentIndex];
  const selectedCellCases = !candidate && baseline && selectedMatrixCell
    ? baseline.cases.filter((item) => item.expected_class === selectedMatrixCell.expectedClass
      && item.predicted_class === selectedMatrixCell.predictedClass)
    : [];
  const failureCell = failure ? { expectedClass: failure.expected_class, predictedClass: failure.predicted_class } : null;
  const highlightedCell = selectedMatrixCell ?? failureCell;
  const sourceRowId = failure && "source_row_id" in failure
    && typeof failure.source_row_id === "string" ? failure.source_row_id : null;
  const builtinClassNames = isLocalBuiltinClassificationDataset(datasetName)
    ? localBuiltinClassificationCapability(datasetName)?.classNames
    : undefined;
  const classLabel = (code: number) => {
    const name = uploadedCsv?.classNames[code] ?? builtinClassNames?.[code];
    return name ? `${name} (Class ${code})` : `Class ${code}`;
  };
  const selectConfusionCell = (expectedClass: number, predictedClass: number) => {
    setSelectedMatrixCell({ expectedClass, predictedClass });
    setSelectedCaseSampleId(null);
    const matchingFailureIndex = baseline?.failures.findIndex((item) => item.expected_class === expectedClass
      && item.predicted_class === predictedClass) ?? -1;
    if (matchingFailureIndex >= 0) setCurrentIndex(matchingFailureIndex);
  };
  const selectRecordedError = (sampleId: number, expectedClass: number, predictedClass: number) => {
    setSelectedMatrixCell({ expectedClass, predictedClass });
    setSelectedCaseSampleId(sampleId);
    const failureIndex = baseline?.failures.findIndex((item) => item.sample_id === sampleId) ?? -1;
    if (failureIndex >= 0) {
      setCurrentIndex(failureIndex);
      requestAnimationFrame(() => failureDetailsRef.current?.focus());
    }
  };
  const selectFailurePage = (index: number) => {
    const nextFailure = baseline?.failures[index];
    setSelectedCaseSampleId(null);
    setCurrentIndex(index);
    if (nextFailure) setSelectedMatrixCell({ expectedClass: nextFailure.expected_class, predictedClass: nextFailure.predicted_class });
  };
  const localAutopsyLimit = localAutopsyLimitReason({
    family: "classification", algorithm, datasetName, dataSource,
    hasUploadedDataset: Boolean(uploadedCsv), hasCustomDataset: false,
    nSamples, resolution: 10, noise, hyperparameters,
  });

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-3" onClick={onClose}>
      <section
        ref={dialogRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="wrong-predictions-title"
        className={`bg-card border border-border rounded-lg shadow-xl p-5 md:p-6 w-full max-w-2xl max-h-[90vh] overflow-y-auto overscroll-contain touch-manipulation ${focusRing}`}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3 mb-4">
          <h2 id="wrong-predictions-title" className="text-sm font-semibold text-foreground">Model Autopsy</h2>
          <button onClick={onClose} aria-label="Close Model Autopsy" className={`text-muted-foreground hover:text-foreground text-sm rounded ${focusRing}`}>✕</button>
        </div>

        <div className="flex flex-wrap gap-2 border-b border-border pb-3 mb-4" role="group" aria-label="Failure analysis source">
          <button
            aria-pressed={view === "training"}
            onClick={() => setView("training")}
            className={`px-3 py-1.5 rounded text-xs border border-border ${focusRing} ${view === "training" ? "bg-accent text-foreground" : "text-muted-foreground"}`}
          >Training errors</button>
          <button
            aria-pressed={view === "held-out"}
            onClick={() => setView("held-out")}
            className={`px-3 py-1.5 rounded text-xs border border-border ${focusRing} ${view === "held-out" ? "bg-accent text-foreground" : "text-muted-foreground"}`}
          >Held-out review</button>
        </div>
        {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}

        {view === "training" && uploadedCsv ? <div className={card}>
          <p className="text-sm font-medium">Training-set error details are unavailable for uploaded local runs.</p>
          <p className="text-xs text-muted-foreground mt-1">The CSV visualization fit uses all mapped rows. This dialog does not retain that estimator; run the separate held-out fit to inspect untouched rows without sending their data to a server.</p>
        </div> : view === "training" && (
          loading ? <div className="space-y-2"><p className="text-sm text-muted-foreground" role="status">Analyzing training predictions locally…</p><button onClick={cancelTrainingAnalysis} className={`px-3 py-2 rounded border border-border text-xs ${focusRing}`}>Cancel run</button></div>
            : !result ? <div className="space-y-2">
              <p className="text-sm text-muted-foreground" role="status">{dataSource === "synthetic" ? "Local training-error inspection is unavailable for this classifier or dataset." : "Training-error inspection is unavailable for this data source."}</p>
              {trainingError && <p className="text-xs text-destructive" role="alert">{trainingError}</p>}
              {dataSource === "synthetic" && !uploadedCsv && <button onClick={runServerTrainingFallback} className={`px-3 py-2 rounded border border-border text-xs ${focusRing}`}>Use server fallback</button>}
            </div>
              : <>
                <p className="text-xs text-muted-foreground mb-3">This is training-set resubstitution: the same rows fit and evaluate the model, so this error rate is descriptive and is not a generalization estimate.</p>
                {localProgress && <p className="text-xs text-muted-foreground mb-3" role="status">{localProgress}</p>}
                <div className="flex flex-wrap gap-4 text-xs mb-4">
                  <span className={label}>Training errors: <strong className="font-mono text-foreground">{result.total_wrong}</strong></span>
                  <span className={label}>Error rate: <strong className="font-mono text-foreground">{percent(result.error_rate)}</strong></span>
                </div>
                {analysis ? <div className="space-y-3 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={label}>Sample #{analysis.index}</span>
                    <span className="px-2 py-0.5 rounded bg-red-100 text-red-700 dark:bg-red-900 dark:text-red-300">Expected: Class {analysis.expected_class}</span>
                    <span className="px-2 py-0.5 rounded bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300">Predicted: Class {analysis.predicted_class}</span>
                  </div>
                  <div className="flex flex-wrap gap-4">
                    <span className={label}>Model score: <span className="font-mono text-foreground">{percent(analysis.probability)}</span></span>
                    <span className={label}>Gap: <span className="font-mono text-foreground">{fixed(analysis.confidence_gap, 3)}</span></span>
                  </div>
                  {analysis.class_probabilities.length > 0 && <div className="space-y-1">
                    <div className={label}>Class scores</div>
                    {analysis.class_probabilities.map((score, index) => <div key={index} className="flex items-center gap-2">
                      <span className="w-32 text-muted-foreground">{classLabel(index)}</span>
                      <div className="flex-1 h-2 bg-muted rounded overflow-hidden"><div className={`h-full ${index === analysis.expected_class ? "bg-green-500" : index === analysis.predicted_class ? "bg-blue-500" : "bg-muted-foreground/30"}`} style={{ width: `${score * 100}%` }} /></div>
                      <span className="font-mono w-12 text-right">{percent(score)}</span>
                    </div>)}
                  </div>}
                  {analysis.decision_path.length > 0 && <div className={card}><div className={`${label} mb-1`}>Fitted tree path</div><div className="font-mono space-y-0.5">{analysis.decision_path.map((step, index) => <div key={index}>{step}</div>)}</div></div>}
                  {analysis.nearest_correct.length > 0 && <div className={card}><div className={`${label} mb-1`}>Nearest correctly predicted training samples</div><div className="space-y-1">{analysis.nearest_correct.map((neighbor, index) => <div key={index} className="flex gap-2"><span className={label}>#{neighbor.index}</span><span>{classLabel(neighbor.label)}</span><span className={`${label} ml-auto`}>distance {neighbor.distance.toFixed(3)}</span></div>)}</div></div>}
                </div> : <p className="text-xs text-muted-foreground">No training-set errors were returned for this configuration.</p>}
                {result.analyses.length > 1 && <Pager index={currentIndex} count={result.analyses.length} onChange={setCurrentIndex} />}
              </>
        )}

        {view === "held-out" && (
          dataSource !== "synthetic" && !(dataSource === "upload" && uploadedCsv) ? <div className={card}>
            <p className="text-sm font-medium">Local held-out review is unavailable for this data source.</p>
            <p className="text-xs text-muted-foreground mt-1">Inline, custom and generator data are not sent or substituted. Switch to a supported source to run a separate evaluation.</p>
          </div> : <div className="space-y-4">
            <div className={card}>
              <p className="text-xs text-foreground">This refits the selected algorithm on a stratified 75% training split, then inspects the untouched 25% holdout. It is a separate experiment; it does not inspect the current visualization fit.</p>
              {uploadedCsv
                ? <p className="text-xs text-muted-foreground mt-2">Private local CSV · {uploadedCsv.X.length} complete mapped rows · {uploadedCsv.featureNames.length} features · seed 42. StandardScaler is fit only on training rows. The visualization’s PCA projection is not reused for evaluation.</p>
                : <p className="text-xs text-muted-foreground mt-2">Built-in dataset: {datasetName} · seed 42 · computed locally or by the existing API.</p>}
              {!baseline && <div className="mt-3 flex flex-wrap gap-2">
                {(uploadedCsv
                  ? supportsLocalUploadedHoldout({ algorithm, hyperparameters, X: uploadedCsv.X, y: uploadedCsv.y, testFraction: request.test_fraction })
                  : localAutopsyLimit === null)
                  ? <button onClick={() => runLocalAutopsy(hyperparameters, false)} disabled={autopsyLoading} className={`px-3 py-2 rounded bg-primary text-primary-foreground text-xs disabled:opacity-50 ${focusRing}`}>{autopsyLoading ? "Running held-out fit…" : "Run locally with Pyodide"}</button>
                  : <p className={`${label} self-center`}>{uploadedCsv ? "This classifier or mapped dataset exceeds the local held-out limits." : localAutopsyLimit}</p>}
                {!uploadedCsv && <button onClick={() => runAutopsy(hyperparameters, false)} disabled={autopsyLoading} className={`px-3 py-2 rounded border border-border text-xs disabled:opacity-50 ${focusRing}`}>Use server fallback</button>}
              </div>}
              {localProgress && <p className={`${label} mt-2`} role="status">{localProgress}</p>}
              {artifactSaveUnavailable && <p className={`${label} mt-2`} role="status">The held-out result is available, but local artifact saving is unavailable: {artifactSaveUnavailable}</p>}
              {autopsyLoading && <button onClick={cancelAutopsy} className={`mt-2 px-3 py-2 rounded border border-border text-xs ${focusRing}`}>Cancel run</button>}
              {autopsyLoading && baseline && <p className="text-xs text-muted-foreground mt-2" role="status">Fitting the comparison on the same seeded split…</p>}
              {autopsyError && <p className="text-xs text-destructive mt-2" role="alert">{autopsyError}</p>}
            </div>
            {baseline && displayed && <>
              {baselineArtifactContext && <div className={card}>
                <p className="text-xs font-medium">Save local Autopsy evidence</p>
                <p className="mt-1 text-[11px] text-muted-foreground">Saving records metrics, holdout IDs, and diagnostic summaries for explicit local replay/export. Raw held-out feature values and neighbor feature vectors are omitted; source row IDs remain in this browser-local artifact and are excluded from cloud sync. Imported evidence is unsigned and is not recomputed from source rows.</p>
                <SaveGuestLabArtifactButton buildEnvelope={() => createAutopsyArtifactEnvelope(baseline, baselineArtifactContext, "baseline", null)} title="Model Autopsy baseline" />
                {candidate && candidateArtifactContext && <SaveGuestLabArtifactButton buildEnvelope={() => createAutopsyArtifactEnvelope(candidate, candidateArtifactContext, "candidate", baselineArtifactContext.runId)} title="Model Autopsy candidate" />}
              </div>}
              <div className="grid grid-cols-2 gap-2 text-xs">
                {candidate ? <>
                  <Metric label="Baseline accuracy" value={percent(baseline.metrics.accuracy)} />
                  <Metric label="Candidate accuracy" value={percent(candidate.metrics.accuracy)} />
                  <Metric label="Baseline balanced accuracy" value={percent(baseline.metrics.balanced_accuracy)} />
                  <Metric label="Candidate balanced accuracy" value={percent(candidate.metrics.balanced_accuracy)} />
                </> : <>
                  <Metric label="Holdout accuracy" value={percent(baseline.metrics.accuracy)} />
                  <Metric label="Balanced accuracy" value={percent(baseline.metrics.balanced_accuracy)} />
                  <Metric label="Held-out errors" value={`${baseline.metrics.errors} / ${baseline.metrics.total}`} />
                  <Metric label="Split" value={`${baseline.split.train_size} train / ${baseline.split.test_size} test`} />
                </>}
              </div>
              <div className={card}>
                <h3 className="font-medium mb-2">{candidate ? "Candidate confusion matrix" : "Held-out confusion matrix"}</h3>
                <p className={`${label} mb-2`}>Rows are actual classes; columns are predicted classes.</p>
                {candidate && <p className="mb-2 text-[11px] text-muted-foreground">Candidate cells show aggregate counts only. Case IDs and detailed evidence below remain anchored to the baseline, so candidate cells are not linked to them.</p>}
                <div className="overflow-x-auto"><table className="w-full text-center font-mono"><thead><tr><th scope="col" className="text-left">Actual / predicted</th>{displayed.metrics.per_class.map((item) => <th scope="col" key={item.class_label}>{classLabel(item.class_label)}</th>)}</tr></thead><tbody>{displayed.metrics.confusion_matrix.map((row, rowIndex) => {
                  const expectedClass = displayed.metrics.per_class[rowIndex]?.class_label ?? rowIndex;
                  return <tr key={expectedClass}><th scope="row" className="text-left">{classLabel(expectedClass)}</th>{row.map((count, columnIndex) => {
                    const predictedClass = displayed.metrics.per_class[columnIndex]?.class_label ?? columnIndex;
                    const isHighlighted = !candidate && highlightedCell?.expectedClass === expectedClass && highlightedCell.predictedClass === predictedClass;
                    const isSelected = !candidate && selectedMatrixCell?.expectedClass === expectedClass && selectedMatrixCell.predictedClass === predictedClass;
                    return <td key={predictedClass} className={isHighlighted ? "bg-primary/10" : undefined}>
                      {candidate
                        ? count
                        : <button
                          type="button"
                          aria-pressed={isSelected}
                          aria-label={`Actual ${classLabel(expectedClass)}, predicted ${classLabel(predictedClass)}: ${count} recorded held-out sample${count === 1 ? "" : "s"}. Select this cell.`}
                          onClick={() => selectConfusionCell(expectedClass, predictedClass)}
                          className={`min-h-10 min-w-10 rounded px-2 py-1 hover:bg-accent ${focusRing} ${isSelected ? "font-bold ring-2 ring-primary" : ""}`}
                        >{count}</button>}
                    </td>;
                  })}</tr>;
                })}</tbody></table></div>
                {!candidate && selectedMatrixCell && <div className="mt-3 rounded border border-border bg-background p-3 text-xs" role="region" aria-label="Selected held-out confusion-matrix cell" aria-live="polite">
                  <p className="font-medium">Actual {classLabel(selectedMatrixCell.expectedClass)} → predicted {classLabel(selectedMatrixCell.predictedClass)} · {selectedCellCases.length} recorded sample{selectedCellCases.length === 1 ? "" : "s"}</p>
                  {selectedCellCases.length > 0 ? <>
                    <p className="mt-1 text-[11px] text-muted-foreground">Sample IDs from the recorded held-out case ledger:</p>
                    <ul className="mt-1 flex flex-wrap gap-x-3 gap-y-1" aria-label="Recorded sample IDs in selected cell">
                      {selectedCellCases.map((item) => <li key={item.sample_id}>
                        {item.expected_class !== item.predicted_class
                          ? <button
                            type="button"
                            aria-pressed={selectedCaseSampleId === item.sample_id}
                            aria-label={`Review misclassified sample ${item.sample_id}: expected ${classLabel(item.expected_class)}, predicted ${classLabel(item.predicted_class)}`}
                            onClick={() => selectRecordedError(item.sample_id, item.expected_class, item.predicted_class)}
                            className={`rounded px-1 font-mono underline underline-offset-2 hover:bg-accent ${focusRing} ${selectedCaseSampleId === item.sample_id ? "font-bold text-primary" : ""}`}
                          >#{item.sample_id}</button>
                          : <span className="font-mono">#{item.sample_id}</span>}
                      </li>)}
                    </ul>
                  </> : <p className="mt-1 text-[11px] text-muted-foreground">No case details were returned for this cell; the aggregate count above remains the recorded matrix value.</p>}
                  {selectedCaseSampleId !== null && !baseline?.failures.some((item) => item.sample_id === selectedCaseSampleId)
                    && <p className="mt-2 text-[11px] text-muted-foreground" role="status">This misclassified outcome is present in the case ledger, but its feature, score, and neighbor details were outside the bounded failure response.</p>}
                </div>}
              </div>
              {failure ? <div ref={failureDetailsRef} tabIndex={-1} aria-label={`Recorded Autopsy evidence for sample ${failure.sample_id}`} className={`space-y-3 text-xs ${focusRing}`}>
                {candidate && <p className={`${card} text-muted-foreground`}>Failure details below remain anchored to the immutable baseline case. The candidate comparison reports aggregate metrics on the same split; this API does not yet return per-case candidate outcomes.</p>}
                <div className="flex flex-wrap items-center gap-2">
                  <span className={label}>Held-out mapped row #{failure.sample_id}{sourceRowId ? ` · source row ${sourceRowId}` : ""}</span>
                  <span className="px-2 py-0.5 rounded bg-red-100 text-red-700 dark:bg-red-900 dark:text-red-300">Expected {classLabel(failure.expected_class)}</span>
                  <span className="px-2 py-0.5 rounded bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300">Predicted {classLabel(failure.predicted_class)}</span>
                </div>
                <div className={card}>
                  <h3 className="font-medium mb-2">Measured features and training range</h3>
                    <div className="overflow-x-auto"><table className="w-full text-left"><thead><tr className={label}><th scope="col" className="pr-2">Feature</th><th scope="col" className="pr-2">Value</th><th scope="col">Training range</th></tr></thead><tbody>{failure.features.map((feature) => <tr key={feature.name}><td className="pr-2 py-1">{feature.name}</td><td className="pr-2 font-mono">{fixed(feature.value)}</td><td className="font-mono">[{fixed(feature.train_min)}, {fixed(feature.train_max)}]{feature.inside_train_range ? "" : " · outside"}</td></tr>)}</tbody></table></div>
                </div>
                {failure.probabilities.length > 0 && <div className={card}><h3 className="font-medium mb-1">Model score outputs</h3><p className="text-muted-foreground mb-2">Calibration quality was not evaluated.</p><div className="space-y-1">{failure.probabilities.map((score) => <div key={score.class_label} className="flex justify-between"><span>{classLabel(score.class_label)}</span><span className="font-mono">{percent(score.probability)}</span></div>)}</div></div>}
                <div className={card}><h3 className="font-medium mb-1">Nearest training examples</h3><p className={`${label} mb-2`}>{failure.neighbor_distance_space}</p>{failure.neighbors.map((neighbor) => <div className="flex gap-2 py-0.5" key={neighbor.sample_id}><span>#{neighbor.sample_id}</span><span>Class {neighbor.label}</span><span className={`${label} ml-auto`}>distance {fixed(neighbor.distance)}</span></div>)}</div>
                {failure.evidence.map((item, index) => <div className={card} key={`${item.kind}-${index}`}><h3 className="font-medium mb-1">{item.title}</h3>{item.items.length > 0 && <ul className="list-disc pl-4 space-y-1">{item.items.map((entry, itemIndex) => <li key={itemIndex} className="font-mono break-words">{entry}</li>)}</ul>}<p className={`${label} mt-2`}>{item.note}</p></div>)}
                <div className={card}><h3 className="font-medium mb-2">Measured observations</h3>{failure.observations.map((item, index) => <p className="mb-2 last:mb-0" key={index}><strong>{item.label}:</strong> {item.detail}</p>)}<h3 className="font-medium mt-3 mb-2">Possible explanations to investigate</h3>{failure.hypotheses.map((item, index) => <div className="mb-2 last:mb-0" key={index}><p>{item.statement}</p><p className={label}>{item.basis}: {item.evidence.join("; ")}</p></div>)}</div>
                {failure.proposed_test ? <div className={card}><h3 className="font-medium mb-1">Suggested follow-up</h3><p>{failure.proposed_test.description}</p><p className={`${label} mt-1`}>{failure.proposed_test.rationale}</p><ul className="list-disc pl-4 mt-2">{failure.proposed_test.limitations.map((item, index) => <li key={index} className={label}>{item}</li>)}</ul><button onClick={() => baseline?.provenance.engine === "Pyodide Web Worker" ? runLocalAutopsy(failure.proposed_test!.candidate_hyperparameters, true) : runAutopsy(failure.proposed_test!.candidate_hyperparameters, true)} disabled={autopsyLoading} className={`mt-3 px-3 py-2 rounded border border-border text-xs disabled:opacity-50 ${focusRing}`}>Run same-split comparison</button></div> : failure.proposed_test_unavailable_reason ? <p className="text-xs text-muted-foreground">{failure.proposed_test_unavailable_reason}</p> : null}
              </div> : <p className={card}>{selectedCaseSampleId !== null ? "This recorded misclassified case has no detailed failure payload in the bounded response." : selectedMatrixCell !== null ? "This selected cell has no detailed failure record in the bounded response. The matrix count above remains measured across the full held-out set." : candidate ? "The baseline had no returned misclassified cases. Candidate results are available in aggregate only." : "The held-out run found no misclassified test rows. Metrics above are computed on the full holdout."}</p>}
              {baseline.failures.length > 1 && <Pager index={currentIndex} count={baseline.failures.length} onChange={selectFailurePage} />}
              <details className="text-xs text-muted-foreground"><summary className="cursor-pointer">Run provenance and limitations</summary><p className="mt-2">{displayed.provenance.model_class} · scikit-learn {displayed.provenance.scikit_learn_version} · {new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(displayed.provenance.computed_at))}</p><ul className="list-disc pl-4 mt-1">{displayed.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul></details>
            </>}
          </div>
        )}
      </section>
    </div>
  );
}

function Metric({ label: metricLabel, value }: { label: string; value: string }) {
  return <div className={card}><div className={label}>{metricLabel}</div><div className="font-mono font-semibold mt-1">{value}</div></div>;
}

function Pager({ index, count, onChange }: { index: number; count: number; onChange: (index: number) => void }) {
  return <div className="flex items-center justify-center gap-3 mt-4" aria-live="polite">
    <button aria-label="Previous failure" onClick={() => onChange(Math.max(0, index - 1))} disabled={index === 0} className={`px-3 py-2 rounded border border-border text-xs disabled:opacity-50 ${focusRing}`}>Previous</button>
    <span className="text-xs text-muted-foreground">{index + 1} / {count}</span>
    <button aria-label="Next failure" onClick={() => onChange(Math.min(count - 1, index + 1))} disabled={index >= count - 1} className={`px-3 py-2 rounded border border-border text-xs disabled:opacity-50 ${focusRing}`}>Next</button>
  </div>;
}
