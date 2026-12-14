"use client";

import React, { useState, useCallback } from "react";
import { compareHyperparameters as compareOnServer, type HyperparamComparisonResult, HYPERPARAM_PRESETS } from "./shared";
import { HeatmapCanvas } from "@/components/canvas/HeatmapCanvas";
import type { LocalHyperparameterComparisonRequest, LocalHyperparameterComparisonResult } from "@confluence/compute-core/local-ml";
import type { CoordinatedLocalRun } from "@confluence/compute-core/pyodide-run-coordinator";
import { createRunArtifactEnvelope, downloadRunArtifactJson } from "@confluence/schemas/run-artifact-envelope";

interface HyperparameterComparisonProps {
  algorithm: string;
  datasetName: string;
  noise: number;
  nSamples: number;
  runLocalExperiment: <T>(request: Record<string, unknown>, onProgress: (message: string) => void) => CoordinatedLocalRun<T>;
  cancelLocalExperiment: (runHandle: number | string | null) => void;
}

const LOCAL_DATASETS = new Set(["blobs", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "breast-cancer"]);
const LOCAL_ALGORITHMS = new Set(["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "random-forest", "gradient-boosting", "gaussian-nb"]);

export function HyperparameterComparison({ algorithm, datasetName, noise, nSamples, runLocalExperiment, cancelLocalExperiment }: HyperparameterComparisonProps) {
  const [results, setResults] = useState<HyperparamComparisonResult[]>([]);
  const [gridBounds, setGridBounds] = useState({ x_min: -3, x_max: 3, y_min: -3, y_max: 3 });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [localMessage, setLocalMessage] = useState("");
  const [runHandle, setRunHandle] = useState<number | string | null>(null);
  const [artifactContext, setArtifactContext] = useState<{
    runId: string;
    createdAt: string;
    config: Record<string, unknown>;
    provenance: Record<string, unknown>;
    engineId: "PyodideEngine" | "ReplayEngine";
    executionMode: "live-local" | "recorded-replay";
    results: LocalHyperparameterComparisonResult;
  } | null>(null);
  const presets = HYPERPARAM_PRESETS[algorithm];

  const runComparison = useCallback(async () => {
    if (!presets) return;
    const localValues = presets.name === "n_estimators" ? [1, 10, 50, 100] : presets.values;
    if (!LOCAL_ALGORITHMS.has(algorithm) || !LOCAL_DATASETS.has(datasetName) || nSamples < 60 || nSamples > 400) {
      setError("This model, dataset, or row count is outside the local comparison limits. Select the legacy FastAPI option explicitly to retain the full presets.");
      return;
    }
    setLoading(true);
    setError(null);
    setResults([]);
    setArtifactContext(null);
    setLocalMessage("Starting local Pyodide worker…");
    let activeId: number | string | null = null;
    try {
      const configs = localValues.map((value) => ({ [presets.name]: value }));
      const request: LocalHyperparameterComparisonRequest = {
        operation: "hyperparameter-comparison", algorithm, dataset_name: datasetName,
        configs, noise, n_samples: nSamples, resolution: 40,
      };
      const run = runLocalExperiment<LocalHyperparameterComparisonResult>(request as unknown as Record<string, unknown>, setLocalMessage);
      activeId = run.requestId;
      setRunHandle(activeId);
      const output = await run.promise;
      if (!Array.isArray(output.result.results) || output.result.results.length !== 4
        || output.result.results.some((result) => !Array.isArray(result.grid) || result.grid.length !== output.result.resolution
          || result.grid.some((row) => row.length !== output.result.resolution || row.some((value) => !Number.isFinite(value)))
          || !Number.isFinite(result.train_accuracy) || result.train_accuracy < 0 || result.train_accuracy > 1
          || !Number.isFinite(result.test_accuracy) || result.test_accuracy < 0 || result.test_accuracy > 1)) {
        throw new Error("The local worker returned invalid comparison results.");
      }
      setResults(output.result.results);
      setGridBounds(output.result.grid_bounds);
      setArtifactContext({
        runId: run.requestId,
        createdAt: new Date().toISOString(),
        config: { ...request, configs: configs.map((config) => ({ ...config })) },
        provenance: output.artifactProvenance,
        engineId: output.engineId,
        executionMode: output.executionMode,
        results: output.result,
      });
      setLocalMessage(output.executionMode === "recorded-replay"
        ? `Exact comparison result replayed from ${output.artifactProvenance.source_run_id} · original seed ${output.provenance.seed}. No fit ran.`
        : `One stratified 80/20 holdout · seed ${output.provenance.seed} · ${output.result.n_samples} rows · Pyodide on this device.`);
    } catch (cause) {
      if (!(cause instanceof DOMException && cause.name === "AbortError")) {
        setError(cause instanceof Error ? cause.message : String(cause));
      }
    } finally {
      if (activeId !== null) setRunHandle(null);
      setLoading(false);
    }
  }, [algorithm, datasetName, noise, nSamples, presets, runLocalExperiment]);

  const runServerComparison = useCallback(async () => {
    if (!presets) return;
    setLoading(true);
    setError(null);
    setResults([]);
    setArtifactContext(null);
    setLocalMessage("Running the explicitly selected legacy FastAPI comparison…");
    try {
      const configs = presets.values.map((value) => ({ [presets.name]: value }));
      const data = await compareOnServer({ algorithm, dataset_name: datasetName, configs, noise, n_samples: nSamples, resolution: 80 });
      setResults(data.results);
      setGridBounds(data.grid_bounds);
      setLocalMessage("Existing FastAPI comparison path selected explicitly.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Failed to compare");
    } finally { setLoading(false); }
  }, [algorithm, datasetName, noise, nSamples, presets]);

  const exportRun = useCallback(async () => {
    if (!artifactContext) return;
    try {
      const envelope = await createRunArtifactEnvelope({
        run_id: artifactContext.runId,
        module_id: "classical-ml-workspace",
        execution_mode: artifactContext.executionMode,
        created_at: artifactContext.createdAt,
        engine_id: artifactContext.engineId,
        config_field: "config",
        provenance: artifactContext.provenance,
        payload: { config: artifactContext.config, result: artifactContext.results },
      });
      downloadRunArtifactJson(`confluence-hyperparameter-comparison-${artifactContext.runId}.json`, envelope);
      setLocalMessage(artifactContext.executionMode === "recorded-replay"
        ? "Checksummed comparison replay artifact downloaded with its source run provenance."
        : "Checksummed local comparison artifact downloaded with its exact configuration and worker provenance.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The comparison artifact could not be exported.");
    }
  }, [artifactContext]);

  if (!presets) {
    return (
      <div className="space-y-4">
        <h3 className="text-sm font-medium text-foreground">Hyperparameter Comparison</h3>
        <p className="text-xs text-muted-foreground">No presets available for {algorithm}. Try Decision Tree, KNN, or SVM.</p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium text-foreground">Hyperparameter Comparison</h3>
        <div className="flex gap-2">
          <button onClick={runComparison} disabled={loading}
            className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50">
            {loading ? "Running in Pyodide…" : "Compare in browser (Pyodide)"}
          </button>
          <button onClick={runServerComparison} disabled={loading}
            className="px-3 py-1.5 rounded-md border border-border text-xs disabled:opacity-50">Run legacy FastAPI comparison</button>
          {artifactContext && <button type="button" onClick={() => void exportRun()} className="px-3 py-1.5 rounded-md border border-border text-xs">Export local run JSON</button>}
          {runHandle !== null && <button onClick={() => { cancelLocalExperiment(runHandle); setRunHandle(null); setLoading(false); }} className="px-3 py-1.5 rounded-md border border-border text-xs">Cancel</button>}
        </div>
      </div>

      <p className="text-[10px] text-muted-foreground">Comparing {presets.name}: {presets.name === "n_estimators" ? "1, 10, 50, 100 locally (server presets also include 200)" : presets.values.join(", ")}.</p>
      <p className="text-[10px] text-muted-foreground">Browser comparisons execute through Pyodide. The legacy FastAPI request runs only when selected; a local failure never switches to the server.</p>
      {error && <div className="text-xs text-red-500">{error}</div>}
      {localMessage && <p className="text-[10px] text-muted-foreground">{localMessage}</p>}

      {results.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {results.map((result, i) => (
            <div key={i} className="border border-border rounded-lg p-2 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono font-semibold">{result.config_label}</span>
                <span className={`text-[10px] px-1.5 py-0.5 rounded ${
                  result.gap < 0.05 ? "bg-green-100 text-green-700 dark:bg-green-900 dark:text-green-300" :
                  result.gap < 0.15 ? "bg-yellow-100 text-yellow-700 dark:bg-yellow-900 dark:text-yellow-300" :
                  "bg-red-100 text-red-700 dark:bg-red-900 dark:text-red-300"
                }`}>
                  {result.gap < 0.05 ? "Good fit" : result.gap < 0.15 ? "Slight overfit" : "Overfitting"}
                </span>
              </div>
              <div className="aspect-square bg-secondary/20 rounded overflow-hidden">
                <HeatmapCanvas grid={result.grid} contourLines={result.contour_lines}
                  points={{ X: [], y: [] }} gridBounds={gridBounds} width={200} height={200} />
              </div>
              <div className="flex gap-2 text-[10px]">
                <span className="text-muted-foreground">Train: <span className="font-mono">{(result.train_accuracy * 100).toFixed(1)}%</span></span>
                <span className="text-muted-foreground">Test: <span className="font-mono">{(result.test_accuracy * 100).toFixed(1)}%</span></span>
                <span className="text-muted-foreground">Gap: <span className="font-mono">{(result.gap * 100).toFixed(1)}%</span></span>
              </div>
            </div>
          ))}
        </div>
      )}

      {results.length > 0 && (
        <div className="border border-border rounded-lg p-3 text-xs">
          <div className="text-muted-foreground mb-2">Analysis:</div>
          <div className="space-y-1">
            {results.map((result, i) => (
              <div key={i} className="flex items-center gap-2">
                <span className="font-mono w-24">{result.config_label}</span>
                <div className="flex-1 h-2 bg-muted rounded-full overflow-hidden flex"><div className="h-full bg-green-500" style={{ width: `${result.test_accuracy * 100}%` }} /></div>
                <span className="font-mono w-14 text-right">{(result.test_accuracy * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
          <p className="text-muted-foreground mt-2">{results[results.length - 1].gap > 0.15
            ? "Higher values overfit — train accuracy is much higher than test. Consider simpler models."
            : "Good generalization — train and test accuracy are close across all configurations."}</p>
        </div>
      )}
    </div>
  );
}
