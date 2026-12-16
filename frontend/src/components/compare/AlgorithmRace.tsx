"use client";

import React, { useState, useRef, useEffect, useCallback } from "react";
import { HeatmapCanvas } from "@/components/canvas/HeatmapCanvas";
import { ALL_CLASSIFICATION_ALGORITHMS } from "./shared";
import { WS_URL } from "@confluence/app-core/config";
import type { LocalAlgorithmRaceRequest, LocalAlgorithmRaceResult } from "@confluence/compute-core/local-ml";
import type { LocalAlgorithmRaceClassifier } from "@confluence/compute-core/local-classifier-capabilities";
import type { CoordinatedLocalRun } from "@confluence/compute-core/pyodide-run-coordinator";
import { CLASS_COLOR_HEX } from "@confluence/visualization/colors";
import { createRunArtifactEnvelope, downloadRunArtifactJson } from "@confluence/schemas/run-artifact-envelope";

interface AlgorithmRaceProps {
  datasetName: string;
  noise: number;
  nSamples: number;
  localFirstMode?: boolean;
  runLocalExperiment: <T>(request: Record<string, unknown>, onProgress: (message: string) => void) => CoordinatedLocalRun<T>;
  cancelLocalExperiment: (runHandle: number | string | null) => void;
}

interface RaceResult {
  algorithm: string;
  grid: number[][];
  accuracy: number;
  train_time: number;
  pred_time: number;
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  grid_kind?: "probability" | "predicted-class";
  class_count?: number;
  n_train?: number;
  n_test?: number;
}

const ALGO_LABELS: Record<string, string> = {
  "logistic-regression": "LR", knn: "KNN", "decision-tree": "DT", "rbf-svm": "SVM",
  "linear-svm": "Linear SVM", "poly-svm": "Polynomial SVM", "random-forest": "RF",
  "extra-trees": "Extra Trees", adaboost: "AdaBoost", "gradient-boosting": "GB",
  "gaussian-nb": "NB", qda: "QDA", mlp: "MLP", perceptron: "Perceptron",
};

const LOCAL_DATASETS = new Set(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]);
const LOCAL_ALGORITHMS = new Set(["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron", "mlp"]);

export function AlgorithmRace({ datasetName, noise, nSamples, localFirstMode = false, runLocalExperiment, cancelLocalExperiment }: AlgorithmRaceProps) {
  const [selected, setSelected] = useState<string[]>(["logistic-regression", "decision-tree", "random-forest", "rbf-svm"]);
  const [results, setResults] = useState<Record<string, RaceResult>>({});
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [localMessage, setLocalMessage] = useState("");
  const [artifactContext, setArtifactContext] = useState<{
    runId: string;
    createdAt: string;
    config: Record<string, unknown>;
    provenance: Record<string, unknown>;
    engineId: "PyodideEngine" | "ReplayEngine";
    executionMode: "live-local" | "recorded-replay";
    result: LocalAlgorithmRaceResult;
  } | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const localRequestRef = useRef<number | string | null>(null);

  const toggleAlgo = (algo: string) => {
    setSelected((prev) => prev.includes(algo)
      ? prev.filter((item) => item !== algo)
      : prev.length < 6 ? [...prev, algo] : prev);
  };

  const startServerRace = useCallback(() => {
    if (localRequestRef.current !== null) cancelLocalExperiment(localRequestRef.current);
    localRequestRef.current = null;
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    setResults({});
    setArtifactContext(null);
    setRunning(true);
    setError(null);
    setLocalMessage("Using the existing server race path.");
    const ws = new WebSocket(`${WS_URL}/api/compare/race`);
    wsRef.current = ws;
    ws.onopen = () => ws.send(JSON.stringify({
      algorithms: selected, dataset_name: datasetName, noise, n_samples: nSamples, resolution: 80,
    }));
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === "algorithm_done") setResults((prev) => ({ ...prev, [data.algorithm]: data.result }));
      else if (data.type === "race_complete") setRunning(false);
      else if (data.type === "error") { setError(data.message); setRunning(false); }
    };
    ws.onerror = () => { setError("Connection failed"); setRunning(false); };
    ws.onclose = () => setRunning(false);
  }, [selected, datasetName, noise, nSamples, cancelLocalExperiment]);

  const startLocalRace = useCallback(async () => {
    const mlpSelected = selected.includes("mlp");
    if (!LOCAL_DATASETS.has(datasetName) || selected.length < 2 || selected.length > 6
      || selected.some((algorithm) => !LOCAL_ALGORITHMS.has(algorithm)) || nSamples < 20 || nSamples > 400) {
      setError("Local Algorithm Race supports two to six bounded classifiers, nine seeded datasets and 20–400 rows. Unsupported inputs require the explicit server fallback.");
      return;
    }
    if (mlpSelected && nSamples > 250) {
      setError("Local MLP Algorithm Race is limited to 250 rows and a 40×40 grid; the worker also enforces a combined fit and prediction budget. Choose fewer rows or use the explicit server fallback.");
      return;
    }
    wsRef.current?.close();
    setResults({});
    setArtifactContext(null);
    setRunning(true);
    setError(null);
    setLocalMessage("Starting local Pyodide worker…");
    let requestId: number | string | null = null;
    try {
      const request: LocalAlgorithmRaceRequest = {
        operation: "algorithm-race", algorithms: selected as LocalAlgorithmRaceClassifier[],
        dataset_name: datasetName as LocalAlgorithmRaceRequest["dataset_name"],
        noise, n_samples: nSamples, resolution: 40,
      };
      const run = runLocalExperiment<LocalAlgorithmRaceResult>(request as unknown as Record<string, unknown>, setLocalMessage);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (localRequestRef.current !== requestId) return;
      const nextResults = output.result.results;
      if (!Array.isArray(nextResults) || nextResults.length !== selected.length
        || new Set(nextResults.map((result) => result.algorithm)).size !== selected.length
        || nextResults.some((result) => !selected.includes(result.algorithm) || !Number.isFinite(result.accuracy)
          || result.accuracy < 0 || result.accuracy > 1 || !Number.isFinite(result.train_time) || result.train_time < 0
          || !Number.isFinite(result.pred_time) || result.pred_time < 0 || !Array.isArray(result.grid)
          || result.grid.length !== output.result.resolution || result.grid.some((row) => row.length !== output.result.resolution
            || row.some((value) => !Number.isFinite(value))))) {
        throw new Error("The local worker returned invalid Algorithm Race results.");
      }
      setResults(Object.fromEntries(nextResults.map((result) => [result.algorithm, result])));
      setArtifactContext({
        runId: run.requestId,
        createdAt: new Date().toISOString(),
        config: { ...request, algorithms: [...request.algorithms] },
        provenance: output.artifactProvenance,
        engineId: output.engineId,
        executionMode: output.executionMode,
        result: output.result,
      });
      setLocalMessage(output.executionMode === "recorded-replay"
        ? `Exact race result replayed from ${output.artifactProvenance.source_run_id} · original seed ${output.provenance.seed}. No fit ran.`
        : `One stratified 80/20 holdout · seed ${output.provenance.seed} · measured on this device · Pyodide ${output.provenance.pyodide_version} · scikit-learn ${output.provenance.scikit_learn_version}.`);
    } catch (cause) {
      if (!(cause instanceof DOMException && cause.name === "AbortError")) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setRunning(false);
      }
    }
  }, [selected, datasetName, noise, nSamples, runLocalExperiment]);

  const cancelLocalRace = () => {
    if (localRequestRef.current !== null) cancelLocalExperiment(localRequestRef.current);
    localRequestRef.current = null;
    setRunning(false);
    setLocalMessage("Local race canceled.");
  };

  const startRace = useCallback(() => {
    if (localFirstMode) void startLocalRace();
    else startServerRace();
  }, [localFirstMode, startLocalRace, startServerRace]);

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
        payload: { config: artifactContext.config, result: artifactContext.result },
      });
      downloadRunArtifactJson(`confluence-algorithm-race-${artifactContext.runId}.json`, envelope);
      setLocalMessage(artifactContext.executionMode === "recorded-replay"
        ? "Checksummed race replay artifact downloaded with its source run provenance."
        : "Checksummed local race artifact downloaded with its exact configuration and worker provenance.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The race artifact could not be exported.");
    }
  }, [artifactContext]);

  useEffect(() => () => {
    wsRef.current?.close();
    if (localRequestRef.current !== null) cancelLocalExperiment(localRequestRef.current);
  }, [cancelLocalExperiment]);

  const sorted = Object.values(results).sort((a, b) => b.accuracy - a.accuracy);

  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium text-foreground">Algorithm Race</h3>
      <div className="flex flex-wrap gap-1">
        {ALL_CLASSIFICATION_ALGORITHMS.map((algo) => (
          <button key={algo} type="button" aria-pressed={selected.includes(algo)} onClick={() => toggleAlgo(algo)} disabled={running}
            className={`px-2 py-0.5 rounded text-[10px] font-medium transition-colors disabled:opacity-50 ${selected.includes(algo) ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground hover:bg-accent"}`}>
            {ALGO_LABELS[algo] || algo}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" onClick={startRace} disabled={running || selected.length < 2}
          className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50">
          {running ? "Racing…" : "Start Race"}
        </button>
        {localFirstMode && <button type="button" onClick={startServerRace} disabled={running} className="px-3 py-1.5 rounded-md border border-border text-xs">Use server fallback</button>}
        {artifactContext && <button type="button" onClick={() => void exportRun()} className="px-3 py-1.5 rounded-md border border-border text-xs">Export local run JSON</button>}
        {running && localRequestRef.current !== null && <button type="button" onClick={cancelLocalRace} className="px-3 py-1.5 rounded-md border border-border text-xs">Cancel local race</button>}
      </div>
      {localMessage && <p className="text-[10px] text-muted-foreground" role="status">{localMessage}</p>}
      {localFirstMode && <p className="text-[10px] text-muted-foreground">Local MLP reuses the shared 100-hidden-unit, 500-iteration estimator. It is bounded to 250 rows and a 40×40 grid, with an aggregate fit and prediction budget enforced before Pyodide loads.</p>}
      {localMessage && <p className="text-[10px] text-muted-foreground">Accuracy is one seeded holdout estimate, not a statistically stable ranking. Compare repeated cross-validation runs for stronger evidence.</p>}
      {error && <div className="text-xs text-destructive" role="alert">{error}</div>}

      {sorted.length > 0 && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {sorted.map((result, index) => (
              <div key={result.algorithm} className={`border rounded-lg p-2 space-y-1 ${index === 0 ? "border-primary ring-1 ring-primary/20" : "border-border"}`}>
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold">{ALGO_LABELS[result.algorithm] || result.algorithm}</span>
                  {index === 0 && <span className="text-[9px] px-1 rounded bg-primary/10 text-primary">Top holdout score</span>}
                </div>
                <div className="aspect-square bg-secondary/20 rounded overflow-hidden">
                  <HeatmapCanvas grid={result.grid} contourLines={[]} points={{ X: [], y: [] }} gridBounds={result.grid_bounds} width={150} height={150} ariaLabel={`${result.algorithm} fitted decision surface`} />
                </div>
                <p className="text-[10px] text-muted-foreground">
                  {result.grid_kind === "predicted-class"
                    ? <span className="flex flex-wrap gap-x-2">Predicted class: {Array.from({ length: result.class_count ?? 0 }, (_, classId) => <span key={classId} className="inline-flex items-center gap-1"><i aria-hidden="true" className="inline-block h-2 w-2 rounded-sm" style={{ backgroundColor: CLASS_COLOR_HEX[classId % CLASS_COLOR_HEX.length] }} />{classId}</span>)}</span>
                    : "Color shows fitted probability for class 1; the threshold is 0.5."}
                </p>
                <div className="text-[10px] space-y-0.5">
                  <div className="flex justify-between"><span className="text-muted-foreground">Holdout accuracy ({result.n_test ?? "test"} rows)</span><span className="font-mono font-semibold">{(result.accuracy * 100).toFixed(1)}%</span></div>
                  <div className="flex justify-between"><span className="text-muted-foreground">Fit time on current runtime</span><span className="font-mono">{result.train_time.toFixed(3)}s</span></div>
                  <div className="flex justify-between"><span className="text-muted-foreground">Test prediction time</span><span className="font-mono">{(result.pred_time * 1000).toFixed(1)}ms</span></div>
                </div>
              </div>
            ))}
          </div>
          <div className="border border-border rounded-lg p-3 text-xs">
            <div className="text-muted-foreground mb-2">Holdout comparison · larger accuracy is higher on this split</div>
            <div className="space-y-1">
              {sorted.map((result, index) => (
                <div key={result.algorithm} className="flex items-center gap-2">
                  <span className="w-4 text-muted-foreground">{index + 1}.</span>
                  <span className="w-20 font-mono">{ALGO_LABELS[result.algorithm] || result.algorithm}</span>
                  <div className="flex-1 h-2 bg-muted rounded-full overflow-hidden" aria-label={`Holdout accuracy ${(result.accuracy * 100).toFixed(1)} percent`}>
                    <div className={`h-full rounded-full ${index === 0 ? "bg-primary" : "bg-muted-foreground/30"}`} style={{ width: `${result.accuracy * 100}%` }} />
                  </div>
                  <span className="font-mono w-14 text-right">{(result.accuracy * 100).toFixed(1)}%</span>
                  <span className="font-mono w-14 text-right text-muted-foreground">{result.train_time.toFixed(3)}s</span>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
