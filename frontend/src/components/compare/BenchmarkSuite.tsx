"use client";

import React, { useState, useCallback } from "react";
import { runBenchmark as runServerBenchmark, type BenchmarkResult, ALL_CLASSIFICATION_ALGORITHMS, DEFAULT_DATASETS } from "./shared";
import type { LocalBenchmarkSuiteRequest, LocalBenchmarkSuiteResult } from "@confluence/compute-core/local-ml";
import type { CoordinatedLocalRun } from "@confluence/compute-core/pyodide-run-coordinator";
import { createRunArtifactEnvelope, downloadRunArtifactJson } from "@confluence/schemas/run-artifact-envelope";

interface BenchmarkSuiteProps {
  runLocalExperiment: <T>(request: Record<string, unknown>, onProgress: (message: string) => void) => CoordinatedLocalRun<T>;
  cancelLocalExperiment: (runHandle: number | string | null) => void;
}

const LOCAL_DATASETS = new Set(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"]);
const LOCAL_ALGORITHMS = new Set(["logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm", "poly-svm", "random-forest", "extra-trees", "adaboost", "gradient-boosting", "gaussian-nb", "qda", "perceptron", "mlp"]);
type DisplayBenchmarkResult = Omit<BenchmarkResult, "accuracy" | "train_time" | "pred_time" | "peak_memory_kb" | "error"> & {
  accuracy: number | null;
  train_time: number | null;
  pred_time: number | null;
  peak_memory_kb: number | null;
  n_train?: number;
  n_test?: number;
  random_state?: number;
  error?: string | null;
};

export function BenchmarkSuite({ runLocalExperiment, cancelLocalExperiment }: BenchmarkSuiteProps) {
  const [selectedAlgos, setSelectedAlgos] = useState<string[]>(["logistic-regression", "decision-tree", "random-forest", "rbf-svm"]);
  const [selectedDatasets, setSelectedDatasets] = useState<string[]>(["blobs", "moons", "iris"]);
  const [nSamples, setNSamples] = useState(300);
  const [results, setResults] = useState<DisplayBenchmarkResult[]>([]);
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
    results: LocalBenchmarkSuiteResult;
  } | null>(null);

  const toggleAlgo = (algo: string) => {
    const adding = !selectedAlgos.includes(algo);
    if (adding && selectedAlgos.length >= 6) return;
    if (adding && algo === "mlp") {
      // Keep the controlled input valid as soon as the stricter model cap applies.
      setNSamples((current) => Math.min(current, 250));
      setError(null);
    }
    setSelectedAlgos((prev) => prev.includes(algo) ? prev.filter((a) => a !== algo) : prev.length < 6 ? [...prev, algo] : prev);
  };

  const toggleDataset = (ds: string) => {
    setSelectedDatasets((prev) => prev.includes(ds) ? prev.filter((d) => d !== ds) : [...prev, ds]);
  };

  const startBenchmark = useCallback(async () => {
    if (selectedAlgos.includes("mlp") && nSamples > 250) {
      setError("MLP local runs are limited to 250 rows per dataset. Lower the sample count or remove MLP.");
      return;
    }
    if (selectedAlgos.length < 2 || selectedAlgos.length > 6 || selectedDatasets.length < 1 || selectedDatasets.length > 4
      || selectedAlgos.some((algo) => !LOCAL_ALGORITHMS.has(algo)) || selectedDatasets.some((dataset) => !LOCAL_DATASETS.has(dataset))
      || !Number.isInteger(nSamples) || nSamples < 60 || nSamples > 400) {
      setError("Local Benchmark supports two to six bounded classifiers across one to four bundled datasets. Select the legacy FastAPI option explicitly for other selections.");
      return;
    }
    setLoading(true);
    setError(null);
    setResults([]);
    setArtifactContext(null);
    setLocalMessage("Starting local Pyodide worker…");
    let activeId: number | string | null = null;
    try {
      const request: LocalBenchmarkSuiteRequest = {
        operation: "benchmark-suite",
        algorithms: selectedAlgos,
        datasets: selectedDatasets,
        n_samples: nSamples,
        noise: 0.5,
      };
      const run = runLocalExperiment<LocalBenchmarkSuiteResult>(request as unknown as Record<string, unknown>, setLocalMessage);
      activeId = run.requestId;
      setRunHandle(activeId);
      const output = await run.promise;
      if (!Array.isArray(output.result.results) || output.result.results.length !== selectedAlgos.length * selectedDatasets.length
        || output.result.results.some((r) => !selectedAlgos.includes(r.algorithm) || !selectedDatasets.includes(r.dataset)
          || (r.accuracy !== null && (!Number.isFinite(r.accuracy) || r.accuracy < 0 || r.accuracy > 1))
          || (r.train_time !== null && (!Number.isFinite(r.train_time) || r.train_time < 0)))) {
        throw new Error("The local worker returned invalid Benchmark results.");
      }
      setResults(output.result.results);
      setArtifactContext({
        runId: run.requestId,
        createdAt: new Date().toISOString(),
        config: {
          operation: "benchmark-suite",
          algorithms: [...selectedAlgos],
          datasets: [...selectedDatasets],
          n_samples: nSamples,
          noise: 0.5,
        },
        provenance: output.artifactProvenance,
        engineId: output.engineId,
        executionMode: output.executionMode,
        results: output.result,
      });
      setLocalMessage(output.executionMode === "recorded-replay"
        ? `Exact benchmark result replayed from ${output.artifactProvenance.source_run_id} · original seed ${output.provenance.seed}. No fit ran.`
        : `One stratified 80/20 holdout per dataset · ${nSamples} requested rows per dataset · seed ${output.provenance.seed} · measured on this device · memory is not measured in Pyodide.`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Benchmark failed");
    } finally {
      if (activeId !== null) setRunHandle(null);
      setLoading(false);
    }
  }, [selectedAlgos, selectedDatasets, nSamples, runLocalExperiment, runHandle]);

  const startServerBenchmark = useCallback(async () => {
    setLoading(true);
    setError(null);
    setResults([]);
    setArtifactContext(null);
    setLocalMessage("Running the explicitly selected legacy FastAPI benchmark…");
    try {
      const data = await runServerBenchmark({ algorithms: selectedAlgos, datasets: selectedDatasets, n_samples: nSamples, noise: 0.5 });
      setResults(data.results);
      setLocalMessage("Existing FastAPI benchmark path selected explicitly.");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Server benchmark failed");
    } finally { setLoading(false); }
  }, [selectedAlgos, selectedDatasets, nSamples]);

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
      downloadRunArtifactJson(`confluence-benchmark-${artifactContext.runId}.json`, envelope);
      setLocalMessage(artifactContext.executionMode === "recorded-replay"
        ? "Checksummed benchmark replay artifact downloaded with its source run provenance."
        : "Checksummed local benchmark artifact downloaded with its exact configuration and worker provenance.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The benchmark artifact could not be exported.");
    }
  }, [artifactContext]);

  const algoLabels: Record<string, string> = {
    "logistic-regression": "LR", "knn": "KNN", "decision-tree": "DT", "rbf-svm": "SVM (RBF)",
    "linear-svm": "SVM (linear)", "poly-svm": "SVM (poly)", "random-forest": "RF",
    "extra-trees": "Extra Trees", "adaboost": "AdaBoost", "gradient-boosting": "GB",
    "gaussian-nb": "NB", "qda": "QDA", "perceptron": "Perceptron", "mlp": "MLP",
  };

  const algoScores: Record<string, number> = {};
  const algoTimes: Record<string, number> = {};
  const algoScoreCounts: Record<string, number> = {};
  for (const r of results) {
    if (!(r.algorithm in algoScores)) { algoScores[r.algorithm] = 0; algoTimes[r.algorithm] = 0; algoScoreCounts[r.algorithm] = 0; }
    if (r.accuracy !== null) {
      algoScores[r.algorithm] += r.accuracy;
      algoScoreCounts[r.algorithm] += 1;
    }
    algoTimes[r.algorithm] += r.train_time ?? 0;
  }
  const averageScore = (algorithm: string) => algoScoreCounts[algorithm] ? algoScores[algorithm] / algoScoreCounts[algorithm] : -1;
  const rankedAlgos = Object.keys(algoScores).sort((a, b) => averageScore(b) - averageScore(a));
  const speedRankedAlgos = [...rankedAlgos].sort((a, b) => algoTimes[a] - algoTimes[b]);

  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium text-foreground">Benchmark Suite</h3>

      <div className="space-y-2">
        <div className="text-[10px] text-muted-foreground">Algorithms:</div>
        <div className="flex flex-wrap gap-1">
          {ALL_CLASSIFICATION_ALGORITHMS.map((algo) => (
            <button key={algo} onClick={() => toggleAlgo(algo)} disabled={loading || (!selectedAlgos.includes(algo) && selectedAlgos.length >= 6)}
              className={`px-2 py-0.5 rounded text-[10px] font-medium transition-colors ${
                selectedAlgos.includes(algo) ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground hover:bg-accent"
              }`}>
              {algoLabels[algo] || algo}
            </button>
          ))}
        </div>
      </div>

      <div className="space-y-2">
        <div className="text-[10px] text-muted-foreground">Datasets:</div>
        <div className="flex flex-wrap gap-1">
          {DEFAULT_DATASETS.map((ds) => (
            <button key={ds} onClick={() => toggleDataset(ds)} disabled={loading || (!selectedDatasets.includes(ds) && selectedDatasets.length >= 4)}
              className={`px-2 py-0.5 rounded text-[10px] font-medium transition-colors ${
                selectedDatasets.includes(ds) ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground hover:bg-accent"
              }`}>
              {ds}
            </button>
          ))}
        </div>
      </div>

      <div className="max-w-xs space-y-1">
        <label htmlFor="benchmark-sample-count" className="text-[10px] text-muted-foreground">Rows per dataset</label>
        <input
          id="benchmark-sample-count"
          type="number"
          min={60}
          max={selectedAlgos.includes("mlp") ? 250 : 400}
          step={10}
          value={nSamples}
          onChange={(event) => setNSamples(Number(event.target.value))}
          disabled={loading}
          aria-describedby="benchmark-sample-help"
          className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
        />
        <p id="benchmark-sample-help" className="text-[10px] leading-4 text-muted-foreground">
          Every selected model uses the same seeded dataset rows. Local runs allow 60–400 rows; selecting MLP limits the count to 250 rows per dataset. SVM probability fitting and ensembles use higher work multipliers, so the worker may require fewer rows, datasets, or models to stay within budget.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
      <button onClick={startBenchmark} disabled={loading || selectedAlgos.length < 2 || selectedDatasets.length === 0}
        className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50">
        {loading ? "Running in Pyodide…" : "Run in browser (Pyodide)"}
      </button>
      <button onClick={startServerBenchmark} disabled={loading || selectedAlgos.length === 0 || selectedDatasets.length === 0}
        className="px-3 py-1.5 rounded-md border border-border text-xs font-medium hover:bg-accent disabled:opacity-50">Run legacy FastAPI benchmark</button>
      {artifactContext && <button type="button" onClick={() => void exportRun()} className="px-3 py-1.5 rounded-md border border-border text-xs font-medium hover:bg-accent">Export local run JSON</button>}
      {runHandle !== null && <button onClick={() => { cancelLocalExperiment(runHandle); setRunHandle(null); setLoading(false); }} className="px-3 py-1.5 rounded-md border border-border text-xs">Cancel local run</button>}
      </div>

      {error && <div className="text-xs text-red-500">{error}</div>}
      <p className="text-[10px] text-muted-foreground">Browser runs execute through Pyodide. The legacy FastAPI request runs only when selected; a local failure never switches to the server.</p>
      {localMessage && <div className="text-[10px] text-muted-foreground">{localMessage}</div>}

      {results.length > 0 && (
        <>
          {/* Accuracy Heatmap */}
          <div className="border border-border rounded-lg p-3 overflow-x-auto">
            <div className="text-[10px] text-muted-foreground mb-2">Accuracy Heatmap</div>
            <table className="text-xs font-mono w-full">
              <thead>
                <tr>
                  <th className="px-2 py-1 text-left"></th>
                  {selectedDatasets.map((ds) => (
                    <th key={ds} className="px-2 py-1 text-muted-foreground">{ds}</th>
                  ))}
                  <th className="px-2 py-1 text-muted-foreground">Avg</th>
                </tr>
              </thead>
              <tbody>
                {rankedAlgos.map((algo) => {
                  const avg = averageScore(algo);
                  return (
                    <tr key={algo}>
                      <td className="px-2 py-1 font-semibold">{algoLabels[algo]}</td>
                      {selectedDatasets.map((ds) => {
                        const r = results.find((x) => x.algorithm === algo && x.dataset === ds);
                        const acc = r?.accuracy ?? 0;
                        const intensity = acc;
                        return (
                          <td key={ds} title={r?.error ?? undefined} aria-label={r?.error ? `${algo} on ${ds} failed: ${r.error}` : undefined} className="px-2 py-1 text-center"
                            style={{ backgroundColor: `rgba(59, 130, 246, ${intensity * 0.5})` }}>
                            {r?.error ? "Error" : r?.accuracy != null ? `${(acc * 100).toFixed(0)}%` : "-"}
                          </td>
                        );
                      })}
                      <td className="px-2 py-1 font-semibold">{avg < 0 ? "—" : `${(avg * 100).toFixed(1)}%`}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Speed Ranking */}
          <div className="border border-border rounded-lg p-3 text-xs">
            <div className="text-muted-foreground mb-2">Speed Ranking (train time):</div>
            <div className="space-y-1">
              {speedRankedAlgos.map((algo, i) => (
                <div key={algo} className="flex items-center gap-2">
                  <span className="w-4 text-muted-foreground">{i + 1}.</span>
                  <span className="w-12 font-mono">{algoLabels[algo]}</span>
                  <div className="flex-1 h-2 bg-muted rounded-full overflow-hidden">
                    <div className="h-full bg-blue-500 rounded-full"
                      style={{ width: `${Math.min(100, (algoTimes[algo] / Math.max(...Object.values(algoTimes))) * 100)}%` }} />
                  </div>
                  <span className="font-mono w-16 text-right">{algoTimes[algo].toFixed(3)}s</span>
                </div>
              ))}
            </div>
          </div>

          {/* Composite Leaderboard */}
          <div className="border border-border rounded-lg p-3 text-xs">
            <div className="text-muted-foreground mb-2">Overall Leaderboard (by avg accuracy):</div>
            <div className="space-y-1">
              {rankedAlgos.map((algo, i) => {
                const avg = averageScore(algo);
                return (
                  <div key={algo} className={`flex items-center gap-2 px-2 py-1 rounded ${i === 0 ? "bg-primary/5" : ""}`}>
                    <span className="w-4 font-semibold">{i + 1}.</span>
                    <span className="w-12 font-mono font-semibold">{algoLabels[algo]}</span>
                    <div className="flex-1 h-2 bg-muted rounded-full overflow-hidden">
                      <div className={`h-full rounded-full ${i === 0 ? "bg-primary" : "bg-muted-foreground/30"}`}
                        style={{ width: `${Math.max(0, avg) * 100}%` }} />
                    </div>
                    <span className="font-mono w-14 text-right">{avg < 0 ? "—" : `${(avg * 100).toFixed(1)}%`}</span>
                    <span className="font-mono w-14 text-right text-muted-foreground">{algoTimes[algo].toFixed(3)}s</span>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
