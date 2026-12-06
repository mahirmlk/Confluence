"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { LocalMlWorkerClient, type LocalPipelineRequest, type LocalPipelineResult } from "@/lib/compute/local-ml";
import { ComputeEngineRegistry, createLocalExperimentIdentity, PyodideEngine } from "@/lib/compute/experiment-engine";
import { probeLocalRuntime } from "@/lib/compute/local-runtime-probe";
import type { LocalRuntimeProvenance, ReplayRuntimeProvenance } from "@/lib/compute/worker-contract";
import { compareShiftHoldouts } from "@/lib/compute/robustness-metrics";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@/lib/compute/experiment-engine";

type Draft = Omit<LocalPipelineRequest, "operation" | "random_state">;
const DEFAULT: Draft = {
  dataset_kind: "signal", n_samples: 320, n_features: 24, scaler: "standard",
  select_features: 8, pca_components: 0, classifier: "logistic-regression",
  hyperparameters: { C: 1 }, leakage: false,
};

const EXPLANATIONS: Record<string, string> = {
  dataset: "Generated numeric and categorical rows with actual missing cells.",
  split: "Stratified on target labels only; no transformation is fit here.",
  preprocess: "Training-fit median/mode imputation, numeric scaling, and one-hot categorical encoding.",
  select: "SelectKBest learns columns using ANOVA F scores and training labels.",
  pca: "Optional PCA compresses the selected training representation.",
  model: "The selected scikit-learn classifier is fit on training rows only.",
  evaluation: "Metrics use the untouched holdout and actual returned class scores.",
};

function HistogramPair({ result }: { result: LocalPipelineResult }) {
  const summaries = [
    { title: "Before · training rows", value: result.preprocess_distribution.before, color: "#64748b" },
    { title: "After impute + scale · training rows", value: result.preprocess_distribution.after, color: "#0f766e" },
  ];
  return <div className="grid gap-3 md:grid-cols-2">{summaries.map(({ title, value, color }) => {
    const max = Math.max(1, ...value.counts);
    const barWidth = 240 / value.counts.length;
    return <figure key={title} className="rounded-lg border border-border bg-background p-2">
      <figcaption className="mb-2 text-[11px] font-semibold">{title}</figcaption>
      <svg viewBox="0 0 280 128" className="w-full" role="img" aria-label={title + " histogram for " + result.preprocess_distribution.feature}>
        {[0, 0.5, 1].map((fraction) => {
          const y = 12 + (1 - fraction) * 84;
          return <g key={fraction}><line x1="25" x2="265" y1={y} y2={y} stroke="currentColor" opacity="0.12" /><text x="20" y={y + 3} textAnchor="end" fontSize="8" fill="currentColor">{Math.round(max * fraction)}</text></g>;
        })}
        {value.counts.map((count, index) => {
          const height = 84 * count / max;
          return <rect key={index} className="pipeline-bar-reveal" style={{ animationDelay: `${index * 35}ms` }} x={26 + index * barWidth} y={96 - height} width={barWidth - 2} height={height} fill={color}><title>{"Bin " + (index + 1) + ": " + count + " training rows"}</title></rect>;
        })}
        <text x="25" y="119" fontSize="8" fill="currentColor">{value.edges[0]?.toFixed(2)}</text>
        <text x="265" y="119" textAnchor="end" fontSize="8" fill="currentColor">{value.edges.at(-1)?.toFixed(2)}</text>
      </svg>
      <p className="text-[10px] text-muted-foreground">n={value.count} · mean {value.mean.toFixed(3)} · SD {value.std.toFixed(3)}</p>
    </figure>;
  })}</div>;
}

function SampleTable({ columns, rows, title }: { columns: string[]; rows: (string | number | null)[][]; title: string }) {
  const visible = columns.slice(0, 7);
  return <div className="overflow-x-auto rounded-lg border border-border"><table className="min-w-full text-[10px]">
    <caption className="sr-only">{title}</caption><thead><tr>{visible.map((name) => <th key={name} scope="col" className="px-2 py-2 text-right first:text-left">{name}</th>)}</tr></thead>
    <tbody>{rows.map((row, r) => <tr key={r} className="border-t border-border/70">{row.slice(0, visible.length).map((item, c) => <td key={c} className="px-2 py-1.5 text-right font-mono first:text-left">{item === null ? <span className="text-amber-700 dark:text-amber-300">missing</span> : typeof item === "number" ? item.toFixed(3) : item}</td>)}</tr>)}</tbody>
    </table>{columns.length > visible.length && <p className="border-t border-border/70 px-2 py-1 text-[10px] text-muted-foreground">Showing {visible.length} of {columns.length} columns.</p>}</div>;
}

function ConfusionMatrix({ label, matrix }: { label: string; matrix: number[][] }) {
  return <div className="mt-3 overflow-x-auto"><table className="w-full max-w-xs text-[10px]">
    <caption className="pb-1 text-left text-[10px] font-medium">{label} confusion matrix · rows = observed, columns = predicted</caption>
    <thead><tr><th scope="col" className="p-1 text-left">Observed ↓ / Predicted →</th><th scope="col" className="p-1">0</th><th scope="col" className="p-1">1</th></tr></thead>
    <tbody>{matrix.map((row, index) => <tr key={index} className="border-t border-border/70"><th scope="row" className="p-1 text-left">{index}</th>{row.map((count, column) => <td key={column} className="p-1 text-center font-mono">{count}</td>)}</tr>)}</tbody>
  </table></div>;
}

export default function PipelineLab() {
  const [draft, setDraft] = useState<Draft>(DEFAULT);
  const [result, setResult] = useState<LocalPipelineResult | null>(null);
  const [provenance, setProvenance] = useState<LocalRuntimeProvenance | ReplayRuntimeProvenance | null>(null);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [loading, setLoading] = useState(false);
  const [threshold, setThreshold] = useState(0.5);
  const worker = useRef<LocalMlWorkerClient | null>(null);
  const engineRef = useRef<PyodideEngine | null>(null);
  const runIdRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const generationRef = useRef(0);
  const stale = Boolean(result && JSON.stringify(result.config) !== JSON.stringify({ ...draft, random_state: 42 }));
  const rates = result ? compareShiftHoldouts(result.train_metrics.scores, result.test_metrics.scores, threshold) : null;

  useEffect(() => () => { generationRef.current++; abortRef.current?.abort(); worker.current?.dispose(); }, []);
  const update = <K extends keyof Draft>(key: K, value: Draft[K]) => setDraft((current) => {
    const next: Draft = { ...current, [key]: value };
    if (key === "select_features") next.pca_components = Math.min(current.pca_components, value as number);
    return next;
  });
  const setClassifier = (classifier: Draft["classifier"]) => setDraft((current) => {
    const hyperparameters: Record<string, number> = classifier === "logistic-regression" ? { C: 1 }
      : classifier === "decision-tree" ? { max_depth: 5 } : { n_estimators: 50 };
    return { ...current, classifier, hyperparameters };
  });

  const run = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (loading) return;
    const generation = ++generationRef.current;
    setResult(null); setProvenance(null); setError(""); setComputeEstimate(null); setLoading(true); setProgress("Preparing the local pipeline…");
    let runId: string | null = null;
    let controller: AbortController | null = null;
    try {
      const client = worker.current ?? (worker.current = new LocalMlWorkerClient());
      const engine = new PyodideEngine(client);
      engineRef.current = engine;
      const registry = new ComputeEngineRegistry();
      registry.register(engine);
      const request: LocalPipelineRequest = { operation: "pipeline", ...draft, random_state: 42 };
      runId = createLocalExperimentIdentity("pipeline");
      runIdRef.current = runId;
      const attemptId = createLocalExperimentIdentity("attempt");
      controller = new AbortController();
      abortRef.current = controller;
      const experiment = {
        moduleId: "pipeline-engineering",
        runId,
        attemptId,
        request: request as unknown as Record<string, unknown>,
        preference: "local-only" as const,
      };
      const probe = await probeLocalRuntime();
      const route = await registry.route(experiment, {
        javascript: typeof window !== "undefined",
        worker: typeof Worker !== "undefined" && probe.workerReady,
        webAssembly: typeof WebAssembly !== "undefined" && probe.webassemblyReady,
        pyodideProbePassed: true,
      });
      if (!route.engine) throw new Error(route.support.reason);
      const estimate = await route.engine.estimate(experiment);
      if (generation === generationRef.current) {
        setComputeEstimate(estimate);
        setProgress(`The worker will enforce local command bounds; runtime and memory are not measured. ${estimate.explanation}`);
      }
      let outputResult: LocalPipelineResult | null = null;
      let outputProvenance: LocalRuntimeProvenance | ReplayRuntimeProvenance | null = null;
      for await (const event of route.engine.execute(experiment, controller.signal)) {
        if (generation !== generationRef.current) continue;
        if (event.type === "queued" || event.type === "progress") setProgress(event.message);
        if (event.type === "result") {
          outputResult = event.result as unknown as LocalPipelineResult;
          if (event.source === "ReplayEngine" || event.source === "Pyodide Web Worker") outputProvenance = event.provenance;
          else throw new Error(`Pipeline Engine returned unexpected provenance from ${event.source}.`);
          setProgress(event.source === "ReplayEngine"
            ? "Replayed the exact result from an earlier local run; no new Pyodide scientific computation ran."
            : "Measured locally. Fitted rows and transformed examples are shown below.");
        }
        if (event.type === "error") throw new Error(event.message);
        if (event.type === "canceled") throw new DOMException("Local computation canceled", "AbortError");
      }
      if (!outputResult || !outputProvenance) throw new Error("The local engine finished without a pipeline result event.");
      if (generation === generationRef.current) {
        setResult(outputResult); setProvenance(outputProvenance);
      }
    } catch (runError) {
      if (!(runError instanceof DOMException && runError.name === "AbortError") && generation === generationRef.current) setError(runError instanceof Error ? runError.message : String(runError));
    } finally {
      if (runId === null || runIdRef.current === runId) runIdRef.current = null;
      if (abortRef.current === controller) abortRef.current = null;
      if (generation === generationRef.current) setLoading(false);
    }
  };

  const cancel = () => {
    generationRef.current++;
    const runId = runIdRef.current;
    abortRef.current?.abort();
    if (runId !== null) void engineRef.current?.cancel(runId);
    runIdRef.current = null; abortRef.current = null; setLoading(false); setProgress("Canceled locally; the active local worker was stopped.");
  };
  const reset = () => {
    const runId = runIdRef.current;
    abortRef.current?.abort();
    if (runId !== null) void engineRef.current?.cancel(runId);
    generationRef.current++; runIdRef.current = null; abortRef.current = null; setDraft(DEFAULT); setResult(null); setProvenance(null); setError(""); setProgress(""); setLoading(false); setThreshold(0.5);
  };
  const downloadCode = () => {
    if (!result) return;
    const url = URL.createObjectURL(new Blob([result.python_example], { type: "text/x-python;charset=utf-8" }));
    const link = document.createElement("a"); link.href = url; link.download = result.config.leakage ? "confluence-leakage-example.py" : "confluence-pipeline.py"; link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const maxSelected = draft.n_features + 4;
  const classes = useMemo(() => result?.input_schema.class_counts ?? [], [result]);

  return <div className="mx-auto w-full max-w-7xl px-4 pb-20 pt-28 sm:px-6 lg:px-8">
    <header className="mb-8 max-w-3xl">
      <Link href="/app" className="text-xs font-medium text-primary hover:underline">← Back to the ML visualizer</Link>
      <p className="mt-5 font-mono text-[10px] uppercase tracking-[0.2em] text-primary">ML-01 · ML-03 · local computation</p>
      <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">Pipeline engineering</h1>
      <p className="mt-3 max-w-2xl text-sm leading-6 text-muted-foreground">Compose imputation, scaling, categorical encoding, feature selection and optional PCA. Inspect fit scope and transformed rows, then compare an intentionally leaked version in an isolated lesson.</p>
    </header>

    <div className="grid items-start gap-6 xl:grid-cols-[330px_minmax(0,1fr)]">
      <form onSubmit={run} className="space-y-5 rounded-xl border border-border bg-card p-4 shadow-sm" aria-labelledby="pipeline-controls-title">
        <div className="flex items-center justify-between"><h2 id="pipeline-controls-title" className="text-sm font-semibold">Pipeline controls</h2><button type="button" onClick={reset} className="text-xs text-muted-foreground underline underline-offset-2">Reset</button></div>
        <label className="block text-xs text-muted-foreground">Dataset preset<select value={draft.dataset_kind} onChange={(e) => update("dataset_kind", e.target.value as Draft["dataset_kind"])} className="mt-1 min-h-10 w-full rounded-md border border-border bg-background px-2 text-foreground"><option value="signal">Signal + noise features</option><option value="null">No true feature signal</option></select></label>
        <label className="block text-xs text-muted-foreground">Rows · {draft.n_samples}<input type="range" min="120" max="1000" step="40" value={draft.n_samples} onChange={(e) => update("n_samples", Number(e.target.value))} className="mt-2 w-full accent-primary" /></label>
        <label className="block text-xs text-muted-foreground">Numeric features · {draft.n_features}<input type="range" min="8" max="64" step="4" value={draft.n_features} onChange={(e) => update("n_features", Number(e.target.value))} className="mt-2 w-full accent-primary" /></label>
        <fieldset className="space-y-2"><legend className="text-xs text-muted-foreground">Numeric scaling</legend><div className="grid grid-cols-3 gap-1">{([ ["standard", "Standard"], ["robust", "Robust"], ["minmax", "Min–max"] ] as const).map(([value, label]) => <button key={value} type="button" aria-pressed={draft.scaler === value} onClick={() => update("scaler", value)} className={`min-h-9 rounded-md border px-1 text-[10px] ${draft.scaler === value ? "border-primary bg-primary/10 text-foreground" : "border-border text-muted-foreground"}`}>{label}</button>)}</div></fieldset>
        <label className="block text-xs text-muted-foreground">Features kept by SelectKBest · {draft.select_features}<input type="range" min="1" max={maxSelected} step="1" value={Math.min(draft.select_features, maxSelected)} onChange={(e) => update("select_features", Number(e.target.value))} className="mt-2 w-full accent-primary" /></label>
        <label className="block text-xs text-muted-foreground">PCA components<select value={draft.pca_components} onChange={(e) => update("pca_components", Number(e.target.value))} className="mt-1 min-h-10 w-full rounded-md border border-border bg-background px-2 text-foreground"><option value={0}>Off · keep selected columns</option>{Array.from({ length: Math.min(8, draft.select_features) }, (_, i) => i + 1).map((n) => <option key={n} value={n}>{n} components</option>)}</select></label>
        <label className="block text-xs text-muted-foreground">Classifier<select value={draft.classifier} onChange={(e) => setClassifier(e.target.value as Draft["classifier"])} className="mt-1 min-h-10 w-full rounded-md border border-border bg-background px-2 text-foreground"><option value="logistic-regression">Logistic Regression</option><option value="decision-tree">Decision Tree</option><option value="random-forest">Random Forest</option></select></label>
        {draft.classifier === "logistic-regression" && <label className="block text-xs text-muted-foreground">Regularization C · {draft.hyperparameters.C?.toFixed(1)}<input type="range" min="0.1" max="10" step="0.1" value={draft.hyperparameters.C ?? 1} onChange={(e) => update("hyperparameters", { C: Number(e.target.value) })} className="mt-2 w-full accent-primary" /></label>}
        {draft.classifier === "decision-tree" && <label className="block text-xs text-muted-foreground">Maximum depth · {draft.hyperparameters.max_depth}<input type="range" min="1" max="20" step="1" value={draft.hyperparameters.max_depth ?? 5} onChange={(e) => update("hyperparameters", { max_depth: Number(e.target.value) })} className="mt-2 w-full accent-primary" /></label>}
        {draft.classifier === "random-forest" && <label className="block text-xs text-muted-foreground">Trees · {draft.hyperparameters.n_estimators}<input type="range" min="10" max="100" step="10" value={draft.hyperparameters.n_estimators ?? 50} onChange={(e) => update("hyperparameters", { n_estimators: Number(e.target.value) })} className="mt-2 w-full accent-primary" /></label>}
        <label className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/5 p-3 text-xs leading-5"><input type="checkbox" checked={draft.leakage} onChange={(e) => update("leakage", e.target.checked)} className="mt-1 accent-amber-600" /><span><strong className="block">Run isolated leakage example</strong>Fit preprocessing and supervised selection before splitting. The resulting holdout metric is invalid.</span></label>
        <button type="submit" disabled={loading} className="min-h-11 w-full rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">{loading ? "Computing locally…" : "Run pipeline locally"}</button>
        {loading && <button type="button" onClick={cancel} className="min-h-10 w-full rounded-md border border-border px-4 py-2 text-xs">Cancel and stop worker</button>}
        {progress && <p role="status" aria-live="polite" className="text-xs text-muted-foreground">{progress}</p>}{computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}{error && <p role="alert" className="text-xs text-destructive">The local pipeline did not complete: {error}</p>}
      </form>

      <div className="space-y-6">
        <section className="rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="flow-title">
          <h2 id="flow-title" className="text-sm font-semibold">Data flow and fit state</h2>
          <p className="mt-1 text-xs leading-5 text-muted-foreground">Each node reports its learned fit scope, input/output columns, and rows. Proper mode splits first; all learned preprocessing lives in a scikit-learn Pipeline.</p>
          {!result && <div className="mt-4 rounded-lg border border-dashed border-border p-5 text-xs text-muted-foreground">Run the experiment to see actual node schemas, fit rows, and transformed samples.</div>}
          {result && <>
            {stale && <p role="status" className="mt-3 rounded-md border border-amber-500/40 bg-amber-500/5 p-2 text-xs text-amber-800 dark:text-amber-200">Controls changed; displayed evidence is from the previous run. Recompute to apply the new settings.</p>}
            {result.leakage_warning && <div role="alert" className="mt-4 rounded-lg border border-red-500/50 bg-red-500/10 p-3 text-xs leading-5 text-red-900 dark:text-red-100"><strong className="block">Invalid evaluation · intentional leakage demonstration</strong>{result.leakage_warning}</div>}
            <div className="mt-4 overflow-x-auto pb-2"><div className="flex min-w-[900px] items-stretch gap-2" aria-label="Computed pipeline graph">{result.nodes.map((node, index) => <div key={node.id} className="flex min-w-0 flex-1 items-center gap-2">
              <article style={{ animationDelay: `${index * 55}ms` }} className={`pipeline-node-reveal min-w-[112px] flex-1 rounded-lg border p-2.5 ${result.config.leakage && ["preprocess", "select", "pca"].includes(node.id) ? "border-red-500/60 bg-red-500/5" : "border-border bg-background"}`}>
                <div className="flex items-center justify-between gap-1"><span className="text-[10px] font-semibold">{node.label}</span><span className="rounded border border-border px-1 text-[8px] uppercase text-muted-foreground">{node.status}</span></div>
                <p className={`mt-2 text-[9px] leading-4 ${result.config.leakage && ["preprocess", "select", "pca"].includes(node.id) ? "font-semibold text-red-700 dark:text-red-300" : "text-muted-foreground"}`}>{node.fit_scope}</p>
                <p className="mt-1 font-mono text-[9px] text-muted-foreground">{node.fit_rows} fit · {node.output_rows} out</p><p className="mt-1 text-[9px] text-muted-foreground">{node.output_columns.length} columns</p>
              </article>{index < result.nodes.length - 1 && <span aria-hidden="true" className="text-muted-foreground">→</span>}
            </div>)}</div></div>
            <div className="mt-3 grid gap-2 sm:grid-cols-2">{result.nodes.map((node) => <details key={node.id + "-schema"} className="rounded-md border border-border px-3 py-2 text-[10px]"><summary className="cursor-pointer font-semibold">{node.label} · schema and method</summary><p className="mt-2 text-muted-foreground"><strong className="text-foreground">Input:</strong> {node.input_columns.join(", ") || "generated source"}</p><p className="mt-1 text-muted-foreground"><strong className="text-foreground">Output:</strong> {node.output_columns.join(", ") || "no columns"}</p><p className="mt-1 text-muted-foreground">{EXPLANATIONS[node.id]}</p></details>)}</div>
          </>}
        </section>

        {result && <section className="space-y-4 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="results-title">
          <div><h2 id="results-title" className="text-sm font-semibold">Measured split and classifier evidence</h2><p className="mt-1 text-xs text-muted-foreground">Seed {result.split.random_state} · stratified · {result.split.n_train} train / {result.split.n_test} holdout · {result.input_schema.missing_cells} missing cells · class counts {classes.join(" / ")}</p></div>
          <div className="grid gap-3 sm:grid-cols-2">{([ ["Training", result.train_metrics], ["Held-out", result.test_metrics] ] as const).map(([label, metrics]) => <article key={label} className="rounded-lg border border-border bg-background p-3"><h3 className="text-xs font-semibold">{label} · estimator cutoff 0.50</h3><dl className="mt-2 grid grid-cols-2 gap-2 text-[10px]"><div><dt className="text-muted-foreground">Accuracy</dt><dd className="font-mono text-sm">{(metrics.accuracy * 100).toFixed(1)}%</dd></div><div><dt className="text-muted-foreground">Balanced accuracy</dt><dd className="font-mono text-sm">{(metrics.balanced_accuracy * 100).toFixed(1)}%</dd></div></dl><ConfusionMatrix label={label} matrix={metrics.confusion_matrix} /></article>)}</div>
          <div className="rounded-lg border border-border p-3"><label htmlFor="threshold" className="block text-xs font-semibold">Recompute classification rates · threshold {threshold.toFixed(2)}</label><input id="threshold" type="range" min="0" max="1" step="0.01" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="mt-2 w-full accent-primary" />
            {rates && <div className="mt-2 overflow-x-auto"><table className="w-full text-[10px]"><caption className="sr-only">Rates from train and held-out probability rows at the selected threshold</caption><thead><tr><th scope="col" className="py-1 text-left">Metric</th><th scope="col" className="py-1 text-right">Train</th><th scope="col" className="py-1 text-right">Holdout</th></tr></thead><tbody>{([ ["Accuracy", "accuracy"], ["Balanced accuracy", "balanced_accuracy"], ["TPR", "true_positive_rate"], ["FPR", "false_positive_rate"], ["Precision", "precision"] ] as const).map(([name, key]) => { const a = rates.baseline[key]; const b = rates.shifted[key]; return <tr key={name} className="border-t border-border/70"><th scope="row" className="py-1.5 text-left font-normal">{name}</th><td className="py-1.5 text-right font-mono">{a.value === null ? "—" : (a.value * 100).toFixed(1) + "%"}</td><td className="py-1.5 text-right font-mono">{b.value === null ? "—" : (b.value * 100).toFixed(1) + "%"}</td></tr>; })}</tbody></table></div>}
            <p className="mt-2 text-[10px] text-muted-foreground">Threshold rates use returned scores; zero-denominator metrics stay unavailable. Repeatedly choosing this setting against one holdout can overfit it.</p>
          </div>
          <div><h3 className="mb-2 text-xs font-semibold">Measured numeric distribution before and after preprocessing</h3><p className="mb-2 text-[10px] text-muted-foreground">{result.preprocess_distribution.feature}; both histograms use training rows. Their x-axes show their separate measured scales.</p><HistogramPair result={result} /></div>
          <div className="grid gap-3 lg:grid-cols-2"><div className="space-y-2"><h3 className="text-xs font-semibold">Raw held-out examples · missing values preserved</h3><SampleTable columns={result.raw_preview_columns} rows={result.raw_preview} title="Raw held-out examples" /></div><div className="space-y-2"><h3 className="text-xs font-semibold">Final transformed examples</h3><SampleTable columns={result.final_preview_columns} rows={result.final_preview} title="Selected and projected held-out examples" /></div></div>
          <details className="rounded-lg border border-border p-3"><summary className="cursor-pointer text-xs font-semibold">Inspect preprocessed examples before feature selection</summary><div className="mt-2"><SampleTable columns={result.preprocessed_preview_columns} rows={result.preprocessed_preview} title="Preprocessed held-out examples" /></div></details>
          <div className="flex flex-wrap items-center gap-3"><button type="button" onClick={downloadCode} className="min-h-9 rounded-md border border-primary/50 px-3 text-xs font-medium hover:bg-accent">Download reproducible Python script</button><p className="max-w-xl text-[10px] text-muted-foreground">The script regenerates the seeded mixed table and uses the displayed sklearn steps and parameters. It records the runtime package versions; use those versions for the closest numerical match. No server endpoint or credentials are included.</p></div>
          {result.leakage_warning && <div className="rounded-lg border border-red-500/50 bg-red-500/10 p-3 text-xs leading-5 text-red-900 dark:text-red-100"><strong>Why the apparent score is invalid:</strong> preprocessing used rows later scored as holdout, and SelectKBest saw their labels. No independent estimate remains for this split. Turn off leakage and rerun for a training-only fit.</div>}
          <details className="rounded-lg border border-border px-3 py-2 text-xs"><summary className="cursor-pointer font-semibold">Interpretation limits and runtime provenance</summary><ul className="mt-2 list-disc space-y-1 pl-4 text-[10px] text-muted-foreground">{result.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul><p className="mt-3 text-[10px] text-muted-foreground">Pyodide {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.pyodide_version : provenance?.pyodide_version} · Python {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.python_version : provenance?.python_version} · scikit-learn {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.scikit_learn_version : provenance?.scikit_learn_version} · core SHA-256 {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.ml_core_sha256 : provenance?.ml_core_sha256}. {provenance?.engine === "ReplayEngine" ? `Replayed from ${provenance.source_run_id ?? "a prior local run"} at ${provenance.replayed_at}; no computation was rerun.` : "Computed in this browser worker."}</p></details>
        </section>}

        <section className="rounded-xl border border-border bg-muted/20 p-4 text-xs leading-5 text-muted-foreground"><h2 className="text-sm font-semibold text-foreground">What makes preprocessing leakage?</h2><p className="mt-2">A learned transformation has state: medians, category vocabulary, scaling statistics, selected columns, or principal components. Fit that state on training rows only, then apply the frozen transform to validation and test rows. In cross-validation, refit the whole pipeline inside each fold.</p><p className="mt-2">The unsafe mode deliberately fits transforms and selection before the split. Its score is the measured output of the wrong procedure, not a corrected performance estimate.</p></section>
      </div>
    </div>
  </div>;
}
