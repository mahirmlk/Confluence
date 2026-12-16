"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { LocalMlWorkerClient, type LocalPipelineRequest, type LocalUploadedPipelineRequest, type LocalPipelineResult } from "@confluence/compute-core/local-ml";
import { ComputeEngineRegistry, createLocalExperimentIdentity, PyodideEngine } from "@confluence/compute-core/experiment-engine";
import { probeLocalRuntime } from "@confluence/compute-core/local-runtime-probe";
import type { LocalRuntimeProvenance, ReplayRuntimeProvenance } from "@confluence/schemas/worker-contract";
import { compareShiftHoldouts } from "@confluence/compute-core/robustness-metrics";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { consumeCsvHandoff } from "@confluence/datasets-core/csv-handoff";
import type { ParsedCsv } from "@confluence/datasets-core/csv-studio";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { derivePipelineEvaluation, hasValidHoldoutOutcomes, PIPELINE_EVALUATOR_VERSION, type PipelineEvaluation } from "@confluence/compute-core/pipeline-evaluation";
import { LabModeSwitcher, type LabViewMode } from "@/components/labs/LabModeSwitcher";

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

type MappedPipelineCsv = {
  file: File;
  fileName: string;
  source_format: "csv" | "tsv" | "txt" | "json";
  source_sha256: string;
  feature_names: string[];
  target_name: string;
  class_names: string[];
  X: Array<Array<number | null>>;
  y: number[];
  row_ids: string[];
  source_row_count: number;
  excluded_row_count: number;
  excluded_blank_target_count: number;
  excluded_invalid_feature_row_count: number;
  missing_feature_cell_count: number;
};
type CsvProfileMessage =
  | { request_id: number; ok: true; file_size: number; sha256: string; parsed: ParsedCsv }
  | { request_id: number; ok: false; error: string };

const mappedNumericValue = (value: string | undefined): number | null | "invalid" => {
  if (!value?.trim()) return null;
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/u.test(value.trim())) return "invalid";
  const number = Number(value);
  return Number.isFinite(number) ? number : "invalid";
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

function ConfusionMatrix({ label, matrix, classNames = ["0", "1"] }: { label: string; matrix: number[][]; classNames?: string[] }) {
  return <div className="mt-3 overflow-x-auto"><table className="w-full max-w-xs text-[10px]">
    <caption className="pb-1 text-left text-[10px] font-medium">{label} confusion matrix · rows = observed, columns = predicted</caption>
    <thead><tr><th scope="col" className="p-1 text-left">Observed ↓ / Predicted →</th>{classNames.map((name) => <th key={name} scope="col" className="p-1">{name}</th>)}</tr></thead>
    <tbody>{matrix.map((row, index) => <tr key={index} className="border-t border-border/70"><th scope="row" className="p-1 text-left">{classNames[index] ?? index}</th>{row.map((count, column) => <td key={column} className="p-1 text-center font-mono">{count}</td>)}</tr>)}</tbody>
  </table></div>;
}

function PipelineModeContext({
  mode, draft, result, stale,
}: {
  mode: LabViewMode;
  draft: Draft;
  result: LocalPipelineResult | null;
  stale: boolean;
}) {
  const config = result?.config ?? { ...draft, random_state: 42 };
  const classNames = result?.input_schema.class_names ?? ["Class 0", "Class 1"];
  const matrix = result?.test_metrics.confusion_matrix ?? null;
  const display = (value: number) => `${(value * 100).toFixed(1)}%`;

  return <section className="rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="pipeline-mode-context-title">
    {mode === "learn" ? <>
      <h2 id="pipeline-mode-context-title" className="text-sm font-semibold">Learn · how a pipeline is tested</h2>
      <p className="mt-2 text-xs leading-5 text-muted-foreground">A pipeline chains steps that prepare rows and make predictions. For example, a screening model can be fit on past labeled cases and checked on separate cases. In standard mode, the data is split first: training rows fit learned steps, while held-out rows (examples kept aside for a final check) measure predictions on examples the fitted pipeline did not use. The labelled leakage lesson intentionally fits some steps before splitting and has invalid test metrics.</p>
      <ol className="mt-3 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-4" aria-label="Pipeline lesson sequence">
        <li className="rounded border border-border bg-background p-2"><strong>1 · Impute</strong><span className="mt-1 block text-muted-foreground">Replace missing numeric values with medians fit on training rows in standard mode.</span></li>
        <li className="rounded border border-border bg-background p-2"><strong>2 · Scale</strong><span className="mt-1 block text-muted-foreground">Put numeric features on a comparable scale using training-row statistics in standard mode.</span></li>
        <li className="rounded border border-border bg-background p-2"><strong>3 · Select / compress</strong><span className="mt-1 block text-muted-foreground">SelectKBest (a selector that scores columns using training labels) keeps chosen features. Optional PCA (principal component analysis) re-expresses them as principal-component axes; choosing fewer components compresses the data.</span></li>
        <li className="rounded border border-border bg-background p-2"><strong>4 · Predict and check</strong><span className="mt-1 block text-muted-foreground">Fit the classifier on training rows and score the holdout; leakage-mode transforms invalidate this estimate.</span></li>
      </ol>
      {result ? <div className="mt-3 rounded-lg border border-primary/30 bg-primary/5 p-3" aria-live="polite">
        {stale && <p role="status" className="mb-2 text-[11px]">Controls changed after this run; these takeaways describe the last completed result.</p>}
        <h3 className="text-xs font-semibold">What this {stale ? "previous run" : "run"} observed</h3>
        {result.config.leakage
          ? <p className="mt-1 text-xs leading-5">This run intentionally fit learned preprocessing before splitting. Its measured accuracy ({display(result.test_metrics.accuracy)}) and balanced accuracy ({display(result.test_metrics.balanced_accuracy)}) demonstrate the unsafe procedure and are not valid estimates of performance on new data.</p>
          : <>
            <p className="mt-1 text-xs leading-5">On {result.split.n_test} held-out examples, accuracy was {display(result.test_metrics.accuracy)} and balanced accuracy was {display(result.test_metrics.balanced_accuracy)}. Accuracy is the share of all predictions that were correct; balanced accuracy is the average recall across classes, giving each class equal weight.</p>
            {matrix && <ul className="mt-2 grid gap-1 sm:grid-cols-2" aria-label="Observed recall by held-out class">{classNames.slice(0, 2).map((name, classId) => {
              const observed = matrix[classId] ?? [];
              const classTotal = observed.reduce((sum, count) => sum + count, 0);
              const recall = classTotal > 0 ? observed[classId] / classTotal : null;
              return <li key={name} className="rounded border border-border bg-background px-2 py-1.5 text-[11px]">{name}: {classTotal} held-out examples · recall {recall === null ? "unavailable" : display(recall)}</li>;
            })}</ul>}
            <p className="mt-2 text-[11px] text-muted-foreground">Compare the two class recalls to see whether the classifier finds both classes equally well. These values describe this split only.</p>
          </>}
      </div> : <details className="mt-3 rounded-lg border border-border p-3 text-xs">
        <summary className="cursor-pointer font-medium">Before you run: make a prediction</summary>
        <p className="mt-2 leading-5 text-muted-foreground">Will training accuracy be higher than held-out accuracy for your selected model and data? Run once and compare the measured values. The question does not assume that either result must be higher.</p>
      </details>}
    </> : <>
      <h2 id="pipeline-mode-context-title" className="text-sm font-semibold">Research · run configuration and method</h2>
      {stale && result && <p role="status" className="mt-2 rounded border border-amber-500/40 bg-amber-500/5 p-2 text-xs">The displayed result belongs to the previous run configuration; the current controls have changed. Switching view mode does not rerun or replace either configuration.</p>}
      <dl className="mt-3 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Dataset</dt><dd className="font-mono">{config.dataset_kind} · {config.n_samples} rows · {config.n_features} features</dd></div>
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Preprocessing</dt><dd className="font-mono">{config.scaler} · SelectKBest k={config.select_features} · PCA {config.pca_components || "off"}</dd></div>
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Estimator and parameters</dt><dd className="font-mono">{config.classifier} · {JSON.stringify(config.hyperparameters)}</dd></div>
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Random state / evaluation</dt><dd className="font-mono">{config.random_state} · {result?.split.strategy ?? "stratified random holdout"} · {result ? `test fraction ${result.split.test_fraction.toFixed(4)}` : "test_size 0.25"}</dd></div>
      </dl>
      <p className="mt-3 rounded border border-border bg-background p-2 text-[11px] leading-5">Metric definitions: accuracy = correct predictions / evaluated cases. Balanced accuracy = the mean of per-class recall; recall for class c = correctly predicted c cases / observed c cases. Per-class counts and confusion matrices below use the actual held-out outputs.</p>
      {result && <div className="mt-3 grid gap-2 text-[11px] sm:grid-cols-2">
        <p className="rounded border border-border bg-background p-2">Observed split: {result.split.n_train} training / {result.split.n_test} holdout rows (test fraction {result.split.test_fraction.toFixed(4)}).</p>
        <p className="rounded border border-border bg-background p-2">Fit scopes: {result.nodes.map((node) => `${node.label} — ${node.fit_rows} rows (${node.fit_scope})`).join("; ")}</p>
      </div>}
    </>}
    <p role="note" aria-label="Evaluation caveat" className="mt-3 rounded border border-amber-500/40 bg-amber-500/5 p-2 text-[11px] leading-5 text-muted-foreground">Caveat in both modes: one held-out split is only one estimate. Repeatedly choosing settings against this same holdout can overfit it, and the score is not a guarantee of future performance. The intentional leakage demonstration uses a procedure whose test metrics are invalid.</p>
  </section>;
}

function PipelineEvaluationEvidence({
  evaluation, result, completedRun, provenance,
}: {
  evaluation: PipelineEvaluation;
  result: LocalPipelineResult;
  completedRun: { runId: string; createdAt: string } | null;
  provenance: LocalRuntimeProvenance | ReplayRuntimeProvenance | null;
}) {
  const summary = derivePipelineEvaluation(evaluation);
  const displayMetric = (value: number | null) => value === null ? "Unavailable" : `${(value * 100).toFixed(1)}%`;
  const makeArtifact = async () => {
    if (!completedRun || !provenance) throw new Error("This evaluation has no completed run provenance.");
    const replay = provenance.engine === "ReplayEngine";
    const config = {
      dataset_kind: "mapped-csv", n_samples: result.config.n_samples, n_features: result.config.n_features,
      scaler: result.config.scaler, select_features: result.config.select_features, pca_components: result.config.pca_components,
      classifier: result.config.classifier, hyperparameters: result.config.hyperparameters, random_state: result.config.random_state,
    };
    return createRunArtifactEnvelope({
      run_id: completedRun.runId, module_id: "pipeline-engineering",
      execution_mode: replay ? "recorded-replay" : "live-local", created_at: completedRun.createdAt,
      engine_id: replay ? "ReplayEngine" : "PyodideEngine", config_field: "config",
      provenance: provenance as unknown as Record<string, unknown>,
      payload: { config, evaluation, summary },
    });
  };
  return <section className="rounded-lg border border-border bg-background p-3" aria-labelledby="pipeline-evaluation-title">
    <div className="flex flex-wrap items-start justify-between gap-2"><div><h3 id="pipeline-evaluation-title" className="text-xs font-semibold">Held-out evaluation · {evaluation.evaluator_version}</h3><p className="mt-1 text-[10px] text-muted-foreground">Cases use the fitted pipeline’s exact holdout outputs. This report stores case IDs and outcomes only; it excludes uploaded feature rows.</p></div>
      {completedRun && provenance && <SaveGuestLabArtifactButton title="Pipeline evaluation" buildEnvelope={makeArtifact} />}
    </div>
    <dl className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4 text-[10px]">
      <div className="rounded bg-muted/40 p-2"><dt className="text-muted-foreground">Evaluation status</dt><dd className="font-semibold">{summary.status}</dd></div>
      <div className="rounded bg-muted/40 p-2"><dt className="text-muted-foreground">Coverage</dt><dd className="font-mono">{summary.coverage === null ? "Unavailable" : `${summary.evaluated_cases}/${summary.total_cases} · ${(summary.coverage * 100).toFixed(1)}%`}</dd></div>
      <div className="rounded bg-muted/40 p-2"><dt className="text-muted-foreground">Failed / unsupported / unevaluated</dt><dd className="font-mono">{summary.failed_cases} / {summary.unsupported_cases} / {summary.unevaluated_cases}</dd></div>
      <div className="rounded bg-muted/40 p-2"><dt className="text-muted-foreground">Accuracy / balanced accuracy</dt><dd className="font-mono">{displayMetric(summary.accuracy.value)} / {displayMetric(summary.balanced_accuracy.value)}</dd></div>
    </dl>
    <div className="mt-3 grid gap-3 md:grid-cols-2">
      <div className="overflow-x-auto"><table className="w-full text-[10px]"><caption className="mb-1 text-left font-semibold">Per-class held-out metrics · positive-class orientation is {evaluation.class_names[1]} (class ID 1)</caption><thead><tr><th scope="col" className="py-1 text-left">Class</th><th scope="col" className="py-1 text-right">Precision</th><th scope="col" className="py-1 text-right">Recall</th><th scope="col" className="py-1 text-right">F1</th></tr></thead><tbody>{summary.per_class.map((row) => <tr key={row.class_id} className="border-t border-border/70"><th scope="row" className="py-1.5 text-left font-normal">{evaluation.class_names[row.class_id]}</th><td className="py-1.5 text-right font-mono" title={row.precision.unsupported_reason ?? undefined}>{displayMetric(row.precision.value)}</td><td className="py-1.5 text-right font-mono" title={row.recall.unsupported_reason ?? undefined}>{displayMetric(row.recall.value)}</td><td className="py-1.5 text-right font-mono" title={row.f1.unsupported_reason ?? undefined}>{displayMetric(row.f1.value)}</td></tr>)}</tbody></table></div>
      <dl className="grid grid-cols-2 gap-2 text-[10px]"><div className="rounded bg-muted/40 p-2"><dt className="text-muted-foreground">ROC-AUC</dt><dd className="font-mono" title={summary.roc_auc.unsupported_reason ?? undefined}>{displayMetric(summary.roc_auc.value)}</dd></div><div className="rounded bg-muted/40 p-2"><dt className="text-muted-foreground">Average precision (AP)</dt><dd className="font-mono" title={summary.average_precision.unsupported_reason ?? undefined}>{displayMetric(summary.average_precision.value)}</dd></div></dl>
    </div>
    {summary.confusion_matrix && <ConfusionMatrix label="Evaluation" matrix={summary.confusion_matrix} classNames={evaluation.class_names} />}
    <div className="mt-3 overflow-x-auto rounded border border-border"><table className="min-w-full text-[10px]"><caption className="sr-only">Every held-out case with source identity, expected and predicted classes, and both class scores</caption><thead><tr className="border-b border-border"><th scope="col" className="p-2 text-left">Source row ID</th><th scope="col" className="p-2 text-left">Status</th><th scope="col" className="p-2 text-left">Expected</th><th scope="col" className="p-2 text-left">Predicted</th><th scope="col" className="p-2 text-right">Score: {evaluation.class_names[0]}</th><th scope="col" className="p-2 text-right">Score: {evaluation.class_names[1]}</th></tr></thead><tbody>{evaluation.cases.map((item) => <tr key={item.row_id} className={`border-t border-border/60 ${item.status === "evaluated" && item.expected_class !== item.predicted_class ? "bg-destructive/5" : ""}`}><th scope="row" className="p-2 text-left font-mono font-normal">{item.row_id}</th><td className="p-2">{item.status}</td><td className="p-2">{item.expected_class === undefined ? "—" : evaluation.class_names[item.expected_class]}</td><td className="p-2">{item.predicted_class === undefined ? "—" : evaluation.class_names[item.predicted_class]}</td><td className="p-2 text-right font-mono">{item.class_scores ? item.class_scores[0].toFixed(4) : "—"}</td><td className="p-2 text-right font-mono">{item.class_scores ? item.class_scores[1].toFixed(4) : "—"}</td></tr>)}</tbody></table></div>
    <p className="mt-2 text-[10px] text-muted-foreground">Exact Autopsy handoff is unavailable here: the current Wrong Prediction Explorer refits its own model and cannot inspect this fitted Pipeline instance. These rows report measured outcomes only.</p>
  </section>;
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
  const [mappedCsv, setMappedCsv] = useState<MappedPipelineCsv | null>(null);
  const [viewMode, setViewMode] = useState<LabViewMode>("learn");
  const [completedRun, setCompletedRun] = useState<{ runId: string; createdAt: string } | null>(null);
  const handoffPromiseRef = useRef<Promise<MappedPipelineCsv> | null>(null);
  const worker = useRef<LocalMlWorkerClient | null>(null);
  const engineRef = useRef<PyodideEngine | null>(null);
  const runIdRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const generationRef = useRef(0);
  const currentConfig = mappedCsv
    ? { ...draft, dataset_kind: "mapped-csv" as const, n_samples: mappedCsv.y.length, n_features: mappedCsv.feature_names.length, select_features: Math.min(draft.select_features, mappedCsv.feature_names.length), pca_components: Math.min(draft.pca_components, draft.select_features, mappedCsv.feature_names.length), leakage: false, random_state: 42 }
    : { ...draft, random_state: 42 };
  const stale = Boolean(result && JSON.stringify(result.config) !== JSON.stringify(currentConfig));
  const rates = result ? compareShiftHoldouts(result.train_metrics.scores, result.test_metrics.scores, threshold) : null;

  useEffect(() => () => { generationRef.current++; abortRef.current?.abort(); worker.current?.dispose(); }, []);
  useEffect(() => {
    const route = new URL(window.location.href);
    const hasHandoff = route.searchParams.has("pipelineCsvHandoff");
    if (!hasHandoff && !handoffPromiseRef.current) return;
    if (hasHandoff) {
      route.searchParams.delete("pipelineCsvHandoff");
      window.history.replaceState(window.history.state, "", `${route.pathname}${route.search}${route.hash}`);
      setProgress("Reading the one-time local dataset handoff…");
    }
    let active = true;
    const prepareHandoff = async (): Promise<MappedPipelineCsv> => {
      const handoff = await consumeCsvHandoff();
      if (!handoff) throw new Error("The one-time dataset handoff expired or could not be found. Return to Dataset Studio and send it again.");
      const extension = handoff.file.name.toLowerCase().split(".").at(-1);
      if (!extension || !["csv", "tsv", "txt", "json"].includes(extension)) throw new Error("The local dataset format is not supported by this pipeline.");
      const bytes = await handoff.file.arrayBuffer();
      const profileWorker = new Worker(new URL("../../datasets/csv-profile.worker.ts", import.meta.url), { type: "module", name: "confluence-pipeline-csv-profile" });
      let parsed: { sha256: string; parsed: ParsedCsv };
      try {
        parsed = await new Promise<{ sha256: string; parsed: ParsedCsv }>((resolve, reject) => {
          profileWorker.onmessage = (event: MessageEvent<CsvProfileMessage>) => {
            if (event.data.request_id !== 1) return;
            if (event.data.ok) resolve({ sha256: event.data.sha256, parsed: event.data.parsed });
            else reject(new Error(event.data.error));
          };
          profileWorker.onerror = () => reject(new Error("The local dataset profile worker failed."));
          profileWorker.postMessage({ request_id: 1, bytes, file_type: extension as "csv" | "tsv" | "txt" | "json" }, [bytes]);
        });
      } finally {
        profileWorker.terminate();
      }
      const featureIndexes = handoff.featureNames.map((name) => parsed.parsed.columns.indexOf(name));
      const targetIndex = parsed.parsed.columns.indexOf(handoff.targetName);
      if (targetIndex < 0 || featureIndexes.some((index) => index < 0)
        || handoff.featureNames.some((name) => parsed.parsed.profile.columns.find((column) => column.name === name)?.inferred_type !== "numeric")) {
        throw new Error("The saved pipeline mapping does not match numeric columns in the selected dataset.");
      }
      let excludedBlankTargetCount = 0;
      let excludedInvalidFeatureRowCount = 0;
      let missingFeatureCellCount = 0;
      const mapped = parsed.parsed.rows.flatMap((row, rowIndex) => {
        const label = row[targetIndex]?.trim() ?? "";
        const values = featureIndexes.map((index) => mappedNumericValue(row[index]));
        if (!label) { excludedBlankTargetCount += 1; return []; }
        if (values.some((value) => value === "invalid")) { excludedInvalidFeatureRowCount += 1; return []; }
        missingFeatureCellCount += values.filter((value) => value === null).length;
        return [{ rowIndex, label, values: values as Array<number | null> }];
      });
      const classNames = [...new Set(mapped.map((row) => row.label))].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
      if (mapped.length < 120 || mapped.length > 1000) throw new Error(`The mapped pipeline needs 120–1,000 eligible labeled rows; this mapping has ${mapped.length}. Blank numeric features are retained for training-only imputation. No rows were silently sampled.`);
      if (classNames.length !== 2 || classNames.some((name) => name.length < 1 || name.length > 128)) throw new Error("The mapped pipeline supports exactly two nonblank target classes, each at most 128 characters.");
      if (classNames.some((name) => mapped.filter((row) => row.label === name).length < 4)) throw new Error("Each target class needs at least four eligible labeled rows for the held-out pipeline split.");
      if ([...handoff.featureNames, handoff.targetName].some((name) => name.length < 1 || name.length > 128)) throw new Error("Feature and target names must be at most 128 characters.");
      return {
        file: handoff.file, fileName: handoff.file.name, source_format: extension as "csv" | "tsv" | "txt" | "json", source_sha256: parsed.sha256, feature_names: [...handoff.featureNames], target_name: handoff.targetName,
        class_names: classNames, X: mapped.map((row) => row.values), y: mapped.map((row) => classNames.indexOf(row.label)),
        row_ids: mapped.map((row) => `${parsed.sha256}:${row.rowIndex}`),
        source_row_count: parsed.parsed.rows.length, excluded_row_count: parsed.parsed.rows.length - mapped.length,
        excluded_blank_target_count: excludedBlankTargetCount, excluded_invalid_feature_row_count: excludedInvalidFeatureRowCount,
        missing_feature_cell_count: missingFeatureCellCount,
      };
    };
    const preparation = handoffPromiseRef.current ?? (handoffPromiseRef.current = prepareHandoff());
    void preparation.then((mapped) => {
      if (!active) return;
      setMappedCsv(mapped);
      setResult(null); setProvenance(null); setError("");
      setProgress(`Mapped ${mapped.y.length} eligible labeled rows locally; ${mapped.missing_feature_cell_count} blank feature cells will be imputed from training rows; excluded ${mapped.excluded_blank_target_count} blank-target rows and ${mapped.excluded_invalid_feature_row_count} rows with malformed numeric values.`);
    }).catch((cause: unknown) => {
      if (active) setError(cause instanceof Error ? cause.message : "The mapped dataset could not be prepared for a local pipeline.");
    });
    return () => { active = false; };
  }, []);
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
    setResult(null); setCompletedRun(null); setProvenance(null); setError(""); setComputeEstimate(null); setLoading(true); setProgress("Preparing the local pipeline…");
    let runId: string | null = null;
    let controller: AbortController | null = null;
    try {
      const client = worker.current ?? (worker.current = new LocalMlWorkerClient());
      const engine = new PyodideEngine(client);
      engineRef.current = engine;
      const registry = new ComputeEngineRegistry();
      registry.register(engine);
      const request: LocalPipelineRequest | LocalUploadedPipelineRequest = mappedCsv ? {
        operation: "uploaded-pipeline", source_format: mappedCsv.source_format, X: mappedCsv.X, y: mappedCsv.y,
        feature_names: mappedCsv.feature_names, target_name: mappedCsv.target_name, class_names: mappedCsv.class_names,
        source_sha256: mappedCsv.source_sha256, row_ids: mappedCsv.row_ids,
        source_row_count: mappedCsv.source_row_count, excluded_row_count: mappedCsv.excluded_row_count,
        excluded_blank_target_count: mappedCsv.excluded_blank_target_count,
        excluded_invalid_feature_row_count: mappedCsv.excluded_invalid_feature_row_count,
        missing_feature_cell_count: mappedCsv.missing_feature_cell_count,
        scaler: draft.scaler, select_features: Math.min(draft.select_features, mappedCsv.feature_names.length),
        pca_components: Math.min(draft.pca_components, draft.select_features, mappedCsv.feature_names.length), classifier: draft.classifier,
        hyperparameters: draft.hyperparameters, random_state: 42,
      } : { operation: "pipeline", ...draft, random_state: 42 };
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
      if (outputResult.config.dataset_kind === "mapped-csv" && (!outputResult.dataset
        || !["csv", "tsv", "txt", "json"].includes(outputResult.dataset.source_format)
        || outputResult.dataset.excluded_blank_target_count + outputResult.dataset.excluded_invalid_feature_row_count !== outputResult.dataset.excluded_row_count
        || outputResult.dataset.missing_feature_cell_count !== outputResult.input_schema.missing_cells
        || outputResult.input_schema.all_missing_fit_value !== 0
        || !Array.isArray(outputResult.input_schema.all_missing_fit_features)
        || outputResult.input_schema.all_missing_fit_features.some((name) => !outputResult.dataset!.feature_names.includes(name))
        || !hasValidHoldoutOutcomes({
        evaluator_version: outputResult.evaluation_version,
        source_sha256: outputResult.dataset.source_sha256,
        source_row_count: outputResult.dataset.source_row_count,
        included_row_count: outputResult.dataset.included_row_count,
        excluded_row_count: outputResult.dataset.excluded_row_count,
        excluded_blank_target_count: outputResult.dataset.excluded_blank_target_count,
        excluded_invalid_feature_row_count: outputResult.dataset.excluded_invalid_feature_row_count,
        missing_feature_cell_count: outputResult.dataset.missing_feature_cell_count,
        feature_names: outputResult.dataset.feature_names,
        target_name: outputResult.dataset.target_name,
        class_names: outputResult.dataset.class_names,
        test_row_ids: outputResult.split.test_row_ids,
        score_order: outputResult.holdout_score_order,
        positive_class_id: outputResult.holdout_positive_class_id,
        cases: outputResult.holdout_cases,
      }))) throw new Error("The mapped holdout evidence did not preserve complete, ordered source identities, finite class scores, and the declared class orientation.");
      if (generation === generationRef.current) {
        setResult(outputResult); setProvenance(outputProvenance); setCompletedRun({ runId, createdAt: new Date().toISOString() });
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
    generationRef.current++; runIdRef.current = null; abortRef.current = null; setDraft(DEFAULT); setMappedCsv(null); setResult(null); setCompletedRun(null); setProvenance(null); setError(""); setProgress(""); setLoading(false); setThreshold(0.5);
  };
  const downloadCode = () => {
    if (!result) return;
    const reproduciblePython = result.dataset
      ? result.python_example.replaceAll(String.raw`\d`, "[0-9]")
      : result.python_example;
    const url = URL.createObjectURL(new Blob([reproduciblePython], { type: "text/x-python;charset=utf-8" }));
    const link = document.createElement("a"); link.href = url; link.download = result.config.leakage ? "confluence-leakage-example.py" : "confluence-pipeline.py"; link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const maxSelected = mappedCsv ? mappedCsv.feature_names.length : draft.n_features + 4;
  const selectedFeatureCount = Math.min(draft.select_features, maxSelected);
  const pcaComponentCount = Math.min(draft.pca_components, selectedFeatureCount);
  const classes = useMemo(() => result?.input_schema.class_counts ?? [], [result]);
  const pipelineEvaluation = useMemo<PipelineEvaluation | null>(() => {
    const holdoutCases = result?.holdout_cases;
    if (!result?.dataset || result.config.dataset_kind !== "mapped-csv"
      || !["csv", "tsv", "txt", "json"].includes(result.dataset.source_format)
      || result.config.n_samples !== result.dataset.included_row_count
      || result.config.n_features !== result.dataset.feature_names.length
      || result.dataset.excluded_row_count !== result.dataset.source_row_count - result.dataset.included_row_count
      || result.dataset.excluded_blank_target_count + result.dataset.excluded_invalid_feature_row_count !== result.dataset.excluded_row_count
      || !Number.isInteger(result.dataset.missing_feature_cell_count) || result.dataset.missing_feature_cell_count < 0
      || result.dataset.missing_feature_cell_count !== result.input_schema.missing_cells
      || result.input_schema.all_missing_fit_value !== 0
      || !Array.isArray(result.input_schema.all_missing_fit_features)
      || result.input_schema.all_missing_fit_features.some((name) => !result.dataset!.feature_names.includes(name))
      || JSON.stringify(result.input_schema.feature_names) !== JSON.stringify(result.dataset.feature_names)
      || result.input_schema.target_name !== result.dataset.target_name
      || JSON.stringify(result.input_schema.class_names) !== JSON.stringify(result.dataset.class_names)
      || result.input_schema.class_counts.length !== 2
      || result.input_schema.class_counts.some((count) => !Number.isInteger(count) || count <= 0)
      || result.input_schema.class_counts.reduce((sum, count) => sum + count, 0) !== result.dataset.included_row_count
      || !Array.isArray(holdoutCases)
      || !hasValidHoldoutOutcomes({
      evaluator_version: result.evaluation_version, source_sha256: result.dataset.source_sha256,
      source_row_count: result.dataset.source_row_count, included_row_count: result.dataset.included_row_count,
      excluded_row_count: result.dataset.excluded_row_count,
      excluded_blank_target_count: result.dataset.excluded_blank_target_count,
      excluded_invalid_feature_row_count: result.dataset.excluded_invalid_feature_row_count,
      missing_feature_cell_count: result.dataset.missing_feature_cell_count,
      feature_names: result.dataset.feature_names, target_name: result.dataset.target_name, class_names: result.dataset.class_names,
      test_row_ids: result.split.test_row_ids, score_order: result.holdout_score_order,
      positive_class_id: result.holdout_positive_class_id, cases: holdoutCases,
    })) return null;
    return {
      evaluator_version: PIPELINE_EVALUATOR_VERSION,
      source_sha256: result.dataset.source_sha256,
      source_format: result.dataset.source_format,
      feature_names: result.dataset.feature_names,
      target_name: result.dataset.target_name,
      class_names: result.dataset.class_names as [string, string],
      source_row_count: result.dataset.source_row_count,
      included_row_count: result.dataset.included_row_count,
      excluded_row_count: result.dataset.excluded_row_count,
      excluded_blank_target_count: result.dataset.excluded_blank_target_count,
      excluded_invalid_feature_row_count: result.dataset.excluded_invalid_feature_row_count,
      missing_feature_cell_count: result.dataset.missing_feature_cell_count,
      split: {
        strategy: result.split.strategy, test_fraction: result.split.test_fraction,
        random_state: result.split.random_state, holdout_row_ids: [...result.split.test_row_ids!],
      },
      positive_class_id: 1, score_order: [0, 1], cases: holdoutCases,
    };
  }, [result]);

  return <div className="mx-auto w-full max-w-7xl px-4 pb-20 pt-28 sm:px-6 lg:px-8">
    <header className="mb-8 max-w-3xl">
      <Link href="/app" className="text-xs font-medium text-primary hover:underline">← Back to the ML visualizer</Link>
      <p className="mt-5 font-mono text-[10px] uppercase tracking-[0.2em] text-primary">ML-01 · ML-03 · local computation</p>
      <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">Pipeline engineering</h1>
      <p className="mt-3 max-w-2xl text-sm leading-6 text-muted-foreground">Compose imputation, scaling, feature selection and optional PCA. Inspect fit scope and transformed rows. The synthetic lesson also demonstrates an intentionally leaked procedure; mapped local datasets always use training-only fitting.</p>
      <div className="mt-4 flex flex-wrap items-center gap-3"><LabModeSwitcher mode={viewMode} onModeChange={setViewMode} /><p className="text-[11px] text-muted-foreground">Changing views preserves selected data, controls, and completed results; it does not rerun the experiment.</p></div>
    </header>

    <div className="mb-6"><PipelineModeContext mode={viewMode} draft={draft} result={result} stale={stale} /></div>

    <div className="grid items-start gap-6 xl:grid-cols-[330px_minmax(0,1fr)]">
      <form onSubmit={run} className="space-y-5 rounded-xl border border-border bg-card p-4 shadow-sm" aria-labelledby="pipeline-controls-title">
        <div className="flex items-center justify-between"><h2 id="pipeline-controls-title" className="text-sm font-semibold">Pipeline controls</h2><button type="button" onClick={reset} className="text-xs text-muted-foreground underline underline-offset-2">Reset</button></div>
      {mappedCsv ? <div className="rounded-md border border-primary/30 bg-primary/5 p-3 text-xs leading-5"><p className="font-semibold">Local {mappedCsv.source_format.toUpperCase()} · {mappedCsv.fileName}</p><p className="mt-1 text-muted-foreground">{mappedCsv.y.length} eligible labeled rows · {mappedCsv.feature_names.length} numeric features → {mappedCsv.target_name} · classes {mappedCsv.class_names.join(" / ")}</p><p className="mt-1 text-muted-foreground">{mappedCsv.missing_feature_cell_count} blank feature cells retained for training-only median imputation; excluded {mappedCsv.excluded_blank_target_count} blank-target rows and {mappedCsv.excluded_invalid_feature_row_count} rows with malformed nonblank numeric features.</p><p className="mt-1 break-all font-mono text-[10px] text-muted-foreground">SHA-256 {mappedCsv.source_sha256}</p><button type="button" onClick={() => { setMappedCsv(null); setResult(null); setCompletedRun(null); setProvenance(null); setProgress("Mapped dataset removed; your synthetic pipeline settings were preserved."); }} className="mt-2 min-h-9 rounded border border-border px-2 text-[10px]">Remove mapped dataset</button></div> : <>
          <label className="block text-xs text-muted-foreground">Dataset preset<select value={draft.dataset_kind} onChange={(e) => update("dataset_kind", e.target.value as Draft["dataset_kind"])} className="mt-1 min-h-10 w-full rounded-md border border-border bg-background px-2 text-foreground"><option value="signal">Signal + noise features</option><option value="null">No true feature signal</option></select></label>
          <label className="block text-xs text-muted-foreground">Rows · {draft.n_samples}<input type="range" min="120" max="1000" step="40" value={draft.n_samples} onChange={(e) => update("n_samples", Number(e.target.value))} className="mt-2 w-full accent-primary" /></label>
          <label className="block text-xs text-muted-foreground">Numeric features · {draft.n_features}<input type="range" min="8" max="64" step="4" value={draft.n_features} onChange={(e) => update("n_features", Number(e.target.value))} className="mt-2 w-full accent-primary" /></label>
        </>}
        <fieldset className="space-y-2"><legend className="text-xs text-muted-foreground">Numeric scaling</legend><div className="grid grid-cols-3 gap-1">{([ ["standard", "Standard"], ["robust", "Robust"], ["minmax", "Min–max"] ] as const).map(([value, label]) => <button key={value} type="button" aria-pressed={draft.scaler === value} onClick={() => update("scaler", value)} className={`min-h-9 rounded-md border px-1 text-[10px] ${draft.scaler === value ? "border-primary bg-primary/10 text-foreground" : "border-border text-muted-foreground"}`}>{label}</button>)}</div></fieldset>
        <label className="block text-xs text-muted-foreground">Features kept by SelectKBest · {selectedFeatureCount}<input type="range" min="1" max={maxSelected} step="1" value={selectedFeatureCount} onChange={(e) => update("select_features", Number(e.target.value))} className="mt-2 w-full accent-primary" /></label>
        <label className="block text-xs text-muted-foreground">PCA components<select value={pcaComponentCount} onChange={(e) => update("pca_components", Number(e.target.value))} className="mt-1 min-h-10 w-full rounded-md border border-border bg-background px-2 text-foreground"><option value={0}>Off · keep selected columns</option>{Array.from({ length: Math.min(8, selectedFeatureCount) }, (_, i) => i + 1).map((n) => <option key={n} value={n}>{n} components</option>)}</select></label>
        <label className="block text-xs text-muted-foreground">Classifier<select value={draft.classifier} onChange={(e) => setClassifier(e.target.value as Draft["classifier"])} className="mt-1 min-h-10 w-full rounded-md border border-border bg-background px-2 text-foreground"><option value="logistic-regression">Logistic Regression</option><option value="decision-tree">Decision Tree</option><option value="random-forest">Random Forest</option></select></label>
        {draft.classifier === "logistic-regression" && <label className="block text-xs text-muted-foreground">Regularization C · {draft.hyperparameters.C?.toFixed(1)}<input type="range" min="0.1" max="10" step="0.1" value={draft.hyperparameters.C ?? 1} onChange={(e) => update("hyperparameters", { C: Number(e.target.value) })} className="mt-2 w-full accent-primary" /></label>}
        {draft.classifier === "decision-tree" && <label className="block text-xs text-muted-foreground">Maximum depth · {draft.hyperparameters.max_depth}<input type="range" min="1" max="20" step="1" value={draft.hyperparameters.max_depth ?? 5} onChange={(e) => update("hyperparameters", { max_depth: Number(e.target.value) })} className="mt-2 w-full accent-primary" /></label>}
        {draft.classifier === "random-forest" && <label className="block text-xs text-muted-foreground">Trees · {draft.hyperparameters.n_estimators}<input type="range" min="10" max="100" step="10" value={draft.hyperparameters.n_estimators ?? 50} onChange={(e) => update("hyperparameters", { n_estimators: Number(e.target.value) })} className="mt-2 w-full accent-primary" /></label>}
        {!mappedCsv && <label className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/5 p-3 text-xs leading-5"><input type="checkbox" checked={draft.leakage} onChange={(e) => update("leakage", e.target.checked)} className="mt-1 accent-amber-600" /><span><strong className="block">Run isolated leakage example</strong>Fit preprocessing and supervised selection before splitting. The resulting holdout metric is invalid.</span></label>}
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
          {pipelineEvaluation && <PipelineEvaluationEvidence evaluation={pipelineEvaluation} result={result} completedRun={completedRun} provenance={provenance} />}
          {result.dataset && <p className="rounded border border-border px-3 py-2 text-[10px] leading-5 text-muted-foreground">Mapped source SHA-256 {result.dataset.source_sha256} · {result.dataset.included_row_count} included / {result.dataset.excluded_row_count} excluded of {result.dataset.source_row_count} parsed rows · {result.dataset.missing_feature_cell_count} blank feature cells imputed · excluded {result.dataset.excluded_blank_target_count} blank-target and {result.dataset.excluded_invalid_feature_row_count} malformed-feature rows · target {result.dataset.target_name}. Train and holdout row IDs are retained in result provenance; no full CSV row table is saved.</p>}
          {result.input_schema.all_missing_fit_features.length > 0 && <p className="rounded border border-amber-600/40 bg-amber-500/5 px-3 py-2 text-[10px] leading-5 text-muted-foreground">No training values were observed for {result.input_schema.all_missing_fit_features.join(", ")}. scikit-learn’s configured SimpleImputer keeps these columns and fills them with 0 before scaling; no data-derived median exists for them.</p>}
          <div><h3 className="mb-2 text-xs font-semibold">Measured numeric distribution before and after preprocessing</h3><p className="mb-2 text-[10px] text-muted-foreground">{result.preprocess_distribution.feature}; both histograms use training rows. Their x-axes show their separate measured scales.</p><HistogramPair result={result} /></div>
          <div className="grid gap-3 lg:grid-cols-2"><div className="space-y-2"><h3 className="text-xs font-semibold">Raw held-out examples · missing values preserved</h3><SampleTable columns={result.raw_preview_columns} rows={result.raw_preview} title="Raw held-out examples" /></div><div className="space-y-2"><h3 className="text-xs font-semibold">Final transformed examples</h3><SampleTable columns={result.final_preview_columns} rows={result.final_preview} title="Selected and projected held-out examples" /></div></div>
          <details className="rounded-lg border border-border p-3"><summary className="cursor-pointer text-xs font-semibold">Inspect preprocessed examples before feature selection</summary><div className="mt-2"><SampleTable columns={result.preprocessed_preview_columns} rows={result.preprocessed_preview} title="Preprocessed held-out examples" /></div></details>
          <div className="flex flex-wrap items-center gap-3"><button type="button" onClick={downloadCode} className="min-h-9 rounded-md border border-primary/50 px-3 text-xs font-medium hover:bg-accent">Download reproducible Python script</button><p className="max-w-xl text-[10px] text-muted-foreground">{result.dataset ? "The .py script asks you to select the original local CSV file and checks its SHA-256, eligible-row count, exclusions and blank-feature count. For TSV, TXT or JSON input, export the full artifact notebook, which reproduces format-aware parsing and row accounting. No private rows are embedded." : "The script regenerates the seeded mixed table and uses the displayed sklearn steps and parameters. It records the runtime package versions; use those versions for the closest numerical match."} No server endpoint or credentials are included.</p></div>
          {result.leakage_warning && <div className="rounded-lg border border-red-500/50 bg-red-500/10 p-3 text-xs leading-5 text-red-900 dark:text-red-100"><strong>Why the apparent score is invalid:</strong> preprocessing used rows later scored as holdout, and SelectKBest saw their labels. No independent estimate remains for this split. Turn off leakage and rerun for a training-only fit.</div>}
          <details className="rounded-lg border border-border px-3 py-2 text-xs"><summary className="cursor-pointer font-semibold">Interpretation limits and runtime provenance</summary><ul className="mt-2 list-disc space-y-1 pl-4 text-[10px] text-muted-foreground">{result.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul><p className="mt-3 text-[10px] text-muted-foreground">Pyodide {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.pyodide_version : provenance?.pyodide_version} · Python {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.python_version : provenance?.python_version} · scikit-learn {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.scikit_learn_version : provenance?.scikit_learn_version} · core SHA-256 {provenance?.engine === "ReplayEngine" ? provenance.source_provenance.ml_core_sha256 : provenance?.ml_core_sha256}. {provenance?.engine === "ReplayEngine" ? `Replayed from ${provenance.source_run_id ?? "a prior local run"} at ${provenance.replayed_at}; no computation was rerun.` : "Computed in this browser worker."}</p></details>
        </section>}

        <section className="rounded-xl border border-border bg-muted/20 p-4 text-xs leading-5 text-muted-foreground"><h2 className="text-sm font-semibold text-foreground">What makes preprocessing leakage?</h2><p className="mt-2">A learned transformation has state: medians, category vocabulary, scaling statistics, selected columns, or principal components. Fit that state on training rows only, then apply the frozen transform to validation and test rows. In cross-validation, refit the whole pipeline inside each fold.</p><p className="mt-2">The unsafe mode deliberately fits transforms and selection before the split. Its score is the measured output of the wrong procedure, not a corrected performance estimate.</p></section>
      </div>
    </div>
  </div>;
}
