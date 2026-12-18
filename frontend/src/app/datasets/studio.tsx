"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent } from "react";
import { AppNavbar } from "@/components/layout/AppNavbar";
import { DatasetInfoPanel } from "@/components/controls/DatasetInfoPanel";
import { getDatasetDetailV2, listDatasetsV2, type DatasetDetailV2Response, type DatasetMetaV2 } from "@confluence/api-core/client";
import type { ParsedCsv } from "@confluence/datasets-core/csv-studio";
import { findExactTargetCopyColumns } from "@confluence/datasets-core/csv-studio";
import { readDatasetCatalogCache, readDatasetDetailCache, writeDatasetCatalogCache, writeDatasetDetailCache } from "@/lib/datasets/catalog-cache";
import { clearCsvHandoff, saveCsvHandoff } from "@confluence/datasets-core/csv-handoff";
import catalogSeed from "@confluence/datasets-core/catalog-seed";

/** Bundled registry metadata (no sample rows) so the catalog renders before/without the API. */
const BUNDLED_CATALOG: DatasetMetaV2[] = Array.isArray((catalogSeed as { datasets?: unknown }).datasets)
  ? (catalogSeed as { datasets: DatasetMetaV2[] }).datasets
  : [];

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ACCEPTED_TABULAR_MIME = new Set(["", "text/csv", "application/csv", "application/vnd.ms-excel", "text/plain", "text/tab-separated-values", "application/json", "text/json"]);
const formatBytes = (size: number) => `${new Intl.NumberFormat().format(size)} bytes`;
const isFiniteMappedDecimal = (value: string) => /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/u.test(value) && Number.isFinite(Number(value));

type LocalDataset = ParsedCsv & { fileName: string; fileSize: number; sha256: string; sourceFile: File };
type Task = "unsupervised" | "classification" | "regression";
type LocalFileType = "csv" | "tsv" | "txt" | "json";
type CsvWorkerMessage =
  | { request_id: number; ok: true; file_size: number; sha256: string; parsed: ParsedCsv }
  | { request_id: number; ok: false; error: string };

function countTargetValues(dataset: LocalDataset, target: string) {
  const columnIndex = dataset.columns.indexOf(target);
  const counts = new Map<string, number>();
  dataset.rows.forEach((row) => {
    const label = row[columnIndex].trim() || "(blank)";
    counts.set(label, (counts.get(label) ?? 0) + 1);
  });
  return [...counts.entries()].sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0));
}

export function DatasetStudio() {
  const [catalog, setCatalog] = useState<DatasetMetaV2[]>(BUNDLED_CATALOG);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState("");
  const [catalogQuery, setCatalogQuery] = useState("");
  const [selectedDataset, setSelectedDataset] = useState<DatasetDetailV2Response | null>(null);
  const [selectedDatasetName, setSelectedDatasetName] = useState("");
  const [selectedDatasetIsCached, setSelectedDatasetIsCached] = useState(false);
  const [selectedDatasetIsBundled, setSelectedDatasetIsBundled] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const detailRequestRef = useRef(0);

  const [consent, setConsent] = useState(false);
  const [localDataset, setLocalDataset] = useState<LocalDataset | null>(null);
  const [localError, setLocalError] = useState("");
  const [task, setTask] = useState<Task>("unsupervised");
  const [target, setTarget] = useState("");
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [publisher, setPublisher] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [licenseDeclaration, setLicenseDeclaration] = useState("");
  const [licenseUrl, setLicenseUrl] = useState("");
  const [attribution, setAttribution] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const fileRequestRef = useRef(0);
  const fileWorkerRef = useRef<Worker | null>(null);
  const [profiling, setProfiling] = useState(false);
  const [handoffPending, setHandoffPending] = useState(false);

  useEffect(() => {
    let active = true;
    let liveCatalogLoaded = false;
    readDatasetCatalogCache()
      .then((cached) => {
        if (!active || !cached || liveCatalogLoaded) return;
        setCatalog(cached.datasets);
        setCatalogError("Showing saved catalog metadata. Opened sample previews may be available offline; other dataset detail requests need a connection.");
        setCatalogLoading(false);
      })
      .catch(() => undefined);
    listDatasetsV2()
      .then((response) => {
        if (!active) return;
        liveCatalogLoaded = true;
        setCatalog(response.datasets);
        setCatalogError("");
        void writeDatasetCatalogCache(response).catch(() => undefined);
      })
      .catch(() => {
        if (active) setCatalogError((current) => current || (BUNDLED_CATALOG.length > 0
          ? "Showing the bundled catalog metadata. Live refresh and uncached sample previews need a connection."
          : "Registered catalog metadata is unavailable. Local tabular profiling still works without the API."));
      })
      .finally(() => { if (active) setCatalogLoading(false); });
    return () => {
      active = false;
      fileRequestRef.current += 1;
      fileWorkerRef.current?.terminate();
      fileWorkerRef.current = null;
    };
  }, []);

  const filteredCatalog = useMemo(() => {
    const query = catalogQuery.trim().toLowerCase();
    if (!query) return catalog;
    return catalog.filter((dataset) => [dataset.name, dataset.display_name, dataset.description, ...dataset.tags].some((value) => value.toLowerCase().includes(query)));
  }, [catalog, catalogQuery]);

  const selectCatalogDataset = async (dataset: DatasetMetaV2) => {
    setSelectedDatasetName(dataset.name);
    setSelectedDataset(null);
    setDetailLoading(true);
    setSelectedDatasetIsCached(false);
    setSelectedDatasetIsBundled(false);
    const requestId = ++detailRequestRef.current;
    let cachedLookupSettled = false;
    let cachedDetailAvailable = false;
    let liveDetailLoaded = false;
    let liveDetailFailed = false;
    const reportMissingDetail = () => {
      if (detailRequestRef.current === requestId && cachedLookupSettled && liveDetailFailed && !cachedDetailAvailable) {
        setSelectedDataset({ metadata: dataset, sample: [] });
        setSelectedDatasetIsBundled(true);
        setCatalogError("");
      }
    };
    void readDatasetDetailCache(dataset.name)
      .then((detail) => {
        cachedLookupSettled = true;
        if (detailRequestRef.current !== requestId) return;
        if (detail && !liveDetailLoaded) {
          cachedDetailAvailable = true;
          setSelectedDataset(detail);
          setSelectedDatasetIsCached(true);
          setDetailLoading(false);
        }
        reportMissingDetail();
      })
      .catch(() => { cachedLookupSettled = true; reportMissingDetail(); });
    try {
      const detail = await getDatasetDetailV2(dataset.name);
      liveDetailLoaded = true;
      if (detailRequestRef.current === requestId) {
        setSelectedDataset(detail);
        setSelectedDatasetIsCached(false);
        void writeDatasetDetailCache(detail).catch(() => undefined);
      }
    } catch {
      liveDetailFailed = true;
      reportMissingDetail();
    } finally {
      if (detailRequestRef.current === requestId) setDetailLoading(false);
    }
  };

  const resetLocalDataset = () => {
    void clearCsvHandoff().catch(() => setLocalError("The pending local handoff could not be removed from browser storage."));
    fileRequestRef.current += 1;
    fileWorkerRef.current?.terminate();
    fileWorkerRef.current = null;
    setProfiling(false);
    setLocalDataset(null);
    setLocalError("");
    setTask("unsupervised");
    setTarget("");
    setSelectedFeatures([]);
    setPublisher("");
    setSourceUrl("");
    setLicenseDeclaration("");
    setLicenseUrl("");
    setAttribution("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleFile = async (event: ChangeEvent<HTMLInputElement>) => {
    void clearCsvHandoff().catch(() => setLocalError("The previous local handoff could not be removed from browser storage."));
    const file = event.currentTarget.files?.[0];
    const requestId = ++fileRequestRef.current;
    fileWorkerRef.current?.terminate();
    fileWorkerRef.current = null;
    setLocalDataset(null);
    setLocalError("");
    setTarget("");
    setSelectedFeatures([]);
    setProfiling(Boolean(file));
    if (!file) return;
    try {
      if (!consent) throw new Error("Confirm local-only processing before selecting a file.");
      const extension = file.name.toLowerCase().split(".").at(-1);
      if (!extension || !["csv", "tsv", "txt", "json"].includes(extension)) throw new Error("Choose a .csv, .tsv, delimited .txt or row-object .json dataset.");
      const fileType = extension as LocalFileType;
      if (!ACCEPTED_TABULAR_MIME.has(file.type.toLowerCase())) throw new Error("The browser-reported MIME type is not an accepted tabular text type.");
      if (file.size === 0) throw new Error("The selected dataset is empty.");
      if (file.size > MAX_FILE_BYTES) throw new Error("Dataset exceeds the 10 MiB file limit.");

      const bytes = await file.arrayBuffer();
      if (fileRequestRef.current !== requestId) return;
      const worker = new Worker(new URL("./csv-profile.worker.ts", import.meta.url), { type: "module", name: "confluence-csv-profile" });
      fileWorkerRef.current = worker;
      worker.onmessage = (message: MessageEvent<CsvWorkerMessage>) => {
        if (message.data.request_id !== requestId || fileRequestRef.current !== requestId) return;
        worker.terminate();
        if (fileWorkerRef.current === worker) fileWorkerRef.current = null;
        setProfiling(false);
        if (message.data.ok) {
          setLocalDataset({ ...message.data.parsed, fileName: file.name, fileSize: message.data.file_size, sha256: message.data.sha256, sourceFile: file });
          setSelectedFeatures(message.data.parsed.profile.columns.filter((column) => column.inferred_type === "numeric").slice(0, 2).map((column) => column.name));
        } else {
          setLocalError(message.data.error);
        }
      };
      worker.onerror = () => {
        worker.terminate();
        if (fileWorkerRef.current === worker) fileWorkerRef.current = null;
        if (fileRequestRef.current === requestId) {
          setProfiling(false);
          setLocalError("The local dataset worker failed before returning a complete profile.");
        }
      };
      worker.postMessage({ request_id: requestId, bytes, file_type: fileType }, [bytes]);
    } catch (cause) {
      if (fileRequestRef.current === requestId) {
        setProfiling(false);
        setLocalError(cause instanceof Error ? cause.message : "The local CSV could not be parsed.");
      }
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const targetIndex = localDataset && target ? localDataset.columns.indexOf(target) : -1;
  const numericFeatureNames = localDataset?.profile.columns.filter((column) => column.inferred_type === "numeric" && column.name !== target).map((column) => column.name) ?? [];
  const catalogSampleFeatureCount = selectedDataset?.sample.length
    ? Math.max(...selectedDataset.sample.map((row) => row.length)) - 1
    : 0;
  const classBalance = useMemo(() => localDataset && task === "classification" && target
    ? countTargetValues(localDataset, target)
    : [], [localDataset, task, target]);
  const mappingProfile = useMemo(() => {
    if (!localDataset || task !== "classification" || !target || selectedFeatures.length < 2) return {
      completeRows: 0, classNames: [], pipelineEligibleRows: 0, pipelineClassNames: [],
      pipelineMissingFeatureCells: 0, pipelineInvalidFeatureRows: 0, missingTargetRows: 0,
    };
    const featureIndexes = selectedFeatures.map((name) => localDataset.columns.indexOf(name));
    const targetColumn = localDataset.columns.indexOf(target);
    const labels = new Set<string>();
    const pipelineLabels = new Set<string>();
    let pipelineEligibleRows = 0;
    let pipelineMissingFeatureCells = 0;
    let pipelineInvalidFeatureRows = 0;
    let missingTargetRows = 0;
    let completeRows = 0;
    for (const row of localDataset.rows) {
      const values = featureIndexes.map((index) => row[index]?.trim() ?? "");
      const label = row[targetColumn]?.trim() ?? "";
      if (!label) { missingTargetRows += 1; continue; }
      const missingCount = values.filter((value) => !value).length;
      const invalid = values.some((value) => Boolean(value) && !isFiniteMappedDecimal(value));
      if (invalid) { pipelineInvalidFeatureRows += 1; continue; }
      pipelineEligibleRows += 1;
      pipelineMissingFeatureCells += missingCount;
      pipelineLabels.add(label);
      if (missingCount) continue;
      completeRows += 1;
      labels.add(label);
    }
    return {
      completeRows, classNames: [...labels].sort((left, right) => left < right ? -1 : left > right ? 1 : 0),
      pipelineEligibleRows, pipelineClassNames: [...pipelineLabels].sort((left, right) => left < right ? -1 : left > right ? 1 : 0),
      pipelineMissingFeatureCells, pipelineInvalidFeatureRows, missingTargetRows,
    };
  }, [localDataset, task, target, selectedFeatures]);
  const targetCopyColumns = useMemo(() => {
    if (!localDataset || task !== "classification" || !target || targetIndex < 0) return [];
    return findExactTargetCopyColumns(localDataset.columns, localDataset.rows, target);
  }, [localDataset, task, target, targetIndex]);
  const selectedTargetCopyColumns = targetCopyColumns.filter(({ name }) => selectedFeatures.includes(name));
  const otherTargetCopyColumns = targetCopyColumns.filter(({ name }) => !selectedFeatures.includes(name));
  const mappingLimitReason = task !== "classification" ? "Choose Classification to hand off a supervised mapping."
    : !target ? "Choose a target column."
      : selectedFeatures.length < 2 || selectedFeatures.length > 10 ? "Choose 2–10 numeric feature columns."
        : mappingProfile.completeRows < 10 || mappingProfile.completeRows > 1000 ? `The selected mapping has ${mappingProfile.completeRows} complete rows; local visualization requires 10–1,000. No rows are silently sampled.`
          : mappingProfile.classNames.length < 2 || mappingProfile.classNames.length > 10 ? `The selected target has ${mappingProfile.classNames.length} nonblank classes; local visualization supports 2–10.`
            : [...selectedFeatures, target, ...mappingProfile.classNames].some((value) => value.length > 128) ? "Feature names, target name and class labels must be at most 128 characters."
              : null;
  const pipelineMappingLimitReason = task !== "classification" ? "Choose Classification to create a mapped pipeline."
    : !target ? "Choose a target column."
      : selectedFeatures.length < 2 || selectedFeatures.length > 10 ? "Choose 2–10 numeric feature columns."
      : mappingProfile.pipelineEligibleRows < 120 || mappingProfile.pipelineEligibleRows > 1000 ? `A mapped pipeline needs 120–1,000 eligible labeled rows; this mapping has ${mappingProfile.pipelineEligibleRows}. Blank numeric features are retained for training-only imputation. No rows are silently sampled.`
          : mappingProfile.pipelineClassNames.length !== 2 ? `A mapped pipeline requires exactly two target classes among eligible rows; this mapping has ${mappingProfile.pipelineClassNames.length}.`
            : [...selectedFeatures, target, ...mappingProfile.pipelineClassNames].some((value) => value.length > 128) ? "Feature names, target name and class labels must be at most 128 characters."
              : null;

  const chooseTarget = (nextTarget: string) => {
    setTarget(nextTarget);
    if (!localDataset) return;
    setSelectedFeatures((current) => {
      const eligible = localDataset.profile.columns.filter((column) => column.inferred_type === "numeric" && column.name !== nextTarget).map((column) => column.name);
      const next = current.filter((name) => eligible.includes(name)).slice(0, 10);
      for (const name of eligible) {
        if (next.length >= 2) break;
        if (!next.includes(name)) next.push(name);
      }
      return next;
    });
  };

  return (
    <div className="min-h-dvh bg-background text-foreground">
      <AppNavbar />
      <main className="mx-auto w-full max-w-[1500px] px-4 py-6 md:px-8 md:py-9">
        <header className="mb-7 border-b border-border pb-6">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">Data / inspect before compute</p>
          <h1 className="mt-2 text-3xl font-semibold tracking-tight md:text-4xl">Dataset Studio</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">Review registered datasets and profile bounded CSV, TSV, delimited TXT or row-object JSON files in this browser tab. Registered license strings are declarations with explicit evidence status. Local file contents are never sent to the catalog API or a model provider. They remain in memory unless you explicitly hand the dataset to a lab.</p>
          <p className="mt-2 text-xs text-muted-foreground">The existing synthetic generator and modeling workflow remain available in the <a href="/app" className="underline underline-offset-2">ML visualizer</a>.</p>
        </header>

        <section className="grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
          <section aria-labelledby="catalog-title" className="min-w-0">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div><h2 id="catalog-title" className="text-lg font-semibold">Registered catalog</h2><p className="mt-1 text-xs text-muted-foreground">Metadata only · {catalog.length ? `${catalog.length} registered entries` : "loading registry metadata"}</p></div>
              <label className="text-xs">Search catalog
                <input value={catalogQuery} onChange={(event) => setCatalogQuery(event.target.value)} placeholder="Name, description, tag" className="mt-1 block w-full min-w-52 rounded border border-border bg-card px-2.5 py-2 text-sm" />
              </label>
            </div>
            {catalogLoading && <p role="status" className="mt-4 text-sm text-muted-foreground">Loading registered dataset metadata…</p>}
            {catalogError && <p role="status" className="mt-4 rounded border border-border p-3 text-xs text-muted-foreground">{catalogError}</p>}
            {!catalogLoading && !catalogError && filteredCatalog.length === 0 && <p className="mt-4 text-sm text-muted-foreground">No registered datasets match this search.</p>}
            {filteredCatalog.length > 0 && <ul className="mt-4 max-h-[420px] divide-y divide-border overflow-y-auto rounded border border-border" aria-label="Registered datasets">
              {filteredCatalog.map((dataset) => <li key={dataset.name}>
                <button type="button" onClick={() => selectCatalogDataset(dataset)} aria-pressed={selectedDatasetName === dataset.name} className={`flex w-full items-center justify-between gap-3 px-3 py-2.5 text-left hover:bg-accent focus-visible:outline focus-visible:outline-2 focus-visible:outline-ring ${selectedDatasetName === dataset.name ? "bg-accent" : ""}`}>
                  <span className="min-w-0"><span className="block truncate text-sm font-medium">{dataset.display_name}</span><span className="mt-0.5 block text-[11px] text-muted-foreground">{dataset.family} · {dataset.n_rows.toLocaleString()} rows · {dataset.n_features} features</span></span>
                  <span className="shrink-0 rounded border border-border px-1.5 py-0.5 text-[10px] text-muted-foreground">{dataset.provenance_status === "verified" ? "Reviewed" : dataset.provenance_status === "restricted" ? "Restricted" : dataset.provenance_status === "not-applicable" ? "N/A" : "Unverified"}</span>
                </button>
              </li>)}
            </ul>}
            {detailLoading && <p role="status" className="mt-3 text-xs text-muted-foreground">Loading exact sample preview…</p>}
            {selectedDataset && <div className="mt-4 grid gap-4 rounded border border-border p-4 md:grid-cols-2">
              <DatasetInfoPanel dataset={selectedDataset.metadata} />
              <div className="min-w-0 overflow-x-auto">
                <h3 className="text-xs font-semibold">Actual catalog sample</h3>
                <p className="mt-1 text-[10px] text-muted-foreground">Five rows from the registered loader; no license status is inferred from sample values.</p>
                {selectedDatasetIsCached && <p role="status" className="mt-1 text-[10px] text-muted-foreground">Showing the previously loaded five-row sample saved in this browser. It is cached sample data, not a fresh dataset download.</p>}
                {selectedDatasetIsBundled && <p role="status" className="mt-1 text-[10px] text-muted-foreground">Showing bundled catalog metadata. The five-row sample preview needs a connection or a previous load in this browser.</p>}
                <table className="mt-2 w-full border-collapse text-left text-[10px]">
                  <thead><tr>{[...Array.from({ length: catalogSampleFeatureCount }, (_, index) => selectedDataset.metadata.feature_names[index] ?? `feature_${index + 1}`), selectedDataset.metadata.target_column ?? "label"].map((name) => <th key={name} className="border-b border-border px-1.5 py-1 font-medium">{name}</th>)}</tr></thead>
                  <tbody>{selectedDataset.sample.map((row, index) => <tr key={index}>{row.map((value, column) => <td key={column} className="border-b border-border/60 px-1.5 py-1 font-mono">{value}</td>)}</tr>)}</tbody>
                </table>
              </div>
            </div>}
          </section>

          <section aria-labelledby="local-title" className="min-w-0 rounded-lg border border-border p-4 md:p-5">
            <h2 id="local-title" className="text-lg font-semibold">Private local tabular profile</h2>
            <p className="mt-1 max-w-2xl text-xs leading-5 text-muted-foreground">This local intake accepts one UTF-8 CSV, TSV, delimited TXT or row-object JSON file (10 MiB maximum, 10,000 rows, 50 columns). The extension and browser MIME are checked, then strict text decoding, format-specific parsing, header uniqueness, row shape and resource limits are enforced. Parsing and descriptive summaries run in a dedicated same-origin worker within this browser page.</p>

            <label className="mt-4 flex items-start gap-2 rounded border border-border p-3 text-xs leading-5">
              <input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} className="mt-0.5" />
              <span><strong>Use the selected file locally in Dataset Studio.</strong> It is not uploaded or sent to providers. Clearing the profile removes in-page references. If you choose a lab handoff, the file is valid for 15 minutes in same-origin IndexedDB; it is deleted when consumed, replaced, or cleared, and an expired transfer is rejected and deleted when next checked.</span>
            </label>
            <label className="mt-3 block text-xs font-medium">Select a tabular file
              <input ref={fileInputRef} type="file" accept=".csv,.tsv,.txt,.json,text/csv,application/csv,text/plain,text/tab-separated-values,application/json,application/vnd.ms-excel" disabled={!consent} onChange={handleFile} className="mt-1.5 block w-full rounded border border-border bg-card p-2 text-xs disabled:opacity-50" />
            </label>
            {profiling && <p role="status" aria-live="polite" className="mt-2 text-xs text-muted-foreground">Profiling locally in a dedicated worker…</p>}
            {localError && <p role="alert" className="mt-3 rounded border border-destructive/40 p-3 text-xs text-destructive">{localError}</p>}

            {localDataset && <div className="mt-5 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-4">
                <div><h3 className="text-sm font-semibold">{localDataset.fileName}</h3><p className="mt-1 text-[11px] text-muted-foreground">{localDataset.rows.length.toLocaleString()} parsed rows · {localDataset.columns.length} columns · {formatBytes(localDataset.fileSize)}</p></div>
                <button type="button" onClick={resetLocalDataset} className="rounded border border-border px-2.5 py-1.5 text-xs">Clear local profile</button>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded bg-muted/30 p-3"><div className="text-[11px] text-muted-foreground">Exact file SHA-256</div><div className="mt-1 break-all font-mono text-[10px]">{localDataset.sha256}</div><p className="mt-1 text-[10px] text-muted-foreground">Hash of selected UTF-8 file bytes, including original row/column ordering; this is not a source checksum or a license proof.</p></div>
                <div className="rounded bg-muted/30 p-3"><div className="text-[11px] text-muted-foreground">Task and roles</div><label className="mt-2 block text-xs">Task
                  <select value={task} onChange={(event) => { const nextTask = event.target.value as Task; setTask(nextTask); if (nextTask === "unsupervised") setTarget(""); }} className="mt-1 block w-full rounded border border-border bg-card px-2 py-1.5"><option value="unsupervised">Unsupervised · no target</option><option value="classification">Classification</option><option value="regression">Regression</option></select>
                </label>
                  {task !== "unsupervised" && <label className="mt-2 block text-xs">Target column
                    <select value={target} onChange={(event) => chooseTarget(event.target.value)} className="mt-1 block w-full rounded border border-border bg-card px-2 py-1.5"><option value="">Select a target column</option>{localDataset.columns.map((column) => <option key={column} value={column}>{column}</option>)}</select>
                  </label>}
                  {task === "regression" && target && localDataset.profile.columns[targetIndex]?.inferred_type !== "numeric" && <p className="mt-2 text-[10px] text-muted-foreground">The selected regression target is not inferred as numeric. No model is run here; review encoding and task compatibility before using it in a lab.</p>}
                  {task === "classification" && <fieldset className="mt-3 rounded border border-border p-2">
                    <legend className="px-1 text-[11px] font-medium">Numeric feature mapping · {selectedFeatures.length} selected</legend>
                    <p className="mb-2 text-[10px] leading-4 text-muted-foreground">Choose 2–10 numeric input columns. The ML lab will revalidate this mapping before a run.</p>
                    <div className="grid max-h-32 gap-1 overflow-y-auto sm:grid-cols-2">{numericFeatureNames.map((name) => <label key={name} className="flex min-w-0 items-center gap-2 rounded px-1 py-1 text-[10px] text-muted-foreground hover:bg-accent/50"><input type="checkbox" checked={selectedFeatures.includes(name)} disabled={!selectedFeatures.includes(name) && selectedFeatures.length >= 10} onChange={(event) => setSelectedFeatures((current) => event.target.checked ? [...current, name] : current.filter((feature) => feature !== name))} /><span className="truncate">{name}</span></label>)}</div>
                    {numericFeatureNames.length < 2 && <p className="mt-1 text-[10px] text-amber-800 dark:text-amber-200">At least two numeric columns besides the target are needed for this local classifier path.</p>}
                  </fieldset>}
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="block text-xs">Publisher / author note
                  <input value={publisher} onChange={(event) => setPublisher(event.target.value)} maxLength={200} className="mt-1 block w-full rounded border border-border bg-card px-2 py-1.5" placeholder="Optional · user supplied" />
                </label>
                <label className="block text-xs">Source URL note
                  <input value={sourceUrl} onChange={(event) => setSourceUrl(event.target.value)} maxLength={500} className="mt-1 block w-full rounded border border-border bg-card px-2 py-1.5" placeholder="Optional · not verified" />
                </label>
                <label className="block text-xs">Declared license
                  <input value={licenseDeclaration} onChange={(event) => setLicenseDeclaration(event.target.value)} maxLength={120} className="mt-1 block w-full rounded border border-border bg-card px-2 py-1.5" placeholder="Optional · your declaration" />
                </label>
                <label className="block text-xs">License text URL note
                  <input value={licenseUrl} onChange={(event) => setLicenseUrl(event.target.value)} maxLength={500} className="mt-1 block w-full rounded border border-border bg-card px-2 py-1.5" placeholder="Optional · not verified" />
                </label>
                <label className="block text-xs sm:col-span-2">Attribution / preprocessing note
                  <textarea value={attribution} onChange={(event) => setAttribution(event.target.value)} maxLength={1000} rows={2} className="mt-1 block w-full resize-y rounded border border-border bg-card px-2 py-1.5" placeholder="Optional · user supplied notes" />
                </label>
              </div>
              <p className="rounded border border-border p-2 text-[11px] leading-5 text-muted-foreground"><strong className="text-foreground">Provenance status: unverified.</strong> These optional fields are in-memory declarations. The page does not validate authorship, upstream version, legal permission, or redistribution rights.</p>

              <div>
                <div className="flex flex-wrap items-center justify-between gap-2"><h3 className="text-sm font-semibold">Schema and roles</h3><span className="text-[10px] text-muted-foreground">Blank cells count as missing; values such as “NA” are kept as literal text.</span></div>
                <div className="mt-2 overflow-x-auto rounded border border-border">
                  <table className="w-full min-w-[500px] border-collapse text-left text-xs">
                    <thead><tr className="bg-muted/30 text-muted-foreground"><th className="px-2 py-2">Column</th><th className="px-2 py-2">Inferred type</th><th className="px-2 py-2">Role</th><th className="px-2 py-2">Missing</th><th className="px-2 py-2">Unique</th></tr></thead>
                    <tbody>{localDataset.profile.columns.map((column, index) => <tr key={column.name} className="border-t border-border/70"><th scope="row" className="px-2 py-2 font-mono font-medium">{column.name}</th><td className="px-2 py-2">{column.inferred_type}</td><td className="px-2 py-2">{targetIndex === index ? "Target" : selectedFeatures.includes(column.name) ? "Selected feature" : "Available"}</td><td className="px-2 py-2 font-mono">{column.missing_count} / {localDataset.rows.length}</td><td className="px-2 py-2 font-mono">{column.unique_count}</td></tr>)}</tbody>
                  </table>
                </div>
                <p className="mt-2 text-[10px] text-muted-foreground">Type inference recognizes only finite decimal/scientific-notation numbers. Target assignment is your choice; the parser does not infer semantic roles.</p>
              </div>

              {task === "classification" && target && <section aria-label="Target class balance"><h3 className="text-sm font-semibold">Target class balance · {target}</h3><ul className="mt-2 flex flex-wrap gap-2">{classBalance.slice(0, 20).map(([value, count]) => <li key={value} className="rounded border border-border px-2 py-1 text-xs"><span className="font-mono">{value}</span><span className="ml-2 text-muted-foreground">{count} · {(count / localDataset.rows.length * 100).toFixed(1)}%</span></li>)}</ul>{classBalance.length > 20 && <p className="mt-1 text-[10px] text-muted-foreground">Showing the 20 most frequent values of {classBalance.length} observed classes.</p>}</section>}

              {targetCopyColumns.length > 0 && <section className="rounded border border-amber-700/30 p-3 text-xs leading-5 text-muted-foreground" aria-label="Direct target-copy review">
                <h3 className="font-semibold text-foreground">Review a possible direct target copy</h3>
                <p className="mt-1">Columns {targetCopyColumns.map(({ name, comparableRows, totalRows }) => `${name} (${comparableRows}/${totalRows} rows compared)`).join(", ")} exactly match the target text on every row where both cells are nonblank. {selectedTargetCopyColumns.length > 0 ? `Selected model features: ${selectedTargetCopyColumns.map(({ name }) => name).join(", ")}. ` : "No exact-copy column is currently selected as a model feature. "}{otherTargetCopyColumns.length > 0 ? `Other exact-copy columns, including categorical or unselected fields: ${otherTargetCopyColumns.map(({ name }) => name).join(", ")}. ` : ""}This can indicate a copied target or an intentionally equivalent field. It is a review signal, not proof of leakage; this exact-text check does not detect indirect target proxies or establish split safety.</p>
              </section>}

              {task === "classification" && target && <section className="rounded border border-border p-3" aria-label="Local modeling handoff">
                <h3 className="text-sm font-semibold">Continue with local classification</h3>
                <p className="mt-1 text-xs leading-5 text-muted-foreground">Current mapping: {selectedFeatures.join(", ")} → {target} · {mappingProfile.completeRows} complete rows for the basic classifier · {mappingProfile.pipelineEligibleRows} pipeline-eligible rows · {mappingProfile.pipelineMissingFeatureCells} blank feature cells retained for training-only imputation · {mappingProfile.missingTargetRows} blank-target rows and {mappingProfile.pipelineInvalidFeatureRows} rows with malformed nonblank numeric values excluded. The original tabular file and selected mapping move through a one-time same-origin IndexedDB handoff, expire after 15 minutes, and are deleted when a lab reads them. Model execution remains a separate explicit action.</p>
                {mappingLimitReason && <p className="mt-2 text-xs text-amber-800 dark:text-amber-200">{mappingLimitReason}</p>}
                <button type="button" disabled={handoffPending || Boolean(mappingLimitReason)} onClick={async () => {
                  setHandoffPending(true);
                  setLocalError("");
                  try {
                    await saveCsvHandoff(localDataset.sourceFile, target, selectedFeatures);
                    window.location.assign("/app?localCsvHandoff=1");
                  } catch (cause) {
                    setLocalError(cause instanceof Error ? cause.message : "The local dataset could not be handed to the ML lab.");
                    setHandoffPending(false);
                  }
                }} className="mt-3 rounded bg-primary px-3 py-2 text-xs font-medium text-primary-foreground disabled:opacity-50">{handoffPending ? "Preparing local handoff…" : "Use this dataset in the ML lab"}</button>
                <div className="mt-3 border-t border-border pt-3">
                  <h4 className="text-xs font-semibold">Build a leakage-safe local pipeline</h4>
                  <p className="mt-1 text-xs leading-5 text-muted-foreground">This path requires 120–1,000 eligible rows and a binary target. Blank numeric feature cells are retained for median imputation fit only on training rows. Blank-target rows and malformed nonblank numeric values are excluded and counted above. The mapped data stays in this browser.</p>
                  {pipelineMappingLimitReason && <p className="mt-2 text-[10px] text-amber-800 dark:text-amber-200">{pipelineMappingLimitReason}</p>}
                  <button type="button" disabled={handoffPending || Boolean(pipelineMappingLimitReason)} onClick={async () => {
                    setHandoffPending(true);
                    setLocalError("");
                    try {
                      await saveCsvHandoff(localDataset.sourceFile, target, selectedFeatures);
                      window.location.assign("/labs/pipelines?pipelineCsvHandoff=1");
                    } catch (cause) {
                      setLocalError(cause instanceof Error ? cause.message : "The CSV could not be handed to the local pipeline.");
                      setHandoffPending(false);
                    }
                  }} className="mt-2 rounded border border-primary/50 px-3 py-2 text-xs font-medium text-primary hover:bg-accent disabled:opacity-50">{handoffPending ? "Preparing local handoff…" : "Use this dataset in Pipeline Engineering"}</button>
                </div>
              </section>}

              <div>
                <h3 className="text-sm font-semibold">Numeric feature distributions</h3>
                <p className="mt-1 text-[10px] text-muted-foreground">Quartiles use linear interpolation at position (n−1)q over sorted non-missing finite values.</p>
                <div className="mt-2 overflow-x-auto rounded border border-border"><table className="w-full min-w-[620px] border-collapse text-left text-xs"><thead><tr className="bg-muted/30 text-muted-foreground">{["Feature", "Min", "Q1", "Median", "Q3", "Max"].map((label) => <th key={label} className="px-2 py-2">{label}</th>)}</tr></thead><tbody>{localDataset.profile.columns.filter((column) => column.numeric).map((column) => <tr key={column.name} className="border-t border-border/70"><th scope="row" className="px-2 py-2 font-mono font-medium">{column.name}</th>{[column.numeric!.min, column.numeric!.q1, column.numeric!.median, column.numeric!.q3, column.numeric!.max].map((value, index) => <td key={index} className="px-2 py-2 font-mono">{Number(value).toPrecision(5)}</td>)}</tr>)}</tbody></table></div>
                {localDataset.profile.columns.filter((column) => column.numeric).length === 0 && <p className="mt-2 text-xs text-muted-foreground">No non-empty numeric columns were detected.</p>}
              </div>

              {localDataset.profile.columns.some((column) => column.categories) && <div>
                <h3 className="text-sm font-semibold">Categorical distributions · top five values</h3>
                <div className="mt-2 overflow-x-auto rounded border border-border"><table className="w-full min-w-[440px] border-collapse text-left text-xs"><thead><tr className="bg-muted/30 text-muted-foreground"><th className="px-2 py-2">Column</th><th className="px-2 py-2">Observed value</th><th className="px-2 py-2">Count</th></tr></thead><tbody>{localDataset.profile.columns.filter((column) => column.categories).flatMap((column) => column.categories!.map((category) => <tr key={`${column.name}:${category.value}`} className="border-t border-border/70"><th scope="row" className="px-2 py-1.5 font-mono font-medium">{column.name}</th><td className="max-w-72 truncate px-2 py-1.5">{category.value}</td><td className="px-2 py-1.5 font-mono">{category.count}</td></tr>))}</tbody></table></div>
              </div>}

              <div>
                <h3 className="text-sm font-semibold">Pairwise numeric correlations</h3>
                <p className="mt-1 text-[10px] text-muted-foreground">Pearson r uses pairwise complete rows for at most the first 10 numeric columns, to bound work. It describes association and does not establish causation.</p>
                {localDataset.profile.correlations.length > 0 ? <div className="mt-2 overflow-x-auto rounded border border-border"><table className="w-full min-w-[420px] border-collapse text-left text-xs"><thead><tr className="bg-muted/30 text-muted-foreground"><th className="px-2 py-2">Feature A</th><th className="px-2 py-2">Feature B</th><th className="px-2 py-2">Pearson r</th><th className="px-2 py-2">Complete pairs</th></tr></thead><tbody>{localDataset.profile.correlations.map((correlation) => <tr key={`${correlation.feature_a}:${correlation.feature_b}`} className="border-t border-border/70"><td className="px-2 py-1.5 font-mono">{correlation.feature_a}</td><td className="px-2 py-1.5 font-mono">{correlation.feature_b}</td><td className="px-2 py-1.5 font-mono">{correlation.pearson_r === null ? "undefined (constant / too few pairs)" : correlation.pearson_r.toFixed(5)}</td><td className="px-2 py-1.5 font-mono">{correlation.complete_pair_count}</td></tr>)}</tbody></table></div> : <p className="mt-2 text-xs text-muted-foreground">Need at least two numeric columns for correlation summaries.</p>}
              </div>

              <div>
                <h3 className="text-sm font-semibold">Sample browser · first 10 rows</h3>
                <p className="mt-1 text-[10px] text-muted-foreground">Row IDs are derived from the exact file SHA-256 plus one-based row position, so they are stable for this file content and order.</p>
                <div className="mt-2 max-h-64 overflow-auto rounded border border-border"><table className="w-full min-w-[560px] border-collapse text-left text-[10px]"><thead className="sticky top-0 bg-card"><tr><th className="px-2 py-1.5">Stable sample ID</th>{localDataset.columns.map((column) => <th key={column} className="px-2 py-1.5 font-medium">{column}</th>)}</tr></thead><tbody>{localDataset.rows.slice(0, 10).map((row, index) => <tr key={`${localDataset.sha256}:${index + 1}`} className="border-t border-border/60"><td title={`${localDataset.sha256}:${index + 1}`} className="px-2 py-1.5 font-mono">{localDataset.sha256.slice(0, 12)}:{index + 1}</td>{row.map((value, columnIndex) => <td key={columnIndex} className="max-w-48 truncate px-2 py-1.5">{value || <span className="text-muted-foreground">(blank)</span>}</td>)}</tr>)}</tbody></table></div>
              </div>

              <div className="rounded border border-amber-700/30 p-3 text-xs leading-5 text-muted-foreground">
                <h3 className="font-semibold text-foreground">Split and leakage status</h3>
                <p className="mt-1">No train/validation/test split has been created. This page performs descriptive profiling only. Schema-to-domain checks and target-proxy review have not been run; do not treat this preview as modeling-ready validation.</p>
              </div>

              <section className="rounded border border-border p-3" aria-label="Exact duplicate row profile">
                <h3 className="text-sm font-semibold">Exact duplicate rows</h3>
                <p className="mt-1 text-xs leading-5 text-muted-foreground">{localDataset.duplicate_rows.duplicate_row_count.toLocaleString()} repeated row occurrences across {localDataset.duplicate_rows.duplicate_group_count.toLocaleString()} repeated row values. This compares parsed cell strings exactly; repeated observations may be intentional and are not, by themselves, evidence of train/test leakage or non-independent samples.</p>
                {localDataset.duplicate_rows.sample_row_numbers.length > 0 && <p className="mt-1 text-[10px] text-muted-foreground">First repeated occurrences · data row numbers (header excluded): {localDataset.duplicate_rows.sample_row_numbers.join(", ")}</p>}
              </section>
            </div>}
          </section>
        </section>
      </main>
    </div>
  );
}
