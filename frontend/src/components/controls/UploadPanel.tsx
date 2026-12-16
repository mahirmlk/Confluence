"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import axios from "axios";
import { API_URL } from "@confluence/app-core/config";
import type { ExactDuplicateRowSummary, ParsedCsv } from "@confluence/datasets-core/csv-studio";

export interface LocalCsvRunInput {
  source: "local-csv";
  fileName: string;
  sha256: string;
  featureNames: string[];
  targetName: string;
  X: number[][];
  y: number[];
  classNames: string[];
  sourceRowCount: number;
  excludedRows: number;
  rowIds: string[];
}

interface UploadInfo extends Omit<ParsedCsv, "duplicate_rows"> {
  duplicate_rows: ExactDuplicateRowSummary | null;
  fileName: string;
  fileSize: number;
  sha256: string;
  nRows: number;
  legacySessionId?: string;
}
type CsvWorkerMessage =
  | { request_id: number; ok: true; file_size: number; sha256: string; parsed: ParsedCsv }
  | { request_id: number; ok: false; error: string };

interface UploadPanelProps {
  onDatasetReady: (dataset: LocalCsvRunInput | { source: "legacy-api"; datasetId: string; fileName: string }) => void;
  onClear: () => void;
  onStartRead?: () => void;
  initialHandoff?: { file: File; targetName: string; featureNames: string[] } | null;
}

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const numericValue = (value: string) => {
  if (!value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};

export function UploadPanel({ onDatasetReady, onClear, onStartRead, initialHandoff }: UploadPanelProps) {
  const [info, setInfo] = useState<UploadInfo | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [features, setFeatures] = useState<string[]>([]);
  const [target, setTarget] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const requestRef = useRef(0);
  const workerRef = useRef<Worker | null>(null);

  const readLocally = useCallback(async (selected: File, preferredTarget?: string, preferredFeatures?: string[]) => {
    const requestId = ++requestRef.current;
    workerRef.current?.terminate();
    workerRef.current = null;
    setLoading(true);
    setError("");
    setInfo(null);
    setFile(null);
    onStartRead?.();
    try {
      const extension = selected.name.toLowerCase().split(".").at(-1);
      if (!extension || !["csv", "tsv", "txt", "json"].includes(extension)) throw new Error("Choose a .csv, .tsv, delimited .txt or row-object .json dataset.");
      if (selected.size === 0 || selected.size > MAX_FILE_BYTES) throw new Error("Choose a non-empty dataset no larger than 10 MiB.");
      setFile(selected);
      if (!globalThis.crypto?.subtle) throw new Error("Secure-browser Web Crypto is required for local dataset fingerprinting.");
      const bytes = await selected.arrayBuffer();
      if (requestId !== requestRef.current) return;
      const worker = new Worker(new URL("../../app/datasets/csv-profile.worker.ts", import.meta.url), { type: "module", name: "confluence-csv-profile" });
      workerRef.current = worker;
      worker.onmessage = (event: MessageEvent<CsvWorkerMessage>) => {
        if (event.data.request_id !== requestId || requestId !== requestRef.current) return;
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
        setLoading(false);
        if (event.data.ok) {
          setInfo({ ...event.data.parsed, fileName: selected.name, fileSize: event.data.file_size, sha256: event.data.sha256, nRows: event.data.parsed.rows.length });
          setFile(selected);
          const numeric = event.data.parsed.profile.columns.filter((column) => column.inferred_type === "numeric").map((column) => column.name);
          const validHandoffMapping = preferredTarget !== undefined && preferredFeatures !== undefined
            && event.data.parsed.columns.includes(preferredTarget)
            && preferredFeatures.length >= 2 && preferredFeatures.length <= 10
            && new Set(preferredFeatures).size === preferredFeatures.length
            && preferredFeatures.every((name) => numeric.includes(name) && name !== preferredTarget);
          const invalidHandoffMapping = preferredTarget !== undefined && (preferredFeatures === undefined || !validHandoffMapping);
          const defaultFeatures = validHandoffMapping && preferredFeatures ? preferredFeatures : numeric.filter((name) => name !== preferredTarget).slice(0, 2);
          setFeatures(defaultFeatures);
          setTarget(invalidHandoffMapping ? "" : preferredTarget && event.data.parsed.columns.includes(preferredTarget) && !defaultFeatures.includes(preferredTarget)
            ? preferredTarget
            : event.data.parsed.columns.find((column) => !defaultFeatures.includes(column)) ?? "");
          if (invalidHandoffMapping) setError("The saved mapping does not match the CSV schema. Review feature and target roles before running.");
        } else setError(event.data.error);
      };
      worker.onerror = () => {
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
        if (requestId === requestRef.current) { setLoading(false); setError("The local CSV profile worker failed."); }
      };
      worker.postMessage({ request_id: requestId, bytes, file_type: extension as "csv" | "tsv" | "txt" | "json" }, [bytes]);
    } catch (cause) {
      if (requestId === requestRef.current) {
        setLoading(false);
        setError(cause instanceof Error ? cause.message : "The dataset could not be read locally.");
      }
    }
  }, [onStartRead]);

  useEffect(() => {
    if (initialHandoff) void readLocally(initialHandoff.file, initialHandoff.targetName, initialHandoff.featureNames);
  }, [initialHandoff, readLocally]);

  const runLocally = () => {
    if (!info || info.legacySessionId || features.length < 2 || features.length > 10 || !target || !file) return;
    const featureIndexes = features.map((name) => info.columns.indexOf(name));
    const targetIndex = info.columns.indexOf(target);
    const mapped = info.rows.flatMap((row, rowIndex) => {
      const x = featureIndexes.map((index) => numericValue(row[index] ?? ""));
      const label = row[targetIndex]?.trim() ?? "";
      return x.some((value) => value === null) || !label ? [] : [{ x: x as number[], label, rowId: `${info.sha256}:${rowIndex}` }];
    });
    const classNames = [...new Set(mapped.map((row) => row.label))].sort((a, b) => a < b ? -1 : a > b ? 1 : 0);
    if (mapped.length < 10 || mapped.length > 1000) { setError("Local classification needs 10–1,000 complete mapped rows. No rows were silently sampled."); return; }
    if (classNames.length < 2 || classNames.length > 10) { setError("Choose a target with 2–10 nonblank classes."); return; }
    if ([...features, target].some((name) => name.length > 128)) { setError("Selected feature and target names must be at most 128 characters for local run provenance."); return; }
    if (classNames.some((name) => name.length > 128)) { setError("Target class labels must be at most 128 characters for local visualization."); return; }
    setError("");
    onDatasetReady({
      source: "local-csv", fileName: info.fileName, sha256: info.sha256,
      featureNames: features, targetName: target,
      X: mapped.map((row) => row.x), y: mapped.map((row) => classNames.indexOf(row.label)),
      classNames, sourceRowCount: info.rows.length, excludedRows: info.rows.length - mapped.length, rowIds: mapped.map((row) => row.rowId),
    });
  };

  const sendToLegacyServer = async () => {
    if (!file || (info && (features.length !== 2 || !target))) return;
    setLoading(true);
    setError("");
    try {
      let sessionId = info?.legacySessionId;
      if (!sessionId) {
        const body = new FormData();
        body.append("file", file);
        const { data: upload } = await axios.post<{ session_id: string; columns: string[]; n_rows: number; sample: string[][] }>(`${API_URL}/api/datasets/upload`, body);
        sessionId = upload.session_id;
        if (!info) {
          const numericIndexes = upload.columns.map((_, index) => index).filter((index) => upload.sample.some((row) => (row[index] ?? "").trim() !== "") && upload.sample.every((row) => {
            const value = (row[index] ?? "").trim();
            return value === "" || Number.isFinite(Number(value));
          }));
          const inferred: ParsedCsv["profile"]["columns"] = upload.columns.map((name, index) => ({
            name, inferred_type: numericIndexes.includes(index) ? "numeric" : "categorical", missing_count: 0,
            non_missing_count: upload.sample.length, unique_count: new Set(upload.sample.map((row) => row[index] ?? "")).size,
            numeric: null, categories: null,
          }));
          const compatibilityInfo: UploadInfo = {
            columns: upload.columns, rows: upload.sample, profile: { columns: inferred, correlations: [], correlation_feature_limit: 10 },
            duplicate_rows: null,
            fileName: file.name, fileSize: file.size, sha256: "", nRows: upload.n_rows, legacySessionId: sessionId,
          };
          setInfo(compatibilityInfo);
          setFeatures(numericIndexes.slice(0, 2).map((index) => upload.columns[index]));
          setTarget(upload.columns.find((column, index) => numericIndexes.includes(index) && !numericIndexes.slice(0, 2).map((i) => upload.columns[i]).includes(column)) ?? "");
          setLoading(false);
          return;
        }
      }
      const { data } = await axios.post<{ dataset_id: string }>(`${API_URL}/api/datasets/map-columns`, {
        session_id: sessionId, x_columns: features, y_column: target, dataset_name: "uploaded",
      });
      // This path explicitly transfers the file and keeps the existing API route available.
      onDatasetReady({ source: "legacy-api", datasetId: data.dataset_id, fileName: info?.fileName ?? file.name });
    } catch (cause) {
      setError(axios.isAxiosError(cause) ? String(cause.response?.data?.detail || cause.message) : "The legacy server route failed.");
    } finally { setLoading(false); }
  };

  if (!info && file && error) return <div className="space-y-3 rounded-lg border border-border p-4">
    <div className="text-sm font-medium">{file.name} selected</div>
    <div className="text-xs text-red-500">{error}</div>
    <p className="text-xs text-muted-foreground">The file stayed in this browser. Choose the legacy action only if you consent to send it to the Confluence API.</p>
    <button onClick={() => void sendToLegacyServer()} disabled={loading} className="w-full rounded-md border border-border px-3 py-2 text-xs text-muted-foreground disabled:opacity-50">{loading ? "Sending to legacy server…" : "Send to legacy server API"}</button>
    <button onClick={() => { requestRef.current++; setFile(null); setError(""); onClear(); }} className="w-full text-xs text-muted-foreground">Clear selection</button>
  </div>;

  if (!info) return <div className={`border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${dragOver ? "border-primary bg-primary/5" : "border-border hover:border-primary/50"}`}
    onDragOver={(event) => { event.preventDefault(); setDragOver(true); }} onDragLeave={() => setDragOver(false)}
    onDrop={(event) => { event.preventDefault(); setDragOver(false); const selected = event.dataTransfer.files[0]; if (selected) void readLocally(selected); }}
    onClick={() => fileRef.current?.click()}>
    <input ref={fileRef} type="file" accept=".csv,.tsv,.txt,.json,text/csv,text/tab-separated-values,text/plain,application/json" className="hidden" onChange={(event) => { const selected = event.target.files?.[0]; if (selected) void readLocally(selected); event.target.value = ""; }} />
    <div className="text-sm text-muted-foreground mb-1">{loading ? "Profiling locally…" : "Drop a CSV, TSV, delimited TXT or row-object JSON file here, or click to browse"}</div>
    <div className="text-xs text-muted-foreground">Parsed in this browser · max 10 MiB · up to 10,000 rows</div>
    {error && <div className="text-xs text-red-500 mt-2">{error}</div>}
  </div>;

  const numeric = info.profile.columns.filter((column) => column.inferred_type === "numeric").map((column) => column.name);
  const targetOptions = info.legacySessionId ? numeric.filter((name) => !features.includes(name)) : info.columns.filter((name) => !features.includes(name));
  const mappedClassNames = !info.legacySessionId && features.length >= 2 && target
    ? [...new Set(info.rows.flatMap((row) => {
      const mappedValues = features.map((name) => numericValue(row[info.columns.indexOf(name)] ?? ""));
      const label = row[info.columns.indexOf(target)]?.trim() ?? "";
      return mappedValues.some((value) => value === null) || !label ? [] : [label];
    }))].sort((a, b) => a < b ? -1 : a > b ? 1 : 0)
    : [];
  return <div className="space-y-4">
    <div className="text-sm font-medium">{info.fileName} · {info.nRows} rows · {info.columns.length} columns</div>
    <div className="text-[10px] text-muted-foreground break-all">{info.sha256 ? `Local SHA-256: ${info.sha256}` : "Legacy server session; no local fingerprint was computed."}</div>
    <fieldset className="space-y-2 rounded-md border border-border p-2"><legend className="px-1 text-xs">Numeric features · {features.length} selected</legend>
      <p className="text-[10px] text-muted-foreground">Select 2–10 columns. More than two are projected to two principal components for display.</p>
      <div className="grid max-h-36 grid-cols-1 gap-1 overflow-y-auto sm:grid-cols-2">{numeric.map((name) => <label key={name} className="flex min-w-0 items-center gap-2 rounded px-1 py-1 text-[10px] text-muted-foreground hover:bg-accent/50"><input type="checkbox" checked={features.includes(name)} disabled={!features.includes(name) && features.length >= 10} onChange={(event) => { setFeatures((current) => event.target.checked ? [...current, name] : current.filter((feature) => feature !== name)); if (event.target.checked && name === target) setTarget(""); setError(""); }} /><span className="truncate">{name}</span></label>)}</div>
    </fieldset>
    <label className="block text-xs">Target<select value={target} onChange={(event) => { setTarget(event.target.value); setError(""); }} className="mt-1 w-full rounded-md border border-border bg-background p-2">
      <option value="">Select target</option>{targetOptions.map((name) => <option key={name}>{name}</option>)}
    </select></label>
    <div className="overflow-auto max-h-32 border border-border rounded-lg"><table className="w-full text-[10px] font-mono"><thead><tr>{info.columns.map((name) => <th key={name} className="px-2 py-1 text-left whitespace-nowrap">{name}</th>)}</tr></thead><tbody>{info.rows.slice(0, 5).map((row, index) => <tr key={index} className="border-t border-border">{row.map((cell, column) => <td key={column} className="px-2 py-0.5 whitespace-nowrap">{cell}</td>)}</tr>)}</tbody></table></div>
    {mappedClassNames.length >= 2 && <p className="text-[10px] text-muted-foreground break-words">Encoded class map: {mappedClassNames.map((name, index) => `${index} = ${name}`).join(" · ")}</p>}
    <div className="text-xs text-muted-foreground">Rows with missing selected features or a blank target are excluded; {info.rows.length} rows are profiled. The classifier fits all included rows for this visualization. With more than two selected features, PCA is fitted on all included rows for display; neither operation is a train/test metric.</div>
    {!info.legacySessionId && <button onClick={runLocally} disabled={loading || features.length < 2 || features.length > 10 || !target} className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">Use locally</button>}
    <button onClick={() => void sendToLegacyServer()} disabled={loading || features.length !== 2 || !target} className="w-full rounded-md border border-border px-3 py-2 text-xs text-muted-foreground disabled:opacity-50">{info.legacySessionId ? "Use this dataset via legacy server" : "Send to legacy server API"}</button>
    <div className="text-[10px] text-muted-foreground">The legacy route sends the selected file to FastAPI and currently requires a numeric target.</div>
    <button onClick={() => { requestRef.current++; workerRef.current?.terminate(); workerRef.current = null; setInfo(null); setFile(null); setError(""); onClear(); }} className="w-full text-xs text-muted-foreground">Clear local file</button>
    {error && <div className="text-xs text-red-500">{error}</div>}
  </div>;
}

