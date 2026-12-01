"use client";

import React, { useCallback, useRef, useState } from "react";
import axios from "axios";
import { API_URL } from "@/lib/config";
import type { ParsedCsv } from "@/lib/datasets/csv-studio.cjs";

export interface LocalCsvRunInput {
  source: "local-csv";
  fileName: string;
  sha256: string;
  featureNames: [string, string];
  targetName: string;
  X: number[][];
  y: number[];
  classNames: string[];
  excludedRows: number;
}

interface UploadInfo extends ParsedCsv { fileName: string; fileSize: number; sha256: string; nRows: number; legacySessionId?: string }
type CsvWorkerMessage =
  | { request_id: number; ok: true; file_size: number; sha256: string; parsed: ParsedCsv }
  | { request_id: number; ok: false; error: string };

interface UploadPanelProps {
  onDatasetReady: (dataset: LocalCsvRunInput | { source: "legacy-api"; datasetId: string; fileName: string }) => void;
  onClear: () => void;
}

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const numericValue = (value: string) => {
  if (!value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};

export function UploadPanel({ onDatasetReady, onClear }: UploadPanelProps) {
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

  const readLocally = useCallback(async (selected: File) => {
    const requestId = ++requestRef.current;
    workerRef.current?.terminate();
    workerRef.current = null;
    setLoading(true);
    setError("");
    setInfo(null);
    setFile(null);
    try {
      const extension = selected.name.toLowerCase().split(".").at(-1);
      if (!extension || !["csv", "tsv", "txt"].includes(extension)) throw new Error("Choose a .csv, .tsv or .txt dataset.");
      if (selected.size === 0 || selected.size > MAX_FILE_BYTES) throw new Error("Choose a non-empty CSV no larger than 10 MiB.");
      if (extension !== "csv") {
        setFile(selected);
        setLoading(false);
        return;
      }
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
          setFeatures(numeric.slice(0, 2));
          setTarget(event.data.parsed.columns.find((column) => !numeric.slice(0, 2).includes(column)) ?? "");
        } else setError(event.data.error);
      };
      worker.onerror = () => {
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
        if (requestId === requestRef.current) { setLoading(false); setError("The local CSV profile worker failed."); }
      };
      worker.postMessage({ request_id: requestId, bytes }, [bytes]);
    } catch (cause) {
      if (requestId === requestRef.current) {
        setLoading(false);
        setError(cause instanceof Error ? cause.message : "The CSV could not be read locally.");
      }
    }
  }, []);

  const runLocally = () => {
    if (!info || info.legacySessionId || features.length !== 2 || !target || !file) return;
    const featureIndexes = features.map((name) => info.columns.indexOf(name));
    const targetIndex = info.columns.indexOf(target);
    const mapped = info.rows.flatMap((row) => {
      const x = featureIndexes.map((index) => numericValue(row[index] ?? ""));
      const label = row[targetIndex]?.trim() ?? "";
      return x.some((value) => value === null) || !label ? [] : [{ x: x as [number, number], label }];
    });
    const classNames = [...new Set(mapped.map((row) => row.label))].sort((a, b) => a < b ? -1 : a > b ? 1 : 0);
    if (mapped.length < 10 || mapped.length > 1000) { setError("Local classification needs 10–1,000 complete mapped rows. No rows were silently sampled."); return; }
    if (classNames.length < 2 || classNames.length > 10) { setError("Choose a target with 2–10 nonblank classes."); return; }
    if (classNames.some((name) => name.length > 128)) { setError("Target class labels must be at most 128 characters for local visualization."); return; }
    setError("");
    onDatasetReady({
      source: "local-csv", fileName: info.fileName, sha256: info.sha256,
      featureNames: features as [string, string], targetName: target,
      X: mapped.map((row) => row.x), y: mapped.map((row) => classNames.indexOf(row.label)),
      classNames, excludedRows: info.rows.length - mapped.length,
    });
  };

  const useLegacyServer = async () => {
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

  if (!info && file) return <div className="space-y-3 rounded-lg border border-border p-4">
    <div className="text-sm font-medium">{file.name} selected</div>
    <p className="text-xs text-muted-foreground">TSV/TXT parsing is not supported in the local CSV worker. Continue only if you want the file sent to the retained legacy API.</p>
    <button onClick={() => void useLegacyServer()} disabled={loading} className="w-full rounded-md border border-border px-3 py-2 text-xs text-muted-foreground disabled:opacity-50">{loading ? "Sending to legacy server…" : "Send to legacy server API"}</button>
    <button onClick={() => { requestRef.current++; setFile(null); setError(""); onClear(); }} className="w-full text-xs text-muted-foreground">Clear selection</button>
    {error && <div className="text-xs text-red-500">{error}</div>}
  </div>;

  if (!info) return <div className={`border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${dragOver ? "border-primary bg-primary/5" : "border-border hover:border-primary/50"}`}
    onDragOver={(event) => { event.preventDefault(); setDragOver(true); }} onDragLeave={() => setDragOver(false)}
    onDrop={(event) => { event.preventDefault(); setDragOver(false); const selected = event.dataTransfer.files[0]; if (selected) void readLocally(selected); }}
    onClick={() => fileRef.current?.click()}>
    <input ref={fileRef} type="file" accept=".csv,.tsv,.txt,text/csv,text/tab-separated-values,text/plain" className="hidden" onChange={(event) => { const selected = event.target.files?.[0]; if (selected) void readLocally(selected); event.target.value = ""; }} />
    <div className="text-sm text-muted-foreground mb-1">{loading ? "Profiling locally…" : "Drop a CSV file here or click to browse"}</div>
    <div className="text-xs text-muted-foreground">Parsed in this browser · max 10 MiB · up to 10,000 rows</div>
    {error && <div className="text-xs text-red-500 mt-2">{error}</div>}
  </div>;

  const numeric = info.profile.columns.filter((column) => column.inferred_type === "numeric").map((column) => column.name);
  const targetOptions = info.legacySessionId ? numeric.filter((name) => !features.includes(name)) : info.columns.filter((name) => !features.includes(name));
  return <div className="space-y-4">
    <div className="text-sm font-medium">{info.fileName} · {info.nRows} rows · {info.columns.length} columns</div>
    <div className="text-[10px] text-muted-foreground break-all">{info.sha256 ? `Local SHA-256: ${info.sha256}` : "Legacy server session; no local fingerprint was computed."}</div>
    <div className="grid grid-cols-2 gap-2">
      {[0, 1].map((slot) => <label key={slot} className="text-xs">Feature {slot + 1}<select value={features[slot] ?? ""} onChange={(event) => { const chosen = event.target.value; setFeatures((current) => { const next = [...current]; next[slot] = chosen; return next.filter((name, index) => name && next.indexOf(name) === index); }); if (chosen === target) setTarget(""); }} className="mt-1 w-full rounded-md border border-border bg-background p-2">
        <option value="">Select numeric feature</option>{numeric.filter((name) => name === features[slot] || !features.includes(name)).map((name) => <option key={name}>{name}</option>)}
      </select></label>)}
    </div>
    <label className="block text-xs">Target<select value={target} onChange={(event) => setTarget(event.target.value)} className="mt-1 w-full rounded-md border border-border bg-background p-2">
      <option value="">Select target</option>{targetOptions.map((name) => <option key={name}>{name}</option>)}
    </select></label>
    <div className="overflow-auto max-h-32 border border-border rounded-lg"><table className="w-full text-[10px] font-mono"><thead><tr>{info.columns.map((name) => <th key={name} className="px-2 py-1 text-left whitespace-nowrap">{name}</th>)}</tr></thead><tbody>{info.rows.slice(0, 5).map((row, index) => <tr key={index} className="border-t border-border">{row.map((cell, column) => <td key={column} className="px-2 py-0.5 whitespace-nowrap">{cell}</td>)}</tr>)}</tbody></table></div>
    <div className="text-xs text-muted-foreground">Only complete rows are used; {info.rows.length} rows are profiled. No train/test metric is implied by the decision surface.</div>
    {!info.legacySessionId && <button onClick={runLocally} disabled={loading || features.length !== 2 || !target} className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">Use locally</button>}
    <button onClick={() => void useLegacyServer()} disabled={loading || features.length !== 2 || !target} className="w-full rounded-md border border-border px-3 py-2 text-xs text-muted-foreground disabled:opacity-50">{info.legacySessionId ? "Use this dataset via legacy server" : "Send to legacy server API"}</button>
    <div className="text-[10px] text-muted-foreground">The legacy route sends the selected file to FastAPI and currently requires a numeric target.</div>
    <button onClick={() => { requestRef.current++; workerRef.current?.terminate(); workerRef.current = null; setInfo(null); setFile(null); setError(""); onClear(); }} className="w-full text-xs text-muted-foreground">Clear local file</button>
    {error && <div className="text-xs text-red-500">{error}</div>}
  </div>;
}
