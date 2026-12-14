"use client";

import React, { useState, useCallback } from "react";
import axios from "axios";
import { API_URL } from "@confluence/app-core/config";
import { parseCsvText } from "@confluence/datasets-core/csv-studio";

interface InlineDataEditorProps {
  onDatasetReady: (datasetId: string, name: string) => void;
  onLocalHandoff: (file: File, targetName: string, featureNames: string[]) => void;
}

const MAX_INLINE_BYTES = 10 * 1024 * 1024;
const INLINE_CSV_LIMITS = { maxRows: 10000, maxColumns: 50, maxCellLength: 100000 };

export function InlineDataEditor({ onDatasetReady, onLocalHandoff }: InlineDataEditorProps) {
  const [csvText, setCsvText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [preview, setPreview] = useState<{ headers: string[]; rows: string[][] } | null>(null);

  const parseCSV = useCallback((text: string) => {
    if (!text.trim()) { setPreview(null); setError(null); return; }
    if (new TextEncoder().encode(text).byteLength > MAX_INLINE_BYTES) {
      setPreview(null);
      setError("Pasted CSV must be no larger than 10 MiB.");
      return;
    }
    try {
      const parsed = parseCsvText(text, INLINE_CSV_LIMITS);
      setPreview({ headers: parsed.columns, rows: parsed.rows.slice(0, 5) });
      setError(null);
    } catch (cause) {
      setPreview(null);
      setError(cause instanceof Error ? cause.message : "Could not parse CSV text.");
    }
  }, []);

  const handleTextChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const val = e.target.value;
    setCsvText(val);
    parseCSV(val);
  };

  const handlePaste = (e: React.ClipboardEvent) => {
    setTimeout(() => parseCSV((e.target as HTMLTextAreaElement).value), 0);
  };

  const getParsed = () => {
    if (new TextEncoder().encode(csvText).byteLength > MAX_INLINE_BYTES) {
      setError("Pasted CSV must be no larger than 10 MiB.");
      return null;
    }
    try { return parseCsvText(csvText, INLINE_CSV_LIMITS); }
    catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not parse CSV text.");
      return null;
    }
  };

  const handleLocalSubmit = () => {
    const parsed = getParsed();
    if (!parsed) return;
    const bytes = new TextEncoder().encode(csvText).byteLength;
    if (!bytes || bytes > MAX_INLINE_BYTES) { setError("Pasted CSV must be non-empty and no larger than 10 MiB."); return; }
    const numericNames = parsed.profile.columns.filter((column) => column.inferred_type === "numeric").map((column) => column.name);
    const targetName = parsed.columns.at(-1) ?? "";
    const featureNames = numericNames.filter((name) => name !== targetName).slice(0, 10);
    if (featureNames.length < 2) {
      setError("Pasted data must contain at least two numeric feature columns. You can still use the explicit legacy API option for numeric targets.");
      return;
    }
    onLocalHandoff(new File([csvText], "pasted-dataset.csv", { type: "text/csv" }), targetName, featureNames);
  };

  const handleLegacySubmit = async () => {
    const parsed = getParsed();
    if (!parsed) return;
    const numeric = parsed.profile.columns.map((column, index) => ({ column, index })).filter(({ column }) => column.inferred_type === "numeric");
    if (numeric.length < 2) { setError("The legacy route requires at least two numeric columns."); return; }
    const features = numeric.slice(0, -1);
    const target = numeric.at(-1)!;
    const points: number[][] = [];
    const labels: number[] = [];
    for (const row of parsed.rows) {
      const x = features.map(({ index }) => Number(row[index]));
      const label = Number(row[target.index] ?? "");
      if (x.every(Number.isFinite) && Number.isInteger(label)) { points.push(x); labels.push(label); }
    }
    if (points.length < 2) { setError("Need at least two complete numeric rows with integer target labels."); return; }
    setLoading(true);
    setError(null);
    try {
      const { data } = await axios.post<{ dataset_id: string }>(`${API_URL}/api/datasets/custom`, {
        points, labels, dataset_name: "inline",
      });
      onDatasetReady(data.dataset_id, "inline");
    } catch (err: unknown) {
      const msg = axios.isAxiosError(err) ? err.response?.data?.detail || err.message : "Failed to load data";
      setError(String(msg));
    } finally { setLoading(false); }
  };

  return (
    <div className="space-y-3">
      <textarea
        value={csvText}
        onChange={handleTextChange}
        onPaste={handlePaste}
        placeholder={"x1,x2,label\n1.5,2.3,red\n-0.5,1.2,blue\n3.1,-0.8,red"}
        aria-label="Paste CSV data"
        className="w-full h-32 rounded-md border border-border bg-background px-3 py-2 max-md:min-h-[48px] max-md:text-[16px] text-xs font-mono text-foreground resize-none placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
      />

      {preview && (
        <div className="overflow-auto max-h-24 border border-border rounded-lg" aria-label="CSV preview">
          <table className="w-full text-[10px] font-mono">
            <thead><tr className="bg-muted/50">{preview.headers.map((h, i) => <th key={i} className="px-2 py-1 text-left text-muted-foreground whitespace-nowrap">{h}</th>)}</tr></thead>
            <tbody>{preview.rows.map((row, i) => <tr key={i} className="border-t border-border">{row.map((cell, j) => <td key={j} className="px-2 py-0.5 text-foreground whitespace-nowrap">{cell}</td>)}</tr>)}</tbody>
          </table>
        </div>
      )}

      <button onClick={handleLocalSubmit} disabled={loading || !csvText.trim()} className="w-full px-3 py-2 rounded-md bg-primary text-primary-foreground text-sm font-medium hover:bg-primary/90 disabled:opacity-50 transition-colors">
        Use locally in workspace
      </button>
      <button onClick={() => void handleLegacySubmit()} disabled={loading || !csvText.trim()} className="w-full px-3 py-2 rounded-md border border-border text-xs text-muted-foreground disabled:opacity-50">
        {loading ? "Sending…" : "Send numeric data to legacy server API"}
      </button>
      <p className="text-[10px] text-muted-foreground">Local parsing keeps pasted data in this browser and opens the column mapper before computation (maximum 10 MiB, 10,000 rows and 50 columns). The legacy option sends numeric rows to the retained FastAPI route.</p>
      {error && <div role="alert" className="text-xs text-red-500">{error}</div>}
    </div>
  );
}
