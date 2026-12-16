"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { compareGuestLabRunArtifacts } from "@confluence/compute-core/lab-artifact-contract";
import { downloadRunArtifactJson } from "@confluence/schemas/run-artifact-envelope";
import { downloadPipelineArtifactNotebook } from "@confluence/compute-core/pipeline-notebook-export";
import { deleteGuestLabArtifact, GUEST_LAB_ARTIFACTS_CHANGED_EVENT, GUEST_LAB_ARTIFACT_BYTES_LIMIT, importGuestLabArtifact, listGuestLabArtifacts, type GuestLabArtifactRecord } from "@confluence/storage-core/guest-runs";
import { SavedModelAutopsyReplay } from "./SavedModelAutopsyReplay";
import { SavedModelAutopsyComparison } from "./SavedModelAutopsyComparison";

const IMPORT_BYTES_LIMIT = GUEST_LAB_ARTIFACT_BYTES_LIMIT;
const COMPARISON_NUMBER = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });

function formatComparisonValue(value: number | null, unit: string) {
  if (value === null) return "unavailable";
  return unit === "pixels" || unit === "documents" || unit === "rows"
    ? new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(value)
    : COMPARISON_NUMBER.format(value);
}

export function GuestLabArtifactLibrary({ projectId, projectName }: { projectId: string; projectName: string }) {
  const [artifacts, setArtifacts] = useState<GuestLabArtifactRecord[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const items = await listGuestLabArtifacts(projectId);
      setArtifacts(items);
      setSelectedId((current) => items.some((item) => item.id === current) ? current : "");
      setBaselineId((current) => items.some((item) => item.id === current) ? current : items[0]?.id ?? "");
      setCandidateId((current) => items.some((item) => item.id === current) ? current : items[1]?.id ?? items[0]?.id ?? "");
      setError("");
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Saved lab artifacts could not be read."); }
    finally { setLoading(false); }
  }, [projectId]);
  useEffect(() => {
    const onChanged = () => { void refresh(); };
    window.addEventListener(GUEST_LAB_ARTIFACTS_CHANGED_EVENT, onChanged);
    void refresh();
    return () => window.removeEventListener(GUEST_LAB_ARTIFACTS_CHANGED_EVENT, onChanged);
  }, [refresh]);

  const baseline = artifacts.find((item) => item.id === baselineId);
  const candidate = artifacts.find((item) => item.id === candidateId);
  const bothModelAutopsy = baseline?.module_id === "model-autopsy" && candidate?.module_id === "model-autopsy";
  const comparison = useMemo(() => baseline && candidate
    ? compareGuestLabRunArtifacts(baseline.envelope, candidate.envelope)
    : null, [baseline, candidate]);

  const importFile = async (file: File) => {
    if (file.size <= 0 || file.size > IMPORT_BYTES_LIMIT) { setError("Choose a non-empty run artifact up to 2 MiB."); return; }
    setBusy(true);
    setError("");
    try {
      await importGuestLabArtifact(JSON.parse(await file.text()), projectId);
      await refresh();
    } catch (cause) { setError(cause instanceof Error ? cause.message : "The artifact could not be imported."); }
    finally { setBusy(false); }
  };

  const remove = async (artifact: GuestLabArtifactRecord) => {
    if (!window.confirm(`Delete the local ${artifact.module_id} artifact “${artifact.title}”?`)) return;
    setBusy(true);
    try { await deleteGuestLabArtifact(artifact.id); if (selectedId === artifact.id) setSelectedId(""); await refresh(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "The artifact could not be deleted."); }
    finally { setBusy(false); }
  };

  return <section className="mt-3 rounded border border-border bg-background/60 p-3" aria-label="Saved local lab artifacts">
    <div className="flex flex-wrap items-baseline justify-between gap-2">
      <div><h2 className="text-sm font-semibold">Saved lab artifacts · {artifacts.length}</h2><p className="text-[10px] text-muted-foreground">Project: {projectName}. Artifacts stay in this browser, are excluded from cloud sync, and replay as recorded results without recomputation.</p></div>
      <label className={`cursor-pointer rounded border border-border px-2 py-1.5 text-xs hover:bg-accent ${busy ? "pointer-events-none opacity-50" : ""}`} htmlFor="guest-lab-artifact-import">Import integrity-checked artifact</label>
      <input id="guest-lab-artifact-import" type="file" accept=".json,application/json" disabled={busy} className="sr-only" onChange={(event) => { const file = event.currentTarget.files?.[0]; event.currentTarget.value = ""; if (file) void importFile(file); }} />
    </div>
    {loading ? <p className="mt-2 text-xs text-muted-foreground" role="status">Loading local artifacts…</p> : artifacts.length === 0
      ? <p className="mt-2 text-xs text-muted-foreground">Save an envelope-producing lab run to add a schema- and checksum-checked, read-only record here. Checksums do not establish who produced the file.</p>
      : <ul className="mt-2 space-y-1" aria-label={`Local lab artifacts in ${projectName}`}>
        {artifacts.map((artifact) => <li key={artifact.id} className="rounded border border-border p-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0"><p className="truncate text-xs font-medium">{artifact.title}</p><p className="text-[10px] text-muted-foreground">{artifact.module_id} · {artifact.envelope.execution_mode.replaceAll("-", " ")} · {artifact.envelope.engine_id} · {Math.ceil(artifact.byte_length / 1024)} KiB · {new Date(artifact.created_at).toLocaleString()}</p><p className="truncate font-mono text-[9px] text-muted-foreground">Run {artifact.envelope.run_id} · SHA-256 {artifact.envelope.payload_sha256.slice(0, 16)}…</p></div>
            <div className="flex flex-wrap gap-1">
              <button type="button" onClick={() => setSelectedId((current) => current === artifact.id ? "" : artifact.id)} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent">{selectedId === artifact.id ? "Close replay" : "Inspect replay"}</button>
              <button type="button" onClick={() => downloadRunArtifactJson(`confluence-${artifact.module_id}-${artifact.envelope.run_id}.json`, artifact.envelope)} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent">Export JSON</button>
              {artifact.module_id === "pipeline-engineering" && <button type="button" onClick={() => {
                try { downloadPipelineArtifactNotebook(artifact.envelope); setError(""); }
                catch (cause) { setError(cause instanceof Error ? cause.message : "The Pipeline notebook could not be exported."); }
              }} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent">Export notebook</button>}
              <button type="button" onClick={() => void remove(artifact)} disabled={busy} className="rounded border border-border px-2 py-1 text-[10px] text-destructive hover:bg-accent disabled:opacity-50">Delete</button>
            </div>
          </div>
          {selectedId === artifact.id && <div className="mt-2 rounded bg-muted/40 p-2">
            <p className="text-[10px] font-semibold">{artifact.module_id === "model-autopsy" ? "Recorded replay · summary derived from saved labels; no model inference" : "Recorded replay · no computation ran"}</p><p className="text-[10px] text-muted-foreground">Configuration and payload passed schema, checksum and module-contract checks. This recorded payload is unsigned data; producer identity and scientific claims are not authenticated. It is never executed.</p>
            {artifact.module_id === "model-autopsy"
              ? <SavedModelAutopsyReplay payload={artifact.envelope.payload} runId={artifact.envelope.run_id} />
              : <pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-words text-[10px] leading-4">{JSON.stringify(artifact.envelope.payload, null, 2)}</pre>}
          </div>}
        </li>)}
      </ul>}
    {artifacts.length > 1 && <div className="mt-3 rounded border border-border p-2">
      <h3 className="text-xs font-semibold">Compare compatible saved results</h3>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <label className="text-[10px]">Baseline<select value={baselineId} onChange={(event) => setBaselineId(event.target.value)} className="mt-1 w-full rounded border border-border bg-background p-1.5">{artifacts.map((item) => <option key={item.id} value={item.id}>{item.module_id} · {item.title}</option>)}</select></label>
        <label className="text-[10px]">Candidate<select value={candidateId} onChange={(event) => setCandidateId(event.target.value)} className="mt-1 w-full rounded border border-border bg-background p-1.5">{artifacts.map((item) => <option key={item.id} value={item.id}>{item.module_id} · {item.title}</option>)}</select></label>
      </div>
      {comparison && !comparison.compatible && <p className="mt-2 text-[10px] text-muted-foreground">Comparison unavailable: {comparison.reason}</p>}
      {comparison?.compatible && <><p className="mt-2 text-[10px] text-muted-foreground">{comparison.reason}</p><div className="mt-1 grid gap-1 sm:grid-cols-2">{comparison.metrics.map((metric) => <p key={metric.name} className="rounded bg-muted/40 p-1.5 text-[10px]"><span className="font-medium">{metric.name}</span><br />Baseline {formatComparisonValue(metric.baseline, metric.unit)} {metric.unit} → candidate {formatComparisonValue(metric.candidate, metric.unit)} {metric.unit}{metric.delta === null ? "" : ` · Δ ${metric.delta >= 0 ? "+" : ""}${formatComparisonValue(metric.delta, metric.unit)} ${metric.unit}`}</p>)}</div></>}
      {bothModelAutopsy && baseline && candidate && <SavedModelAutopsyComparison
        baseline={{ envelope: baseline.envelope, title: baseline.title }}
        candidate={{ envelope: candidate.envelope, title: candidate.title }}
      />}
    </div>}
    {error && <p role="alert" className="mt-2 text-xs text-destructive">Lab artifact library: {error}</p>}
  </section>;
}
