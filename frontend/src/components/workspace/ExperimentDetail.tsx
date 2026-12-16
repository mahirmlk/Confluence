"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  createGuestExperimentManifest,
  listGuestExperiments,
  listGuestProjects,
  listGuestRunAnnotations,
  listGuestRunLineage,
  listGuestRuns,
  saveGuestExperimentNotes,
  setGuestExperimentBaseline,
  type GuestExperiment,
  type GuestProject,
  type GuestRunAnnotation,
  type GuestRunLineage,
  type GuestRunSnapshot,
} from "@confluence/storage-core/guest-runs";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";

function downloadText(text: string, filename: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

async function downloadRun(run: GuestRunSnapshot, parentRunId: string | null) {
  const envelope = await createRunArtifactEnvelope({
    run_id: run.id,
    module_id: "classical-ml",
    execution_mode: "live-local",
    created_at: run.created_at,
    engine_id: "PyodideEngine",
    provenance: run.provenance as unknown as Record<string, unknown>,
    config_field: "config",
    payload: { ...run, lineage: { parent_run_id: parentRunId } },
  });
  downloadText(JSON.stringify(envelope), `confluence-run-${run.created_at.slice(0, 10)}-${run.id.slice(0, 8)}.json`);
}

export function ExperimentDetail({ experimentId }: { experimentId: string }) {
  const [experiments, setExperiments] = useState<GuestExperiment[]>([]);
  const [runs, setRuns] = useState<GuestRunSnapshot[]>([]);
  const [projects, setProjects] = useState<GuestProject[]>([]);
  const [annotations, setAnnotations] = useState<Record<string, GuestRunAnnotation>>({});
  const [lineage, setLineage] = useState<Record<string, GuestRunLineage>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [notesDraft, setNotesDraft] = useState("");
  const [tagsDraft, setTagsDraft] = useState("");
  const [baselineDraft, setBaselineDraft] = useState("");

  const reload = useCallback(async () => {
    setLoading(true);
    try {
      const [loadedExperiments, loadedRuns, loadedProjects, loadedAnnotations, loadedLineage] = await Promise.all([
        listGuestExperiments(),
        listGuestRuns(),
        listGuestProjects(),
        listGuestRunAnnotations(),
        listGuestRunLineage(),
      ]);
      setExperiments(loadedExperiments);
      setRuns(loadedRuns);
      setProjects(loadedProjects);
      setAnnotations(loadedAnnotations);
      setLineage(loadedLineage);
      const found = loadedExperiments.find((experiment) => experiment.id === experimentId);
      if (found) {
        setNotesDraft(found.notes);
        setTagsDraft(found.tags.join(", "));
        setBaselineDraft(found.baseline_run_id ?? "");
      }
      setError("");
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Could not read this experiment from the local workspace.");
    } finally {
      setLoading(false);
    }
  }, [experimentId]);

  useEffect(() => { void reload(); }, [reload]);

  const experiment = useMemo(
    () => experiments.find((item) => item.id === experimentId) ?? null,
    [experiments, experimentId],
  );
  const memberRuns = useMemo(
    () => runs
      .filter((run) => annotations[run.id]?.experiment_id === experimentId)
      .sort((a, b) => a.created_at.localeCompare(b.created_at)),
    [runs, annotations, experimentId],
  );
  const childExperiments = useMemo(
    () => experiments.filter((item) => item.parent_experiment_id === experimentId),
    [experiments, experimentId],
  );
  const parentExperiment = experiment?.parent_experiment_id
    ? experiments.find((item) => item.id === experiment.parent_experiment_id) ?? null
    : null;
  const projectName = experiment
    ? projects.find((project) => project.id === experiment.project_id)?.name ?? experiment.project_id
    : null;

  if (loading) {
    return (
      <div className="mx-auto max-w-5xl px-4 pb-16 pt-10 sm:px-6">
        <p className="text-sm text-muted-foreground" role="status">Loading experiment…</p>
      </div>
    );
  }

  if (!experiment) {
    return (
      <div className="mx-auto max-w-5xl px-4 pb-16 pt-10 sm:px-6">
        <h1 className="text-2xl font-semibold">Experiment not found</h1>
        <p className="mt-3 text-sm text-muted-foreground" role="status">
          No experiment with this id exists in this browser&apos;s local workspace. It may have been deleted, or this link came from another browser/profile.
        </p>
        <p className="mt-3">
          <Link href="/workspace" className="underline underline-offset-4 hover:text-foreground">← Back to workspace</Link>
        </p>
      </div>
    );
  }

  const saveNotes = async () => {
    try {
      const tags = tagsDraft.split(",").map((tag) => tag.trim()).filter(Boolean).slice(0, 10);
      const saved = await saveGuestExperimentNotes(experiment.id, notesDraft.slice(0, 2000), tags);
      setExperiments((current) => current.map((item) => (item.id === saved.id ? saved : item)));
      setStatus("Experiment notes and tags saved locally.");
      setError("");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not save experiment notes.");
    }
  };

  const saveBaseline = async () => {
    try {
      const saved = await setGuestExperimentBaseline(experiment.id, baselineDraft || null);
      setExperiments((current) => current.map((item) => (item.id === saved.id ? saved : item)));
      setStatus(baselineDraft ? "Experiment baseline updated." : "Experiment baseline cleared.");
      setError("");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not update the experiment baseline.");
    }
  };

  const downloadManifest = () => {
    const manifest = createGuestExperimentManifest(experiment, runs, annotations, lineage);
    downloadText(JSON.stringify(manifest, null, 2), `confluence-experiment-${experiment.id.slice(0, 8)}-manifest.json`);
  };

  return (
    <div className="mx-auto max-w-5xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Experiment · {projectName}</p>
        <h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">{experiment.title}</h1>
        <p className="mt-3 text-sm text-muted-foreground">
          Created {new Date(experiment.created_at).toLocaleString()} · updated {new Date(experiment.updated_at).toLocaleString()}
          {experiment.cloud_revision !== undefined && (
            <> · cloud revision {experiment.cloud_revision} ({experiment.cloud_synced_updated_at === experiment.updated_at ? "local edits acknowledged" : "local edits pending sync"})</>
          )}
        </p>
        {parentExperiment && (
          <p className="mt-2 text-sm">
            <span className="text-muted-foreground">Branched from </span>
            <Link href={`/experiments/${parentExperiment.id}`} className="underline underline-offset-4 hover:text-foreground">{parentExperiment.title}</Link>
          </p>
        )}
        <p className="mt-3 flex flex-wrap gap-3">
          <Link href="/workspace" className="rounded-lg border border-border px-4 py-2 text-sm hover:bg-secondary">← Workspace</Link>
          <Link href="/app" className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Open ML lab</Link>
        </p>
      </header>

      {error && <p className="mt-4 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}
      {status && <p className="mt-4 text-sm text-muted-foreground" role="status">{status}</p>}

      <section className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="notes-title">
        <h2 id="notes-title" className="text-lg font-semibold">Notes and tags</h2>
        <label className="mt-3 block text-sm">
          <span className="text-muted-foreground">Notes (mutable metadata; run snapshots stay immutable)</span>
          <textarea aria-label="Experiment notes" value={notesDraft} onChange={(event) => setNotesDraft(event.target.value)} rows={4} maxLength={2000} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
        <label className="mt-3 block max-w-md text-sm">
          <span className="text-muted-foreground">Tags (comma-separated, up to 10)</span>
          <input aria-label="Experiment tags" type="text" value={tagsDraft} onChange={(event) => setTagsDraft(event.target.value)} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
        <div className="mt-3 flex flex-wrap gap-2">
          <button type="button" onClick={() => void saveNotes()} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Save notes and tags</button>
          <button type="button" onClick={downloadManifest} className="rounded-lg border border-border px-4 py-2 text-sm hover:bg-secondary">Export manifest JSON</button>
        </div>
      </section>

      <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="baseline-title">
        <h2 id="baseline-title" className="text-lg font-semibold">Baseline</h2>
        <p className="mt-2 text-sm text-muted-foreground">
          {experiment.baseline_run_id
            ? <>Current baseline: <span className="font-mono">{memberRuns.find((run) => run.id === experiment.baseline_run_id)?.title ?? experiment.baseline_run_id.slice(0, 8)}</span></>
            : "No baseline set for this experiment yet."}
        </p>
        <div className="mt-3 flex flex-wrap items-end gap-3">
          <label className="text-sm">
            <span className="text-muted-foreground">Baseline run</span>
            <select aria-label="Experiment baseline run" value={baselineDraft} onChange={(event) => setBaselineDraft(event.target.value)} className="mt-1 block max-w-xs rounded-md border border-border bg-background px-2 py-1.5">
              <option value="">None</option>
              {memberRuns.map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
            </select>
          </label>
          <button type="button" onClick={() => void saveBaseline()} disabled={memberRuns.length === 0} className="rounded-lg border border-border px-4 py-2 text-sm hover:bg-secondary disabled:opacity-40">
            Save baseline
          </button>
        </div>
      </section>

      <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="members-title">
        <h2 id="members-title" className="text-lg font-semibold">Member runs ({memberRuns.length})</h2>
        {memberRuns.length === 0 ? (
          <p className="mt-3 text-sm text-muted-foreground" role="status">No runs assigned to this experiment yet. Assign runs from the ML lab workspace panel.</p>
        ) : (
          <ul className="mt-4 space-y-2">
            {memberRuns.map((run) => (
              <li key={run.id} className="rounded-lg border border-border bg-background p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-sm font-medium">
                    {run.title}
                    {run.id === experiment.baseline_run_id && <span className="ml-2 rounded-full border border-emerald-700/40 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-800 dark:text-emerald-300">baseline</span>}
                  </span>
                  <span className="font-mono text-[11px] text-muted-foreground">{new Date(run.created_at).toLocaleString()} · {run.id.slice(0, 8)}</span>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">{run.config.family} · {run.config.algorithm} · {run.config.dataset_name} · noise {run.config.noise} · n={run.config.n_samples}</p>
                <div className="mt-2 flex flex-wrap gap-2">
                  <button type="button" onClick={() => void downloadRun(run, lineage[run.id]?.parent_run_id ?? null)} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary">Export JSON</button>
                  <Link href="/workspace" className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary">Compare in workspace</Link>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {childExperiments.length > 0 && (
        <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="children-title">
          <h2 id="children-title" className="text-lg font-semibold">Branched experiments</h2>
          <ul className="mt-3 space-y-2">
            {childExperiments.map((child) => (
              <li key={child.id} className="rounded-lg border border-border bg-background p-3">
                <Link href={`/experiments/${child.id}`} className="font-medium underline-offset-4 hover:underline">{child.title}</Link>
                <span className="text-sm text-muted-foreground"> · updated {new Date(child.updated_at).toLocaleDateString()}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
