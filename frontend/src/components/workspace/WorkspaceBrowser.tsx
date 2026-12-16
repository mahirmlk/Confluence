"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  clearGuestWorkspace,
  compareGuestRuns,
  createGuestExperimentManifest,
  getGuestBaselineRunId,
  listGuestExperiments,
  listGuestProjects,
  listGuestRunAnnotations,
  listGuestRunDrafts,
  listGuestRunLineage,
  listGuestRuns,
  setGuestBaselineRun,
  type GuestExperiment,
  type GuestProject,
  type GuestRunAnnotation,
  type GuestRunDraft,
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

export function WorkspaceBrowser() {
  const [runs, setRuns] = useState<GuestRunSnapshot[]>([]);
  const [projects, setProjects] = useState<GuestProject[]>([]);
  const [experiments, setExperiments] = useState<GuestExperiment[]>([]);
  const [lineage, setLineage] = useState<Record<string, GuestRunLineage>>({});
  const [annotations, setAnnotations] = useState<Record<string, GuestRunAnnotation>>({});
  const [drafts, setDrafts] = useState<GuestRunDraft[]>([]);
  const [baselines, setBaselines] = useState<Record<string, string | null>>({});
  const [projectFilter, setProjectFilter] = useState<string>("all");
  const [baselineId, setBaselineId] = useState<string>("");
  const [candidateId, setCandidateId] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");

  const reload = useCallback(async () => {
    setLoading(true);
    try {
      const [loadedRuns, loadedProjects, loadedExperiments, loadedLineage, loadedAnnotations, loadedDrafts] = await Promise.all([
        listGuestRuns(),
        listGuestProjects(),
        listGuestExperiments(),
        listGuestRunLineage(),
        listGuestRunAnnotations(),
        listGuestRunDrafts(),
      ]);
      setRuns(loadedRuns);
      setProjects(loadedProjects);
      setExperiments(loadedExperiments);
      setLineage(loadedLineage);
      setAnnotations(loadedAnnotations);
      setDrafts(loadedDrafts);
      const baselineEntries = await Promise.all(
        loadedProjects.map(async (project) => [project.id, await getGuestBaselineRunId(project.id)] as const),
      );
      setBaselines(Object.fromEntries(baselineEntries));
      setError("");
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Could not read the local workspace from this browser.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void reload(); }, [reload]);

  const visibleRuns = useMemo(() => {
    // Runs carry project assignment via annotations created by the store.
    if (projectFilter === "all") return runs;
    return runs.filter((run) => annotations[run.id]?.project_id === projectFilter || (projectFilter === "default" && !annotations[run.id]?.project_id));
  }, [runs, annotations, projectFilter]);

  const childrenByParent = useMemo(() => {
    const map = new Map<string | null, GuestRunSnapshot[]>();
    for (const run of visibleRuns) {
      const parent = lineage[run.id]?.parent_run_id ?? null;
      const key = parent && visibleRuns.some((candidate) => candidate.id === parent) ? parent : null;
      map.set(key, [...(map.get(key) ?? []), run]);
    }
    for (const siblings of map.values()) siblings.sort((a, b2) => a.created_at.localeCompare(b2.created_at));
    return map;
  }, [visibleRuns, lineage]);

  const treeRows = useMemo(() => {
    const rows: Array<{ run: GuestRunSnapshot; depth: number }> = [];
    const visited = new Set<string>();
    const walk = (parent: string | null, depth: number) => {
      for (const run of childrenByParent.get(parent) ?? []) {
        if (visited.has(run.id)) continue;
        visited.add(run.id);
        rows.push({ run, depth });
        walk(run.id, depth + 1);
      }
    };
    walk(null, 0);
    for (const run of visibleRuns) {
      if (!visited.has(run.id)) rows.push({ run, depth: 0 });
    }
    return rows;
  }, [childrenByParent, visibleRuns]);

  const baselineRun = runs.find((run) => run.id === baselineId) ?? null;
  const candidateRun = runs.find((run) => run.id === candidateId) ?? null;
  const comparison = baselineRun && candidateRun && baselineRun.id !== candidateRun.id
    ? compareGuestRuns(baselineRun, candidateRun)
    : null;

  const experimentTitle = (id: string | null | undefined) => {
    if (!id) return null;
    return experiments.find((experiment) => experiment.id === id)?.title ?? null;
  };

  const makeBaseline = async (run: GuestRunSnapshot) => {
    const projectId = annotations[run.id]?.project_id ?? "default";
    try {
      await setGuestBaselineRun(run.id, projectId);
      setBaselines((current) => ({ ...current, [projectId]: run.id }));
      setStatus(`Baseline set for project ${projectId}.`);
    } catch (baselineError) {
      setError(baselineError instanceof Error ? baselineError.message : "Could not set the baseline.");
    }
  };

  const clearWorkspace = async () => {
    if (!window.confirm("Delete all local projects, runs, drafts and annotations in this browser? Export anything you need first. This cannot be undone.")) return;
    try {
      await clearGuestWorkspace();
      setStatus("Local workspace cleared.");
      await reload();
    } catch (clearError) {
      setError(clearError instanceof Error ? clearError.message : "Could not clear the local workspace.");
    }
  };

  return (
    <div className="mx-auto max-w-6xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Workspace · experiments and run history</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Everything you saved, in one place</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Projects, experiments, immutable runs with lineage, baselines, notes and drafts — all stored locally in this browser (IndexedDB). Nothing here syncs anywhere unless you explicitly export or sign in and sync from the ML lab.
        </p>
        <p className="mt-3 flex flex-wrap gap-3">
          <Link href="/app" className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Open ML lab</Link>
          <button type="button" onClick={() => void reload()} disabled={loading} className="rounded-lg border border-border px-4 py-2 text-sm hover:bg-secondary disabled:opacity-40">
            {loading ? "Loading…" : "Reload workspace"}
          </button>
        </p>
      </header>

      {error && <p className="mt-4 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}
      {status && <p className="mt-4 text-sm text-muted-foreground" role="status">{status}</p>}

      <section className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="runs-title">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 id="runs-title" className="text-xl font-semibold">Run history</h2>
            <p className="mt-1 text-sm text-muted-foreground">{visibleRuns.length} runs · tree ordered by lineage (parent → children, oldest first)</p>
          </div>
          <label className="text-sm">
            <span className="text-muted-foreground">Project</span>
            <select aria-label="Filter by project" value={projectFilter} onChange={(event) => setProjectFilter(event.target.value)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
              <option value="all">All projects</option>
              {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
            </select>
          </label>
        </div>

        {loading ? (
          <p className="mt-4 text-sm text-muted-foreground" role="status">Reading local workspace…</p>
        ) : treeRows.length === 0 ? (
          <p className="mt-4 rounded-lg border border-dashed border-border p-4 text-sm text-muted-foreground" role="status">
            No saved runs yet. Run an experiment in the <Link href="/app" className="underline underline-offset-4">ML lab</Link> and save it — it will appear here with its lineage.
          </p>
        ) : (
          <ul className="mt-4 space-y-2">
            {treeRows.map(({ run, depth }) => {
              const annotation = annotations[run.id];
              const experiment = experimentTitle(annotation?.experiment_id);
              const isBaseline = Object.values(baselines).includes(run.id);
              return (
                <li key={run.id} className="rounded-lg border border-border bg-background p-3" style={{ marginLeft: `${depth * 20}px` }}>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-medium">
                      {depth > 0 ? "↳ " : ""}{run.title}
                      {isBaseline && <span className="ml-2 rounded-full border border-emerald-700/40 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-800 dark:text-emerald-300">baseline</span>}
                      {experiment && <span className="ml-2 rounded-full border border-border px-2 py-0.5 text-[10px] text-muted-foreground">{experiment}</span>}
                    </span>
                    <span className="font-mono text-[11px] text-muted-foreground">{new Date(run.created_at).toLocaleString()} · {run.id.slice(0, 8)}</span>
                  </div>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {run.config.family} · {run.config.algorithm} · {run.config.dataset_name} · noise {run.config.noise} · n={run.config.n_samples}
                    {annotation?.notes ? ` · “${annotation.notes}”` : ""}
                    {annotation && annotation.tags.length > 0 ? ` · tags: ${annotation.tags.join(", ")}` : ""}
                  </p>
                  <div className="mt-2 flex flex-wrap gap-2">
                    <button type="button" onClick={() => void makeBaseline(run)} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary">Set as baseline</button>
                    <button type="button" onClick={() => setCandidateId(run.id)} aria-pressed={candidateId === run.id} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary">Compare candidate</button>
                    <button type="button" onClick={() => void downloadRun(run, lineage[run.id]?.parent_run_id ?? null)} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary">Export JSON</button>
                    <Link href="/app" className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary">Open ML lab</Link>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="compare-title">
        <h2 id="compare-title" className="text-xl font-semibold">Compare runs</h2>
        <div className="mt-3 flex flex-wrap gap-3">
          <label className="text-sm">
            <span className="text-muted-foreground">Baseline</span>
            <select aria-label="Comparison baseline" value={baselineId} onChange={(event) => setBaselineId(event.target.value)} className="mt-1 block max-w-xs rounded-md border border-border bg-background px-2 py-1.5">
              <option value="">Select a run</option>
              {runs.map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
            </select>
          </label>
          <label className="text-sm">
            <span className="text-muted-foreground">Candidate</span>
            <select aria-label="Comparison candidate" value={candidateId} onChange={(event) => setCandidateId(event.target.value)} className="mt-1 block max-w-xs rounded-md border border-border bg-background px-2 py-1.5">
              <option value="">Select a run</option>
              {runs.map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
            </select>
          </label>
        </div>
        {comparison ? (
          <div className="mt-4 space-y-3" role="status">
            <p className="text-sm">
              {comparison.compatible
                ? `Compatible comparison · grid change (${comparison.grid_change_label}): ${comparison.mean_absolute_grid_change !== null ? comparison.mean_absolute_grid_change.toFixed(4) : "unavailable"}${comparison.class_grid_disagreement_fraction != null ? ` · class disagreement ${(comparison.class_grid_disagreement_fraction * 100).toFixed(1)}%` : ""}${comparison.embedding_distance_rank_correlation !== null ? ` · embedding rank correlation ${comparison.embedding_distance_rank_correlation.toFixed(3)}` : ""}${comparison.adjusted_rand_index != null ? ` · ARI ${comparison.adjusted_rand_index.toFixed(3)}` : ""}`
                : (comparison.reason ?? "These runs are incompatible for comparison.")}
            </p>
            {comparison.changed_parameters.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-border">
                <table className="w-full min-w-[460px] text-left text-sm">
                  <caption className="sr-only">Changed parameters between baseline and candidate</caption>
                  <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Parameter</th><th className="px-3 py-2">Baseline</th><th className="px-3 py-2">Candidate</th></tr></thead>
                  <tbody className="divide-y divide-border">
                    {comparison.changed_parameters.map((entry) => (
                      <tr key={entry.name}>
                        <th scope="row" className="px-3 py-2 font-medium">{entry.name}</th>
                        <td className="px-3 py-2 font-mono">{String(entry.baseline)}</td>
                        <td className="px-3 py-2 font-mono">{String(entry.candidate)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : (
          <p className="mt-3 text-sm text-muted-foreground">Pick two different runs to see changed parameters and grid-change metrics. Incompatible tasks/datasets are reported, never silently compared.</p>
        )}
      </section>

      <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="experiments-title">
        <h2 id="experiments-title" className="text-xl font-semibold">Experiments</h2>
        {experiments.length === 0 ? (
          <p className="mt-3 text-sm text-muted-foreground" role="status">No experiments yet. Group runs into named experiments from the ML lab workspace panel.</p>
        ) : (
          <ul className="mt-4 space-y-3">
            {experiments.map((experiment) => {
              const memberRuns = runs.filter((run) => annotations[run.id]?.experiment_id === experiment.id);
              return (
                <li key={experiment.id} className="rounded-lg border border-border bg-background p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Link href={`/experiments/${experiment.id}`} className="font-medium underline-offset-4 hover:underline">{experiment.title}</Link>
                    <span className="text-xs text-muted-foreground">{memberRuns.length} runs · updated {new Date(experiment.updated_at).toLocaleDateString()}</span>
                  </div>
                  {experiment.notes && <p className="mt-1 text-sm text-muted-foreground">{experiment.notes}</p>}
                  {experiment.tags.length > 0 && <p className="mt-1 text-xs text-muted-foreground">Tags: {experiment.tags.join(", ")}</p>}
                  <button
                    type="button"
                    onClick={() => {
                      const manifest = createGuestExperimentManifest(experiment, runs, annotations, lineage);
                      downloadText(JSON.stringify(manifest, null, 2), `confluence-experiment-${experiment.id.slice(0, 8)}-manifest.json`);
                    }}
                    className="mt-2 rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary"
                  >
                    Export manifest JSON
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="drafts-title">
        <h2 id="drafts-title" className="text-xl font-semibold">Drafts</h2>
        {drafts.length === 0 ? (
          <p className="mt-3 text-sm text-muted-foreground" role="status">No saved configuration drafts. Drafts you save in the ML lab appear here for export.</p>
        ) : (
          <ul className="mt-4 space-y-2">
            {drafts.map((draft) => (
              <li key={draft.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-background p-3">
                <span className="text-sm">
                  <span className="font-medium">{draft.title}</span>
                  <span className="text-muted-foreground"> · {draft.config.family}/{draft.config.algorithm} · updated {new Date(draft.updated_at).toLocaleString()}</span>
                </span>
                <button
                  type="button"
                  onClick={() => downloadText(JSON.stringify(draft, null, 2), `confluence-draft-${draft.id.slice(0, 8)}.json`)}
                  className="rounded-md border border-border px-2 py-1 text-xs hover:bg-secondary"
                >
                  Export draft JSON
                </button>
              </li>
            ))}
          </ul>
        )}
        <div className="mt-6 border-t border-border pt-4">
          <button type="button" onClick={() => void clearWorkspace()} className="rounded-md border border-destructive/40 px-3 py-2 text-sm text-destructive hover:bg-destructive/10">
            Clear entire local workspace
          </button>
          <p className="mt-2 text-xs text-muted-foreground">Deletes projects, runs, experiments, drafts and annotations stored in this browser. Export anything you need first.</p>
        </div>
      </section>
    </div>
  );
}
