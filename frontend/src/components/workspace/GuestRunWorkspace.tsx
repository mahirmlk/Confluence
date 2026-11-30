"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import type { LocalRuntimeProvenance } from "@/lib/compute/local-ml";
import {
  clearGuestRuns,
  compareGuestRuns,
  deleteGuestProject,
  DEFAULT_GUEST_PROJECT_ID,
  GUEST_PROJECT_LIMIT,
  guestRunGridCsv,
  guestRunNotebook,
  guestRunPythonSource,
  guestRunRequirements,
  guestRunRowsCsv,
  getGuestBaselineRunId,
  listGuestRunLineage,
  listGuestProjects,
  listGuestRuns,
  listGuestRunAnnotations,
  saveGuestRun,
  saveGuestRunAnnotation,
  saveGuestProject,
  setGuestBaselineRun,
  setGuestRunProject,
  type GuestRunAnnotation,
  type GuestRunConfig,
  type GuestRunResult,
  type GuestRunSnapshot,
  type GuestProject,
  type GuestRunLineage,
} from "@/lib/workspace/guest-runs";

interface GuestRunWorkspaceProps {
  result: GuestRunResult | null;
  config: GuestRunConfig | null;
  provenance: LocalRuntimeProvenance | null;
  onReplay: (run: GuestRunSnapshot) => void;
}

function downloadJson(run: GuestRunSnapshot, parentRunId: string | null): void {
  downloadText(
    JSON.stringify({ ...run, lineage: { parent_run_id: parentRunId } }, null, 2),
    `confluence-run-${run.created_at.slice(0, 10)}-${run.id.slice(0, 8)}.json`,
    "application/json",
  );
}

function downloadText(contents: string, filename: string, mediaType: string): void {
  const blob = new Blob([contents], { type: mediaType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function runLineageLabel(runId: string, runs: GuestRunSnapshot[], lineage: Record<string, GuestRunLineage>): string | null {
  const parentId = lineage[runId]?.parent_run_id;
  if (!parentId) return null;
  return `Branch of ${runs.find((run) => run.id === parentId)?.title ?? `run ${parentId.slice(0, 8)}`}`;
}

export function GuestRunWorkspace({ result, config, provenance, onReplay }: GuestRunWorkspaceProps) {
  const [runs, setRuns] = useState<GuestRunSnapshot[]>([]);
  const [projects, setProjects] = useState<GuestProject[]>([]);
  const [projectId, setProjectId] = useState(DEFAULT_GUEST_PROJECT_ID);
  const [projectName, setProjectName] = useState("");
  const [projectMoves, setProjectMoves] = useState<Record<string, string>>({});
  const [lineage, setLineage] = useState<Record<string, GuestRunLineage>>({});
  const [branchParentId, setBranchParentId] = useState("");
  const [annotations, setAnnotations] = useState<Record<string, GuestRunAnnotation>>({});
  const [annotationDrafts, setAnnotationDrafts] = useState<Record<string, { notes: string; tags: string }>>({});
  const [persistedBaselineId, setPersistedBaselineId] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
  const [title, setTitle] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [opened, setOpened] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [saved, savedAnnotations, savedBaselineId, savedProjects, savedLineage] = await Promise.all([
        listGuestRuns(), listGuestRunAnnotations(), getGuestBaselineRunId(projectId), listGuestProjects(), listGuestRunLineage(),
      ]);
      setRuns(saved);
      setProjects(savedProjects);
      setAnnotations(savedAnnotations);
      setLineage(savedLineage);
      setPersistedBaselineId(savedBaselineId ?? "");
      if (!savedProjects.some((project) => project.id === projectId)) setProjectId(DEFAULT_GUEST_PROJECT_ID);
      setAnnotationDrafts(Object.fromEntries(saved.map((run) => [run.id, {
        notes: savedAnnotations[run.id]?.notes ?? "",
        tags: savedAnnotations[run.id]?.tags.join(", ") ?? "",
      }])));
      setError("");
      const projectRunIds = saved.filter((run) => (savedAnnotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === projectId).map((run) => run.id);
      setBaselineId((current) => projectRunIds.includes(current) ? current : (savedBaselineId && projectRunIds.includes(savedBaselineId) ? savedBaselineId : projectRunIds[0] ?? ""));
      setCandidateId((current) => projectRunIds.includes(current) ? current : projectRunIds[1] ?? projectRunIds[0] ?? "");
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : String(loadError));
    }
  }, [projectId]);

  useEffect(() => { void refresh(); }, [refresh]);

  const projectRuns = useMemo(() => runs.filter((run) => (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === projectId), [runs, annotations, projectId]);
  const selectedBaseline = projectRuns.find((run) => run.id === baselineId) ?? null;
  const selectedCandidate = projectRuns.find((run) => run.id === candidateId) ?? null;
  const comparison = useMemo(
    () => selectedBaseline && selectedCandidate && selectedBaseline.id !== selectedCandidate.id
      ? compareGuestRuns(selectedBaseline, selectedCandidate)
      : null,
    [selectedBaseline, selectedCandidate],
  );

  const saveCurrent = async () => {
    if (!result || !provenance || !config) return;
    setBusy(true);
    setError("");
    try {
      const saved = await saveGuestRun({
        title,
        config,
        result,
        provenance,
      }, projectId, branchParentId || null);
      setTitle("");
      await refresh();
      setOpened(true);
      setCandidateId(saved.id);
      setBranchParentId("");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const clearHistory = async () => {
    if (!window.confirm("Clear all locally saved Confluence guest runs from this browser? Exported files will not be affected.")) return;
    setBusy(true);
    setError("");
    try {
      await clearGuestRuns();
      setRuns([]);
      setAnnotations({});
      setAnnotationDrafts({});
      setBaselineId("");
      setCandidateId("");
      setPersistedBaselineId("");
      setLineage({});
      setBranchParentId("");
    } catch (clearError) {
      setError(clearError instanceof Error ? clearError.message : String(clearError));
    } finally {
      setBusy(false);
    }
  };

  const saveAnnotation = async (run: GuestRunSnapshot) => {
    const draft = annotationDrafts[run.id] ?? { notes: "", tags: "" };
    setBusy(true);
    setError("");
    try {
      const annotation = await saveGuestRunAnnotation(run.id, {
        notes: draft.notes,
        tags: draft.tags.split(",").map((tag) => tag.trim()).filter(Boolean),
        project_id: annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID,
      });
      setAnnotations((current) => ({ ...current, [run.id]: annotation }));
      setAnnotationDrafts((current) => ({ ...current, [run.id]: { notes: annotation.notes, tags: annotation.tags.join(", ") } }));
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const createProject = async () => {
    setBusy(true);
    setError("");
    try {
      const created = await saveGuestProject(projectName);
      setProjects(await listGuestProjects());
      setProjectName("");
      setProjectId(created.id);
      setOpened(true);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const removeProject = async () => {
    if (projectId === DEFAULT_GUEST_PROJECT_ID || projectRuns.length > 0) return;
    const name = projects.find((project) => project.id === projectId)?.name ?? "this project";
    if (!window.confirm(`Delete the empty local project “${name}”? Saved runs are never deleted by this action.`)) return;
    setBusy(true);
    setError("");
    try {
      await deleteGuestProject(projectId);
      setProjects(await listGuestProjects());
      setProjectId(DEFAULT_GUEST_PROJECT_ID);
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : String(deleteError));
    } finally {
      setBusy(false);
    }
  };

  const moveRun = async (run: GuestRunSnapshot) => {
    const destination = projectMoves[run.id] ?? (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID);
    setBusy(true);
    setError("");
    try {
      const annotation = await setGuestRunProject(run.id, destination);
      setAnnotations((current) => ({ ...current, [run.id]: annotation }));
      setProjectMoves((current) => ({ ...current, [run.id]: destination }));
      if (run.id === branchParentId && destination !== projectId) setBranchParentId("");
      await refresh();
    } catch (moveError) {
      setError(moveError instanceof Error ? moveError.message : String(moveError));
    } finally {
      setBusy(false);
    }
  };

  const saveBaseline = async () => {
    if (!baselineId) return;
    setBusy(true);
    setError("");
    try {
      await setGuestBaselineRun(baselineId, projectId);
      setPersistedBaselineId(baselineId);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const startBranch = (run: GuestRunSnapshot) => {
    const sourceProjectId = annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
    setProjectId(sourceProjectId);
    setBranchParentId(run.id);
    setCandidateId(run.id);
    setOpened(true);
    onReplay(run);
  };

  const clearBranch = () => setBranchParentId("");

  return (
    <section className="border-b border-border bg-card/40 px-3 py-2" aria-label="Guest run workspace">
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setOpened((value) => !value)}
          aria-expanded={opened}
          className="rounded-md border border-border px-2.5 py-1.5 text-xs font-medium hover:bg-accent"
        >
          Guest workspace · {runs.length} saved
        </button>
        {result && provenance && config && (
          <>
            <label className="sr-only" htmlFor="guest-run-title">Saved run title</label>
            <input
              id="guest-run-title"
              value={title}
              maxLength={80}
              onChange={(event) => setTitle(event.target.value)}
              placeholder="Optional run title"
              className="w-40 rounded-md border border-border bg-background px-2 py-1.5 text-xs"
            />
            <button type="button" onClick={saveCurrent} disabled={busy} className="rounded-md bg-primary px-2.5 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50">
              {busy ? "Saving…" : "Save local run"}
            </button>
          </>
        )}
        <label className="sr-only" htmlFor="guest-project-select">Active local project</label>
        <select id="guest-project-select" value={projectId} onChange={(event) => { const nextProjectId = event.target.value; setProjectId(nextProjectId); if (branchParentId && (annotations[branchParentId]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) !== nextProjectId) setBranchParentId(""); }} className="rounded-md border border-border bg-background px-2 py-1.5 text-xs">
          {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
        </select>
        <label className="sr-only" htmlFor="guest-project-name">New local project name</label>
        <input id="guest-project-name" value={projectName} maxLength={60} onChange={(event) => setProjectName(event.target.value)} placeholder="New project" className="w-28 rounded-md border border-border bg-background px-2 py-1.5 text-xs" />
        <button type="button" onClick={() => void createProject()} disabled={busy || !projectName.trim() || projects.length > GUEST_PROJECT_LIMIT} className="rounded-md border border-border px-2 py-1.5 text-xs hover:bg-accent disabled:opacity-50">Create project</button>
        {projectId !== DEFAULT_GUEST_PROJECT_ID && <button type="button" onClick={() => void removeProject()} disabled={busy || projectRuns.length > 0} className="rounded-md border border-border px-2 py-1.5 text-xs text-destructive hover:bg-accent disabled:opacity-50">Delete empty project</button>}
        <p className="text-[10px] text-muted-foreground">Saved runs stay in this browser. They are not synced or backed up; export a JSON copy to keep one.</p>
      </div>

      {opened && (
        <div className="mt-3 grid gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div className="min-w-0 space-y-2">
            <h2 className="text-sm font-semibold">Immutable local snapshots</h2>
            {branchParentId && <div className="rounded border border-primary/40 bg-primary/5 p-2 text-xs">
              <p>Draft branch from <strong>{runs.find((run) => run.id === branchParentId)?.title ?? "saved run"}</strong>. Adjust the controls and run the model locally, then save to create a child snapshot. Replayed values are not saved as a new computation.</p>
              <button type="button" onClick={clearBranch} className="mt-1 rounded border border-border px-2 py-1 hover:bg-accent">Clear branch parent</button>
            </div>}
            {projectRuns.length === 0 ? <p className="text-xs text-muted-foreground">No runs in {projects.find((project) => project.id === projectId)?.name ?? "this project"}. Run the supported local preview, then save it here.</p> : (
              <ul className="max-h-52 space-y-1 overflow-auto" aria-label="Saved guest runs">
                {projectRuns.map((run) => (
                  <li key={run.id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border p-2 text-xs">
                    <div className="min-w-0">
                      <p className="truncate font-medium">{run.title}</p>
                      <p className="text-muted-foreground">{new Date(run.created_at).toLocaleString()} · {run.config.family === "classification" ? "classification" : "regression"} · {run.config.algorithm} · {Object.entries(run.config.hyperparameters).map(([name, value]) => `${name}=${value}`).join(", ") || "default parameters"} · noise={run.config.noise} · {Math.ceil(run.byte_length / 1024)} KB</p>
                      {runLineageLabel(run.id, runs, lineage) && <p className="text-muted-foreground">{runLineageLabel(run.id, runs, lineage)}</p>}
                    </div>
                    <div className="flex flex-wrap gap-1">
                      <button type="button" onClick={() => onReplay(run)} className="rounded border border-border px-2 py-1 hover:bg-accent">Replay</button>
                      <button type="button" onClick={() => startBranch(run)} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Fork a new local run from ${run.title}`}>Fork</button>
                      <button type="button" onClick={() => downloadJson(run, lineage[run.id]?.parent_run_id ?? null)} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} as JSON`}>JSON</button>
                      <button type="button" onClick={() => downloadText(guestRunPythonSource(run), `confluence-run-${run.id.slice(0, 8)}.py`, "text/x-python")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} as Python`}>.py</button>
                      <button type="button" onClick={() => downloadText(guestRunNotebook(run), `confluence-run-${run.id.slice(0, 8)}.ipynb`, "application/x-ipynb+json")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} as a Python notebook`}>.ipynb</button>
                      <button type="button" onClick={() => downloadText(guestRunRowsCsv(run), `confluence-run-${run.id.slice(0, 8)}-rows.csv`, "text/csv")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} sample rows as CSV`}>Rows CSV</button>
                      <button type="button" onClick={() => downloadText(guestRunGridCsv(run), `confluence-run-${run.id.slice(0, 8)}-grid.csv`, "text/csv")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} grid as CSV`}>Grid CSV</button>
                      <button type="button" onClick={() => downloadText(guestRunRequirements(run), `confluence-run-${run.id.slice(0, 8)}.requirements.txt`, "text/plain")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} dependencies`}>Deps</button>
                    </div>
                    <div className="flex w-full items-center gap-2 border-t border-border pt-2">
                      <label className="text-[10px] text-muted-foreground" htmlFor={`project-move-${run.id}`}>Move to project</label>
                      <select id={`project-move-${run.id}`} value={projectMoves[run.id] ?? (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID)} onChange={(event) => setProjectMoves((current) => ({ ...current, [run.id]: event.target.value }))} className="min-w-0 flex-1 rounded border border-border bg-background p-1 text-xs">
                        {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
                      </select>
                      <button type="button" onClick={() => void moveRun(run)} disabled={busy || (projectMoves[run.id] ?? annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID)} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">Move</button>
                    </div>
                    <div className="grid w-full gap-2 border-t border-border pt-2 sm:grid-cols-[minmax(0,1fr)_minmax(10rem,0.6fr)_auto] sm:items-end">
                      <label className="text-muted-foreground">Private local note
                        <textarea
                          value={annotationDrafts[run.id]?.notes ?? annotations[run.id]?.notes ?? ""}
                          maxLength={2000}
                          rows={2}
                          onChange={(event) => setAnnotationDrafts((current) => ({ ...current, [run.id]: { notes: event.target.value, tags: current[run.id]?.tags ?? annotations[run.id]?.tags.join(", ") ?? "" } }))}
                          className="mt-1 w-full resize-y rounded border border-border bg-background p-1.5 text-foreground"
                          aria-label={`Private local note for ${run.title}`}
                        />
                      </label>
                      <label className="text-muted-foreground">Tags (comma-separated, up to 10)
                        <input
                          value={annotationDrafts[run.id]?.tags ?? annotations[run.id]?.tags.join(", ") ?? ""}
                          maxLength={310}
                          onChange={(event) => setAnnotationDrafts((current) => ({ ...current, [run.id]: { notes: current[run.id]?.notes ?? annotations[run.id]?.notes ?? "", tags: event.target.value } }))}
                          className="mt-1 w-full rounded border border-border bg-background p-1.5 text-foreground"
                          aria-label={`Tags for ${run.title}`}
                        />
                      </label>
                      <button type="button" onClick={() => void saveAnnotation(run)} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Save notes</button>
                      {annotations[run.id] && <span className="text-[10px] text-muted-foreground sm:col-span-3">Saved locally {new Date(annotations[run.id].updated_at).toLocaleString()}; notes do not alter the immutable run result.</span>}
                    </div>
                  </li>
                ))}
              </ul>
            )}
            <button type="button" onClick={clearHistory} disabled={busy || runs.length === 0} className="rounded border border-border px-2 py-1 text-xs text-destructive disabled:opacity-50">Clear local history</button>
          </div>

          <div className="min-w-0 space-y-2">
            <h2 className="text-sm font-semibold">Compare saved runs</h2>
            {projectRuns.length < 2 ? <p className="text-xs text-muted-foreground">Save a second local run to this project to compare compatible parameters and computed surfaces.</p> : (
              <div className="grid gap-2 sm:grid-cols-2">
                <label className="text-xs">Baseline
                  <select value={baselineId} onChange={(event) => setBaselineId(event.target.value)} className="mt-1 w-full rounded border border-border bg-background p-1.5">
                    {projectRuns.map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
                  </select>
                  <button type="button" onClick={() => void saveBaseline()} disabled={busy || !baselineId || persistedBaselineId === baselineId} className="mt-1 rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">{persistedBaselineId === baselineId ? "Saved workspace baseline" : "Save as workspace baseline"}</button>
                </label>
                <label className="text-xs">Candidate
                  <select value={candidateId} onChange={(event) => setCandidateId(event.target.value)} className="mt-1 w-full rounded border border-border bg-background p-1.5">
                    {projectRuns.map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
                  </select>
                </label>
                {comparison && <div className="sm:col-span-2 rounded border border-border p-2 text-xs">
                  {comparison.compatible ? <>
                    <p>Mean absolute {comparison.grid_change_label} change: <strong>{comparison.mean_absolute_grid_change?.toFixed(5) ?? "unavailable"}</strong>. This describes a difference between stored outputs; it is not a quality or accuracy score.</p>
                    <p className="mt-1">Changed parameters: {comparison.changed_parameters.length ? comparison.changed_parameters.map((change) => `${change.name}: ${String(change.baseline)} → ${String(change.candidate)}`).join("; ") : "none"}</p>
                  </> : <p>{comparison.reason} Changed parameters: {comparison.changed_parameters.map((change) => change.name).join(", ") || "none"}.</p>}
                </div>}
              </div>
            )}
          </div>
        </div>
      )}

      {error && <p role="alert" className="mt-2 text-xs text-destructive">Guest workspace: {error}</p>}
    </section>
  );
}
