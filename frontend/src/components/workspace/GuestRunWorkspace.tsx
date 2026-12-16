"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";
import { createRunArtifactEnvelope, unwrapRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { guestRunSvg } from "@confluence/storage-core/guest-run-svg";
import { LocalStorageStatus } from "./LocalStorageStatus";
import { GuestLabArtifactLibrary } from "./GuestLabArtifactLibrary";
import { beginGitHubSignIn, CloudRequestError, createCloudProjectMetadata, deleteCloudAccount, deleteCloudExperimentMetadata, deleteCloudProjectMetadata, deleteCloudRun, downloadCloudRun, getCloudCapabilities, getCloudSession, isCloudSyncAvailable, listCloudExperiments, listCloudProjects, listCloudRuns, renameCloudProjectMetadata, signOutCloud, syncCloudExperimentMetadata, syncCloudRuns, type CloudExperimentManifest, type CloudProjectManifest, type CloudRunManifest, type CloudSession } from "@confluence/storage-core/cloud-sync";
import {
  clearGuestWorkspace,
  clearGuestRuns,
  clearGuestSyncOutbox,
  compareGuestRuns,
  createGuestExperimentManifest,
  createGuestRunDraft,
  deleteGuestRunDraft,
  deleteGuestExperiment,
  deleteGuestProject,
  DEFAULT_GUEST_PROJECT_ID,
  GUEST_PROJECT_LIMIT,
  guestRunGridCsv,
  guestRunMetricsCsv,
  guestRunNotebook,
  guestRunPythonSource,
  guestRunRequirements,
  guestRunRowsCsv,
  getGuestBaselineRunId,
  importGuestRunSnapshot,
  importRemoteGuestProject,
  importRemoteGuestExperiment,
  listGuestRunDrafts,
  listGuestRunDraftRecoveryRecords,
  listGuestRunLineage,
  listGuestProjects,
  listGuestExperiments,
  listGuestRuns,
  listGuestRunAnnotations,
  listGuestSyncOutbox,
  markGuestExperimentCloudSynced,
  renameGuestProject,
  queueGuestSync,
  removeGuestSyncOutbox,
  saveGuestRun,
  saveGuestRunDraft,
  saveGuestRunAnnotation,
  saveGuestProject,
  saveGuestExperiment,
  saveGuestExperimentNotes,
  setGuestRunExperiment,
  setGuestExperimentBaseline,
  setGuestBaselineRun,
  setGuestRunProject,
  type GuestRunAnnotation,
  type GuestCsvSourceData,
  type GuestRunConfig,
  type GuestRunDraft,
  type GuestRunDraftRecoveryRecord,
  type GuestRunResult,
  type GuestRunSnapshot,
  type CreateGuestRunInput,
  type GuestProject,
  type GuestExperiment,
  type GuestRunLineage,
  type GuestSyncOutboxEntry,
} from "@confluence/storage-core/guest-runs";

interface GuestRunWorkspaceProps {
  result: GuestRunResult | null;
  config: GuestRunConfig | null;
  provenance: LocalRuntimeProvenance | null;
  sourceData: GuestCsvSourceData | null;
  onReplay: (run: GuestRunSnapshot) => void;
  onRestoreConfig: (config: GuestRunConfig) => void;
}

async function downloadJson(run: GuestRunSnapshot, parentRunId: string | null): Promise<void> {
  const payload = { ...run, lineage: { parent_run_id: parentRunId } };
  const envelope = await createRunArtifactEnvelope({
    run_id: run.id,
    module_id: "classical-ml",
    execution_mode: "live-local",
    created_at: run.created_at,
    engine_id: "PyodideEngine",
    provenance: run.provenance as unknown as Record<string, unknown>,
    config_field: "config",
    payload,
  });
  downloadText(JSON.stringify(envelope), `confluence-run-${run.created_at.slice(0, 10)}-${run.id.slice(0, 8)}.json`, "application/json");
}

function downloadExperimentManifest(experiment: GuestExperiment, runs: GuestRunSnapshot[], annotations: Record<string, GuestRunAnnotation>, lineage: Record<string, GuestRunLineage>): void {
  const manifest = createGuestExperimentManifest(experiment, runs, annotations, lineage);
  downloadText(JSON.stringify(manifest, null, 2), `confluence-experiment-${experiment.id.slice(0, 8)}-manifest.json`, "application/json");
}

function downloadDraftRecovery(record: GuestRunDraftRecoveryRecord, index: number): void {
  const safeId = record.id && /^[0-9a-f-]{36}$/i.test(record.id) ? record.id.slice(0, 8) : `record-${index + 1}`;
  downloadText(JSON.stringify({ recovery_reason: record.reason, original_draft: record.raw }, null, 2), `confluence-draft-recovery-${safeId}.json`, "application/json");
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

const IMPORT_FILE_BYTES_LIMIT = 4 * 1024 * 1024;
const RUN_SNAPSHOT_FIELDS = ["schema_version", "id", "created_at", "title", "config", "result", "provenance", "source_data", "byte_length"] as const;

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function runLineageLabel(runId: string, runs: GuestRunSnapshot[], lineage: Record<string, GuestRunLineage>): string | null {
  const parentId = lineage[runId]?.parent_run_id;
  if (!parentId) return null;
  return `Branch of ${runs.find((run) => run.id === parentId)?.title ?? `run ${parentId.slice(0, 8)}`}`;
}

function buildRunTimeline(runs: GuestRunSnapshot[], lineage: Record<string, GuestRunLineage>): { run: GuestRunSnapshot; depth: number }[] {
  const byId = new Map(runs.map((run) => [run.id, run]));
  const children = new Map<string, GuestRunSnapshot[]>();
  const roots: GuestRunSnapshot[] = [];
  for (const run of runs) {
    const parentId = lineage[run.id]?.parent_run_id;
    if (parentId && byId.has(parentId)) children.set(parentId, [...(children.get(parentId) ?? []), run]);
    else roots.push(run);
  }
  const newestFirst = (left: GuestRunSnapshot, right: GuestRunSnapshot) => right.created_at.localeCompare(left.created_at);
  roots.sort(newestFirst);
  for (const items of children.values()) items.sort((left, right) => left.created_at.localeCompare(right.created_at));
  const visited = new Set<string>();
  const timeline: { run: GuestRunSnapshot; depth: number }[] = [];
  const visit = (run: GuestRunSnapshot, depth: number) => {
    if (visited.has(run.id)) return;
    visited.add(run.id);
    timeline.push({ run, depth });
    for (const child of children.get(run.id) ?? []) visit(child, depth + 1);
  };
  roots.forEach((run) => visit(run, 0));
  [...runs].sort(newestFirst).forEach((run) => visit(run, 0));
  return timeline;
}

function orderRunsParentFirst(runs: GuestRunSnapshot[], lineage: Record<string, GuestRunLineage>): GuestRunSnapshot[] {
  const byId = new Map(runs.map((run) => [run.id, run]));
  const visited = new Set<string>();
  const visiting = new Set<string>();
  const ordered: GuestRunSnapshot[] = [];
  const visit = (run: GuestRunSnapshot) => {
    if (visited.has(run.id)) return;
    if (visiting.has(run.id)) throw new Error("This local run history contains a lineage cycle and cannot be synced.");
    visiting.add(run.id);
    const parentId = lineage[run.id]?.parent_run_id;
    const parent = parentId ? byId.get(parentId) : undefined;
    if (parent) visit(parent);
    visiting.delete(run.id);
    visited.add(run.id);
    ordered.push(run);
  };
  [...runs].sort((left, right) => left.created_at.localeCompare(right.created_at)).forEach(visit);
  return ordered;
}

export function GuestRunWorkspace({ result, config, provenance, sourceData, onReplay, onRestoreConfig }: GuestRunWorkspaceProps) {
  const [runs, setRuns] = useState<GuestRunSnapshot[]>([]);
  const [projects, setProjects] = useState<GuestProject[]>([]);
  const [projectId, setProjectId] = useState(DEFAULT_GUEST_PROJECT_ID);
  const [projectName, setProjectName] = useState("");
  const [experiments, setExperiments] = useState<GuestExperiment[]>([]);
  const [experimentId, setExperimentId] = useState("");
  const [experimentName, setExperimentName] = useState("");
  const [experimentDrafts, setExperimentDrafts] = useState<Record<string, { notes: string; tags: string }>>({});
  const [projectMoves, setProjectMoves] = useState<Record<string, string>>({});
  const [lineage, setLineage] = useState<Record<string, GuestRunLineage>>({});
  const [drafts, setDrafts] = useState<GuestRunDraft[]>([]);
  const [draftRecoveries, setDraftRecoveries] = useState<GuestRunDraftRecoveryRecord[]>([]);
  const [branchParentId, setBranchParentId] = useState("");
  const [activeDraftId, setActiveDraftId] = useState("");
  const [draftTitle, setDraftTitle] = useState("");
  const [annotations, setAnnotations] = useState<Record<string, GuestRunAnnotation>>({});
  const [annotationDrafts, setAnnotationDrafts] = useState<Record<string, { notes: string; tags: string }>>({});
  const [persistedBaselineId, setPersistedBaselineId] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
  const [title, setTitle] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [opened, setOpened] = useState(false);
  const [cloudSession, setCloudSession] = useState<CloudSession>({ status: "not-configured", session: null });
  const [cloudIdentityEnabled, setCloudIdentityEnabled] = useState(false);
  const [cloudPersistenceEnabled, setCloudPersistenceEnabled] = useState(false);
  const [cloudExperimentMetadataEnabled, setCloudExperimentMetadataEnabled] = useState(false);
  const [cloudRuns, setCloudRuns] = useState<CloudRunManifest[]>([]);
  const [cloudExperiments, setCloudExperiments] = useState<CloudExperimentManifest[]>([]);
  const [cloudExperimentsProjectId, setCloudExperimentsProjectId] = useState("");
  const [cloudProjects, setCloudProjects] = useState<CloudProjectManifest[]>([]);
  const [cloudProjectId, setCloudProjectId] = useState("");
  const [cloudProjectNameDraft, setCloudProjectNameDraft] = useState("");
  const [syncOutbox, setSyncOutbox] = useState<GuestSyncOutboxEntry[]>([]);
  const [cloudError, setCloudError] = useState("");
  const [cloudNotice, setCloudNotice] = useState("");
  const [cloudRefreshNeeded, setCloudRefreshNeeded] = useState(false);
  const [cloudDiscoveryChecked, setCloudDiscoveryChecked] = useState(false);
  const cloudProjectIdRef = useRef(cloudProjectId);
  cloudProjectIdRef.current = cloudProjectId;
  const cloudExperimentListRequestId = useRef(0);
  const cloudConfigured = isCloudSyncAvailable();

  const refreshCloudExperimentList = useCallback(async (selectedProjectId: string) => {
    const requestId = ++cloudExperimentListRequestId.current;
    setCloudExperimentsProjectId("");
    const items = await listCloudExperiments(selectedProjectId);
    if (requestId === cloudExperimentListRequestId.current && cloudProjectIdRef.current === selectedProjectId) {
      setCloudExperiments(items);
      setCloudExperimentsProjectId(selectedProjectId);
    }
    return items;
  }, []);

  const refresh = useCallback(async () => {
    try {
      const [saved, savedAnnotations, savedBaselineId, savedProjects, savedExperiments, savedLineage, savedDrafts, savedDraftRecoveries, savedOutbox] = await Promise.all([
        listGuestRuns(), listGuestRunAnnotations(), getGuestBaselineRunId(projectId), listGuestProjects(), listGuestExperiments(), listGuestRunLineage(), listGuestRunDrafts(), listGuestRunDraftRecoveryRecords(), listGuestSyncOutbox(),
      ]);
      setRuns(saved);
      setProjects(savedProjects);
      setExperiments(savedExperiments);
      setExperimentDrafts(Object.fromEntries(savedExperiments.map((item) => [item.id, { notes: item.notes, tags: item.tags.join(", ") }])));
      setAnnotations(savedAnnotations);
      setLineage(savedLineage);
      setDrafts(savedDrafts);
      setDraftRecoveries(savedDraftRecoveries);
      setSyncOutbox(savedOutbox);
      setPersistedBaselineId(savedBaselineId ?? "");
      if (!savedProjects.some((project) => project.id === projectId)) setProjectId(DEFAULT_GUEST_PROJECT_ID);
      if (!savedExperiments.some((item) => item.id === experimentId && item.project_id === projectId)) setExperimentId("");
      setAnnotationDrafts(Object.fromEntries(saved.map((run) => [run.id, {
        notes: savedAnnotations[run.id]?.notes ?? "",
        tags: savedAnnotations[run.id]?.tags.join(", ") ?? "",
      }])));
      setError("");
      const activeSavedExperiment = savedExperiments.find((item) => item.id === experimentId && item.project_id === projectId);
      const projectRunIds = saved.filter((run) => (savedAnnotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === projectId
        && (!activeSavedExperiment || savedAnnotations[run.id]?.experiment_id === activeSavedExperiment.id)).map((run) => run.id);
      const savedBaseline = activeSavedExperiment?.baseline_run_id ?? savedBaselineId;
      setBaselineId((current) => projectRunIds.includes(current) ? current : (savedBaseline && projectRunIds.includes(savedBaseline) ? savedBaseline : projectRunIds[0] ?? ""));
      setCandidateId((current) => projectRunIds.includes(current) ? current : projectRunIds[1] ?? projectRunIds[0] ?? "");
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : String(loadError));
    }
  }, [projectId, experimentId]);

  useEffect(() => { void refresh(); }, [refresh]);

  const refreshCloud = useCallback(async (preferredProjectId?: string): Promise<boolean> => {
    if (!cloudConfigured) {
      setCloudSession({ status: "not-configured", session: null });
      setCloudIdentityEnabled(false);
      setCloudPersistenceEnabled(false);
      setCloudExperimentMetadataEnabled(false);
      setCloudRuns([]);
      setCloudExperiments([]);
      setCloudExperimentsProjectId("");
      setCloudProjects([]);
      cloudProjectIdRef.current = "";
      setCloudProjectId("");
      setCloudError("");
      setCloudNotice("");
      setCloudRefreshNeeded(false);
      return false;
    }
    try {
      const capabilities = await getCloudCapabilities();
      const identityReady = capabilities.identity === "configured" && capabilities.signInProviders.includes("github");
      const persistenceReady = capabilities.persistence === "configured-private-runs";
      const experimentMetadataReady = capabilities.experimentMetadata === "configured-private-metadata";
      setCloudIdentityEnabled(identityReady);
      setCloudPersistenceEnabled(persistenceReady);
      setCloudExperimentMetadataEnabled(experimentMetadataReady);
      const session = await getCloudSession();
      setCloudSession(session);
      if (session.status === "signed-in" && (experimentMetadataReady || persistenceReady) && session.session.user.emailVerified) {
        const projects = await listCloudProjects();
        const selectedCloudProjectId = preferredProjectId && projects.some((project) => project.id === preferredProjectId)
          ? preferredProjectId
          : projects.some((project) => project.id === cloudProjectId) ? cloudProjectId
          : projects.some((project) => project.id === projectId) ? projectId : projects[0]?.id ?? "";
        setCloudProjects(projects);
        cloudProjectIdRef.current = selectedCloudProjectId;
        setCloudProjectId(selectedCloudProjectId);
        setCloudRuns(persistenceReady && selectedCloudProjectId ? await listCloudRuns(selectedCloudProjectId) : []);
        setCloudExperimentsProjectId("");
        if (!experimentMetadataReady || !selectedCloudProjectId) {
          setCloudExperiments([]);
        }
      } else {
        setCloudProjects([]);
        setCloudRuns([]);
        setCloudExperiments([]);
        setCloudExperimentsProjectId("");
        cloudProjectIdRef.current = "";
        setCloudProjectId("");
      }
      setCloudError("");
      setCloudNotice("");
      setCloudRefreshNeeded(false);
      return true;
    } catch (cloudLoadError) {
      setCloudExperiments([]);
      setCloudExperimentsProjectId("");
      setCloudError(cloudLoadError instanceof Error ? cloudLoadError.message : String(cloudLoadError));
      setCloudRefreshNeeded(true);
      return false;
    }
  }, [cloudConfigured, projectId, cloudProjectId, refreshCloudExperimentList]);

  useEffect(() => {
    if (!cloudConfigured || !cloudExperimentMetadataEnabled || cloudSession.status !== "signed-in" || !cloudSession.session.user.emailVerified
      || !cloudProjectId) {
      setCloudExperiments([]);
      setCloudExperimentsProjectId("");
      return;
    }
    let active = true;
    setCloudExperimentsProjectId("");
    void refreshCloudExperimentList(cloudProjectId).then(() => { if (active) setCloudError(""); })
      .catch((error: unknown) => { if (active) { setCloudError(error instanceof Error ? error.message : String(error)); setCloudExperiments([]); setCloudExperimentsProjectId(""); } });
    return () => { active = false; };
  }, [cloudConfigured, cloudExperimentMetadataEnabled, cloudProjectId, cloudSession, refreshCloudExperimentList]);

  useEffect(() => {
    if (!cloudConfigured || !cloudPersistenceEnabled || cloudSession.status !== "signed-in" || !cloudProjectId) return;
    let active = true;
    void listCloudRuns(cloudProjectId).then((items) => { if (active) { setCloudRuns(items); setCloudError(""); } })
      .catch((error: unknown) => { if (active) setCloudError(error instanceof Error ? error.message : String(error)); });
    return () => { active = false; };
  }, [cloudConfigured, cloudPersistenceEnabled, cloudProjectId, cloudSession.status]);

  const discoverCloud = async () => {
    setBusy(true);
    try {
      await refreshCloud();
      setCloudDiscoveryChecked(true);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    const selected = cloudProjects.find((project) => project.id === cloudProjectId);
    if (selected) setCloudProjectNameDraft(selected.name);
  }, [cloudProjectId, cloudProjects]);

  const projectRuns = useMemo(() => runs.filter((run) => (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === projectId), [runs, annotations, projectId]);
  const projectExperiments = useMemo(() => experiments.filter((item) => item.project_id === projectId), [experiments, projectId]);
  const activeExperiment = projectExperiments.find((item) => item.id === experimentId) ?? null;
  const activeExperimentRuns = useMemo(() => experimentId
    ? projectRuns.filter((run) => annotations[run.id]?.experiment_id === experimentId)
    : projectRuns, [projectRuns, annotations, experimentId]);
  const projectDrafts = useMemo(() => drafts.filter((draft) => draft.project_id === projectId), [drafts, projectId]);
  const projectTimeline = useMemo(() => buildRunTimeline(activeExperimentRuns, lineage), [activeExperimentRuns, lineage]);
  const selectedBaseline = activeExperimentRuns.find((run) => run.id === baselineId) ?? null;
  const selectedCandidate = activeExperimentRuns.find((run) => run.id === candidateId) ?? null;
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
        source_data: sourceData ?? undefined,
      } as unknown as CreateGuestRunInput, projectId, branchParentId || null, activeDraftId || null, experimentId || null);
      setTitle("");
      await refresh();
      setOpened(true);
      setCandidateId(saved.id);
      setBranchParentId("");
      setActiveDraftId("");
      setDraftTitle("");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const signIn = async () => {
    setBusy(true);
    setCloudError("");
    try { await beginGitHubSignIn(window.location.href); }
    catch (signInError) { setCloudError(signInError instanceof Error ? signInError.message : String(signInError)); setBusy(false); }
  };

  const signOut = async () => {
    setBusy(true);
    setCloudError("");
    try { await signOutCloud(); setCloudRuns([]); setCloudExperiments([]); setCloudExperimentsProjectId(""); await refreshCloud(); }
    catch (signOutError) { setCloudError(signOutError instanceof Error ? signOutError.message : String(signOutError)); }
    finally { setBusy(false); }
  };

  const removeCloudAccount = async () => {
    if (!window.confirm("Permanently delete this Confluence account and all private cloud projects, experiment metadata, and run snapshots? Local data saved in this browser will remain, while pending run-sync intents will be cleared. This does not revoke Confluence's GitHub OAuth authorization; revoke that separately in GitHub settings.")) return;
    setBusy(true);
    setCloudError("");
    try {
      const result = await deleteCloudAccount();
      let localCleanupWarning = "";
      if (result.accountDeleted) {
        setCloudSession({ status: "signed-out", session: null });
        setCloudRuns([]);
        setCloudExperiments([]);
        setCloudExperimentsProjectId("");
        setCloudProjects([]);
        setCloudProjectId("");
        try { await clearGuestSyncOutbox(); setSyncOutbox([]); }
        catch { localCleanupWarning = "Account and cloud copies were deleted, but this browser could not clear its pending sync intents. Clear browser sync intents before signing in again."; }
      }
      await refreshCloud();
      if (!result.accountDeleted) {
        const syncStatus = result.syncsInFlight ? ` Waiting for ${result.syncsInFlight} active sync${result.syncsInFlight === 1 ? "" : "s"}.` : "";
        setCloudError(`${result.cleanupPending} private run object${result.cleanupPending === 1 ? "" : "s"} still need deletion.${syncStatus} Retry account deletion to finish removing this account.`);
      } else if (localCleanupWarning) setCloudError(localCleanupWarning);
    } catch (deleteError) { setCloudError(deleteError instanceof Error ? deleteError.message : String(deleteError)); }
    finally { setBusy(false); }
  };

  const createCloudProjectFromLocal = async () => {
    const localProject = projects.find((project) => project.id === projectId);
    if (!localProject) {
      setCloudError("Select a local project before creating its cloud metadata record.");
      return;
    }
    if (cloudProjects.some((project) => project.id === localProject.id)) {
      setCloudProjectId(localProject.id);
      setCloudNotice(localProject.id === DEFAULT_GUEST_PROJECT_ID
        ? "The built-in project already has a cloud metadata record. Select it below to sync experiment metadata; its name and local data remain unchanged."
        : "This local project already has a cloud project. Select it below to manage its cloud name and runs.");
      return;
    }
    setBusy(true);
    setCloudError("");
    setCloudNotice("");
    try {
      const created = await createCloudProjectMetadata(localProject);
      await refreshCloud(created.id);
      setCloudProjectNameDraft(created.name);
      setCloudNotice(localProject.id === DEFAULT_GUEST_PROJECT_ID
        ? "The built-in My experiments project is now available for explicit metadata sync. No local runs or artifacts were uploaded."
        : "Cloud project is available for this local project. No local runs were uploaded.");
    } catch (createError) {
      try {
        if (await refreshCloud(localProject.id)) {
          const latest = await listCloudProjects();
          setCloudProjects(latest);
          const reconciled = latest.find((project) => project.id === localProject.id && project.name === localProject.name);
          if (reconciled) {
            setCloudProjectId(reconciled.id);
            setCloudProjectNameDraft(reconciled.name);
            setCloudNotice("Cloud project creation was confirmed after refreshing; no local runs were uploaded.");
            return;
          }
        }
      } catch { /* Keep the original create error visible if reconciliation fails. */ }
      setCloudError(createError instanceof Error ? createError.message : String(createError));
    } finally { setBusy(false); }
  };

  const renameSelectedCloudProject = async () => {
    const selected = cloudProjects.find((project) => project.id === cloudProjectId);
    const name = cloudProjectNameDraft.trim();
    if (!selected || selected.id === DEFAULT_GUEST_PROJECT_ID || !name) return;
    const localProject = projects.find((project) => project.id === selected.id);
    if (localProject && projects.some((project) => project.id !== selected.id && project.name.toLocaleLowerCase() === name.toLocaleLowerCase())) {
      setCloudError("A different local project already uses this name. Rename that local project before renaming its cloud project.");
      return;
    }
    setBusy(true);
    setCloudError("");
    setCloudNotice("");
    let remoteNameSaved = selected.name === name;
    try {
      if (!remoteNameSaved) {
        await renameCloudProjectMetadata(selected.id, selected.revision, name);
        remoteNameSaved = true;
      }
      const renamedLocal = await renameGuestProject(selected.id, name);
      if (renamedLocal) {
        setProjects(await listGuestProjects());
        setSyncOutbox(await listGuestSyncOutbox());
      }
      await refreshCloud(selected.id);
      setCloudNotice(renamedLocal
        ? "Cloud and matching local project names saved. Local run snapshots remain unchanged."
        : "Cloud project name saved. No matching local project exists in this browser.");
    } catch (renameError) {
      if (renameError instanceof CloudRequestError && renameError.code === "PROJECT_REVISION_CONFLICT") {
        try { await refreshCloud(selected.id); } catch { /* Keep the revision conflict visible. */ }
        setCloudError("This cloud project changed on another device. Its latest revision has been refreshed; review the current name and retry your rename.");
      } else if (remoteNameSaved) {
        const refreshed = await refreshCloud(selected.id);
        const detail = renameError instanceof Error ? ` (${renameError.message})` : "";
        setCloudError(refreshed
          ? `The cloud name is saved, but this browser could not align the local project or pending sync metadata${detail}. Retry Rename cloud project to finish local alignment; the matching cloud name means this retry will not send another remote rename.`
          : `The cloud name is saved, but this browser could not align local metadata${detail}. Refresh cloud projects and runs, then retry Rename cloud project to finish alignment.`);
      } else setCloudError(renameError instanceof Error ? renameError.message : String(renameError));
    } finally { setBusy(false); }
  };

  const deleteSelectedCloudProject = async () => {
    const selected = cloudProjects.find((project) => project.id === cloudProjectId);
    if (!selected || selected.id === DEFAULT_GUEST_PROJECT_ID || selected.runCount !== 0) return;
    const localProject = projects.find((project) => project.id === selected.id);
    if (localProject && localProject.name !== selected.name) {
      setCloudError("Align the matching local project name with the cloud project before deleting its cloud copy.");
      return;
    }
    const localSavedRunCount = runs.filter((run) => (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === selected.id).length;
    const recreationNote = localSavedRunCount > 0
      ? ` This browser has ${localSavedRunCount} saved run${localSavedRunCount === 1 ? "" : "s"}; a later explicit sync can recreate the cloud project with this same ID and name.`
      : " This browser has no saved runs for this project; an empty project cannot be recreated through run sync. Save a run there first, then choose Sync.";
    if (!window.confirm(`Delete the empty cloud project “${selected.name}”? Local project metadata, runs, and exports in this browser remain.${recreationNote}`)) return;
    setBusy(true);
    setCloudError("");
    setCloudNotice("");
    try {
      await deleteCloudProjectMetadata(selected.id, selected.revision);
      await refreshCloud();
      setCloudNotice("Empty cloud project deleted. Local data remains and is not uploaded unless you explicitly sync again.");
    } catch (deleteError) {
      if (deleteError instanceof CloudRequestError && deleteError.code === "PROJECT_REVISION_CONFLICT") {
        const refreshed = await refreshCloud(selected.id);
        setCloudError(refreshed
          ? "This cloud project changed on another device. Its latest revision and run count have been refreshed; review them before retrying."
          : "This cloud project changed on another device, but its latest revision and run count could not be refreshed. Retry Refresh cloud projects and runs before deleting it.");
      } else if (deleteError instanceof CloudRequestError && deleteError.code === "PROJECT_NOT_EMPTY") {
        const refreshed = await refreshCloud(selected.id);
        setCloudError(refreshed
          ? "Another device added cloud runs after this list loaded. The project and its run list have been refreshed; delete or move those cloud runs before retrying."
          : "Another device added cloud runs after this list loaded, but the project and run list could not be refreshed. Retry Refresh cloud projects and runs before deleting it.");
      } else if (deleteError instanceof CloudRequestError && deleteError.code === "PROJECT_NOT_FOUND") {
        try {
          const refreshed = await refreshCloud();
          if (refreshed) {
            const latest = await listCloudProjects();
            setCloudProjects(latest);
            if (!latest.some((project) => project.id === selected.id)) {
              setCloudNotice("The cloud project was already deleted; a refresh confirmed that it is gone. Local data remains.");
            } else {
              setCloudError("The project still appears in the refreshed cloud list. Retry deletion with its current revision.");
            }
          } else setCloudError("The project may have been deleted, but this browser could not confirm it. Refresh cloud projects and runs before retrying.");
        } catch {
          setCloudError("The project may have been deleted, but this browser could not confirm it. Refresh cloud projects and runs before retrying.");
        }
      } else setCloudError(deleteError instanceof Error ? deleteError.message : String(deleteError));
    } finally { setBusy(false); }
  };

  const syncProject = async () => {
    const project = projects.find((item) => item.id === projectId);
    if (!project || projectRuns.length === 0) return;
    setBusy(true);
    setCloudError("");
    try {
      const ordered = orderRunsParentFirst(projectRuns, lineage);
      const cloudProject = cloudProjects.find((item) => item.id === project.id);
      const queued = await queueGuestSync(cloudProject ? { ...project, name: cloudProject.name } : project, ordered.map((run) => run.id));
      setSyncOutbox(await listGuestSyncOutbox());
      await sendQueuedSync(queued);
      await removeGuestSyncOutbox(project.id);
      await refresh();
      await refreshCloud(project.id);
    } catch (syncError) {
      setCloudError(syncError instanceof Error ? syncError.message : String(syncError));
      try { await refreshCloud(project.id); } catch { /* Keep the sync error visible if recovery listing also fails. */ }
    }
    finally { setBusy(false); }
  };

  const syncExperimentMetadata = async (experiment: GuestExperiment) => {
    if (cloudProjectId !== projectId || cloudExperimentsProjectId !== cloudProjectId) {
      setCloudError("Select the matching cloud project before syncing experiment metadata. No run or artifact data is included.");
      return;
    }
    const draft = experimentDrafts[experiment.id];
    const draftTags = draft?.tags.split(",").map((tag) => tag.trim()).filter(Boolean) ?? experiment.tags;
    if (draft && (draft.notes !== experiment.notes || JSON.stringify(draftTags) !== JSON.stringify(experiment.tags))) {
      setCloudError("Save this experiment’s notes and tags locally before syncing metadata. The cloud action will not silently save an unsaved draft.");
      return;
    }
    const remote = cloudExperiments.find((item) => item.id === experiment.id);
    if (remote?.deleted_at) {
      setCloudError("This experiment has a cloud tombstone and cannot be recreated with the same ID. Import or branch into a new local experiment to continue.");
      return;
    }
    if (experiment.cloud_revision !== undefined) {
      if (!remote || remote.revision !== experiment.cloud_revision) {
        setCloudError("Cloud metadata changed or disappeared on another device. Refresh cloud experiment metadata before retrying; local notes and tags were preserved.");
        try { await refreshCloudExperimentList(cloudProjectId); } catch { /* Preserve the revision-conflict message. */ }
        return;
      }
    } else if (remote) {
      setCloudError("This experiment ID already exists in cloud but has not been imported here. Import the remote metadata or keep a separate experiment before syncing.");
      return;
    }
    const submittedUpdatedAt = experiment.updated_at;
    setBusy(true);
    setCloudError("");
    setCloudNotice("");
    try {
      const saved = await syncCloudExperimentMetadata(experiment, experiment.cloud_revision ?? null);
      const acknowledged = await markGuestExperimentCloudSynced(experiment.id, submittedUpdatedAt, saved.revision);
      setExperiments(await listGuestExperiments());
      setExperimentDrafts((current) => ({ ...current, [experiment.id]: { notes: experiment.notes, tags: experiment.tags.join(", ") } }));
      await refreshCloud(cloudProjectId);
      setCloudNotice(acknowledged
        ? `Experiment “${experiment.title}” metadata synced. Its notes, tags and baseline reference are private account metadata; run and artifact payloads were not sent.`
        : `Cloud accepted the submitted version of “${experiment.title}”, but it changed locally while syncing. The newer local version remains unsynced and is preserved.`);
    } catch (syncError) {
      if (syncError instanceof CloudRequestError && syncError.code === "EXPERIMENT_REVISION_CONFLICT") {
        try { await refreshCloudExperimentList(cloudProjectId); } catch { /* Keep the conflict visible. */ }
        setCloudError("This experiment changed on another device. Cloud metadata was refreshed; review the cloud copy and import only if there are no unsynced local edits.");
      } else if (syncError instanceof CloudRequestError && syncError.code === "BASELINE_RUN_NOT_SYNCED") {
        setCloudError("Sync the experiment’s baseline run to this matching cloud project first. Experiment metadata does not upload that run automatically.");
      } else if (syncError instanceof CloudRequestError && syncError.code === "PARENT_EXPERIMENT_NOT_SYNCED") {
        setCloudError("Sync the parent experiment metadata first, then retry this branch. No parent metadata or run payload was uploaded automatically.");
      } else setCloudError(syncError instanceof Error ? syncError.message : String(syncError));
    } finally { setBusy(false); }
  };

  const importCloudExperimentMetadata = async (remote: CloudExperimentManifest) => {
    if (remote.deleted_at) return;
    if (cloudProjectId !== projectId || cloudExperimentsProjectId !== cloudProjectId || remote.project_id !== projectId) {
      setCloudError("Select the matching local and cloud project before importing experiment metadata.");
      return;
    }
    setBusy(true);
    setCloudError("");
    setCloudNotice("");
    try {
      const metadata = {
        schema_version: remote.schema_version,
        id: remote.id,
        project_id: remote.project_id,
        module_id: remote.module_id,
        title: remote.title,
        notes: remote.notes,
        tags: [...remote.tags],
        baseline_run_id: remote.baseline_run_id,
        parent_experiment_id: remote.parent_experiment_id,
        created_at: remote.created_at,
        updated_at: remote.updated_at,
        revision: remote.revision,
      };
      const imported = await importRemoteGuestExperiment(metadata);
      setExperiments(await listGuestExperiments());
      setExperimentId(imported.experiment.id);
      setExperimentDrafts((current) => ({ ...current, [imported.experiment.id]: { notes: imported.experiment.notes, tags: imported.experiment.tags.join(", ") } }));
      setOpened(true);
      setCloudNotice(imported.status === "unchanged"
        ? `Experiment “${remote.title}” is already current in this browser.`
        : `Imported experiment metadata for “${remote.title}”. Run snapshots and artifacts were not downloaded.`);
    } catch (importError) {
      setCloudError(importError instanceof Error ? importError.message : String(importError));
    } finally { setBusy(false); }
  };

  const importCloudProjectMetadata = async (remote: CloudProjectManifest) => {
    if (projects.some((item) => item.id === remote.id)) {
      setProjectId(remote.id);
      setCloudNotice("This cloud project already exists locally. No project, run, or artifact data was copied.");
      return;
    }
    setBusy(true);
    setCloudError("");
    setCloudNotice("");
    try {
      const imported = await importRemoteGuestProject({ schema_version: 1, id: remote.id, name: remote.name, created_at: remote.createdAt });
      setProjects(await listGuestProjects());
      setProjectId(imported.id);
      setCloudNotice(`Added project metadata for “${imported.name}” to this browser. Runs and artifacts were not downloaded.`);
    } catch (importError) {
      setCloudError(importError instanceof Error ? importError.message : String(importError));
    } finally { setBusy(false); }
  };

  const deleteCloudExperiment = async (experiment: CloudExperimentManifest) => {
    if (experiment.deleted_at) return;
    if (!matchingExperimentCloudProject || cloudExperimentsProjectId !== cloudProjectId || experiment.project_id !== cloudProjectId) {
      setCloudError("Select the matching local and cloud project and refresh its metadata before deleting.");
      return;
    }
    if (!window.confirm(`Delete the private cloud metadata for “${experiment.title}”? This creates a tombstone. Local experiment metadata, runs, and artifacts in this browser remain unchanged.`)) return;
    setBusy(true);
    setCloudError("");
    setCloudNotice("");
    try {
      await deleteCloudExperimentMetadata(experiment.id, experiment.revision);
      await refreshCloudExperimentList(cloudProjectId);
      setCloudNotice(`Cloud metadata for “${experiment.title}” was deleted. Local data remains.`);
    } catch (deleteError) {
      if (deleteError instanceof CloudRequestError && deleteError.code === "EXPERIMENT_REVISION_CONFLICT") {
        try { await refreshCloudExperimentList(cloudProjectId); } catch { /* Keep the conflict visible. */ }
        setCloudError("This experiment changed on another device. Its current cloud revision was refreshed; review it before retrying deletion.");
      } else setCloudError(deleteError instanceof Error ? deleteError.message : String(deleteError));
    } finally { setBusy(false); }
  };

  const sendQueuedSync = async (entry: GuestSyncOutboxEntry) => {
    const selected = new Map(runs.map((run) => [run.id, run]));
    const queuedRuns = entry.run_ids.map((id) => selected.get(id));
    if (queuedRuns.some((run) => !run)) throw new Error("A queued run is no longer present in this browser. Its sync intent is retained for review.");
    const ordered = orderRunsParentFirst(queuedRuns as GuestRunSnapshot[], lineage);
    const currentCloudProject = cloudProjects.find((project) => project.id === entry.project_id);
    await syncCloudRuns(
      { schema_version: 1, id: entry.project_id, name: currentCloudProject?.name ?? entry.project_name, created_at: "1970-01-01T00:00:00.000Z" },
      ordered.map((run) => ({ run, parentRunId: lineage[run.id]?.parent_run_id ?? null })),
    );
  };

  const retryQueuedSync = async (entry: GuestSyncOutboxEntry) => {
    setBusy(true);
    setCloudError("");
    try {
      await sendQueuedSync(entry);
      await removeGuestSyncOutbox(entry.project_id);
      await refresh();
      await refreshCloud();
    } catch (syncError) {
      setCloudError(syncError instanceof Error ? syncError.message : String(syncError));
      try { await refreshCloud(); } catch { /* Keep the sync error visible if recovery listing also fails. */ }
    }
    finally { setBusy(false); }
  };

  const importCloudRun = async (manifest: CloudRunManifest) => {
    setBusy(true);
    setCloudError("");
    try {
      const run = await downloadCloudRun(manifest.id);
      const sourceProject = cloudProjects.find((project) => project.id === manifest.projectId);
      if (!sourceProject) throw new Error("The selected cloud project is no longer available. Refresh and try again.");
      await importGuestRunSnapshot(run, manifest.parentRunId, {
        schema_version: 1, id: sourceProject.id, name: sourceProject.name, created_at: sourceProject.createdAt,
      }, sourceProject.id === projectId ? experimentId || null : null);
      if (sourceProject.id === projectId && !experimentId) setExperimentId("");
      await refresh();
    } catch (importError) { setCloudError(importError instanceof Error ? importError.message : String(importError)); }
    finally { setBusy(false); }
  };

  const importLocalRunFile = async (file: File) => {
    if (file.size <= 0 || file.size > IMPORT_FILE_BYTES_LIMIT) {
      setError("Choose a non-empty Confluence run JSON file up to 4 MiB.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      let parsed: unknown = JSON.parse(await file.text());
      if (isPlainRecord(parsed) && parsed.artifact_type === "confluence.experiment-run") {
        const { envelope, payload } = await unwrapRunArtifactEnvelope(parsed);
        if (envelope.module_id !== "classical-ml" || envelope.execution_mode !== "live-local"
          || payload.id !== envelope.run_id || payload.created_at !== envelope.created_at
          || !isPlainRecord(payload.provenance) || payload.provenance.engine !== "Pyodide Web Worker"
          || JSON.stringify(payload.provenance) !== JSON.stringify(envelope.provenance)
          || envelope.engine_id !== "PyodideEngine" || envelope.provenance.engine !== "Pyodide Web Worker" || envelope.config_field !== "config") {
          throw new Error("The artifact manifest does not match this local ML run payload.");
        }
        parsed = payload;
      }
      if (!isPlainRecord(parsed)) throw new Error("The selected JSON file must contain one run snapshot object.");
      const allowedKeys = new Set([...RUN_SNAPSHOT_FIELDS, "lineage"]);
      if (Object.keys(parsed).some((key) => !allowedKeys.has(key))) throw new Error("The JSON file contains unsupported top-level fields.");

      let parentRunId: string | null = null;
      if (Object.hasOwn(parsed, "lineage")) {
        if (!isPlainRecord(parsed.lineage) || Object.keys(parsed.lineage).some((key) => key !== "parent_run_id")) {
          throw new Error("The run lineage metadata is malformed.");
        }
        const candidate = parsed.lineage.parent_run_id;
        if (candidate !== null && (typeof candidate !== "string" || !/^[0-9a-f-]{36}$/i.test(candidate))) {
          throw new Error("The run parent ID is invalid.");
        }
        parentRunId = candidate;
      }

      const snapshot: GuestRunSnapshot = Object.fromEntries(
        RUN_SNAPSHOT_FIELDS.filter((key) => Object.hasOwn(parsed, key)).map((key) => [key, parsed[key]]),
      ) as unknown as GuestRunSnapshot;
      const destination = projectId === DEFAULT_GUEST_PROJECT_ID ? undefined : projects.find((project) => project.id === projectId);
      if (projectId !== DEFAULT_GUEST_PROJECT_ID && !destination) throw new Error("The selected local project is unavailable. Refresh the workspace and retry.");
      await importGuestRunSnapshot(snapshot, parentRunId, destination, experimentId || null);
      await refresh();
      setOpened(true);
      setError("");
    } catch (importError) {
      setError(importError instanceof Error ? importError.message : "The local run JSON could not be imported.");
    } finally {
      setBusy(false);
    }
  };

  const removeCloudRun = async (manifest: CloudRunManifest) => {
    if (!window.confirm(`Delete the private cloud copy of “${manifest.title}”? The local browser copy will remain.`)) return;
    setBusy(true);
    setCloudError("");
    try {
      const result = await deleteCloudRun(manifest.id);
      await refreshCloud();
      if (!result.objectDeleted) setCloudError("The run is hidden and remains within quota until its R2 object is deleted. Retry Delete from the pending cleanup row.");
    } catch (deleteError) { setCloudError(deleteError instanceof Error ? deleteError.message : String(deleteError)); }
    finally { setBusy(false); }
  };

  const saveDraftSettings = async () => {
    const activeDraft = drafts.find((draft) => draft.id === activeDraftId);
    if (!activeDraft || !config) return;
    setBusy(true);
    setError("");
    try {
      const updated = await saveGuestRunDraft({ ...activeDraft, title: draftTitle || activeDraft.title, config });
      setDraftTitle(updated.title);
      await refresh();
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const restoreDraft = (draft: GuestRunDraft) => {
    setProjectId(draft.project_id);
    setExperimentId(annotations[draft.parent_run_id]?.experiment_id ?? "");
    setBranchParentId(draft.parent_run_id);
    setActiveDraftId(draft.id);
    setDraftTitle(draft.title);
    setCandidateId(draft.parent_run_id);
    setOpened(true);
    onRestoreConfig(draft.config);
  };

  const discardDraft = async (draft: GuestRunDraft) => {
    setBusy(true);
    setError("");
    try {
      await deleteGuestRunDraft(draft.id);
      if (activeDraftId === draft.id) {
        setActiveDraftId("");
        setBranchParentId("");
        setDraftTitle("");
      }
      await refresh();
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : String(deleteError));
    } finally {
      setBusy(false);
    }
  };

  const clearHistory = async () => {
    if (!window.confirm("Clear all locally saved Confluence guest runs, lab artifacts, experiments, drafts, and pending sync intents from this browser? Projects, existing private cloud copies, and exported files will not be affected.")) return;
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
      setDrafts([]);
      setExperiments([]);
      setExperimentId("");
      setExperimentDrafts({});
      setSyncOutbox([]);
      setBranchParentId("");
      setActiveDraftId("");
      setDraftTitle("");
    } catch (clearError) {
      setError(clearError instanceof Error ? clearError.message : String(clearError));
    } finally {
      setBusy(false);
    }
  };

  const resetWorkspace = async () => {
    if (!window.confirm("Permanently clear all Confluence guest data stored in this browser, including runs, lab artifacts, notes, projects, experiments, drafts, saved guest workspace settings, and pending sync intents? Existing private cloud copies and exported files will not be affected.")) return;
    setBusy(true);
    setError("");
    try {
      await clearGuestWorkspace();
      setRuns([]);
      setProjects([]);
      setExperiments([]);
      setLineage({});
      setDrafts([]);
      setAnnotations({});
      setSyncOutbox([]);
      setProjectId(DEFAULT_GUEST_PROJECT_ID);
      setExperimentId("");
      setProjectName("");
      setExperimentName("");
      setProjectMoves({});
      setAnnotationDrafts({});
      setExperimentDrafts({});
      setTitle("");
      setBaselineId("");
      setCandidateId("");
      setPersistedBaselineId("");
      setBranchParentId("");
      setActiveDraftId("");
      setDraftTitle("");
      await refresh();
    } catch (resetError) {
      setError(resetError instanceof Error ? resetError.message : String(resetError));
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

  const createExperiment = async (parentExperimentId: string | null = null) => {
    setBusy(true);
    setError("");
    try {
      const parent = projectExperiments.find((item) => item.id === parentExperimentId);
      const nextName = parentExperimentId
        ? `${parent?.title ?? "Experiment"} branch ${projectExperiments.filter((item) => item.parent_experiment_id === parentExperimentId).length + 1}`.slice(0, 80)
        : `Experiment ${projectExperiments.length + 1}`;
      const created = await saveGuestExperiment(projectId, experimentName || nextName, parentExperimentId);
      setExperiments(await listGuestExperiments());
      setExperimentId(created.id);
      setExperimentName("");
      setBaselineId("");
      setCandidateId("");
      setOpened(true);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const saveExperimentMetadata = async (experiment: GuestExperiment) => {
    const draft = experimentDrafts[experiment.id] ?? { notes: experiment.notes, tags: experiment.tags.join(", ") };
    setBusy(true);
    setError("");
    try {
      const updated = await saveGuestExperimentNotes(experiment.id, draft.notes, draft.tags.split(",").map((tag) => tag.trim()).filter(Boolean));
      setExperiments((current) => current.map((item) => item.id === updated.id ? updated : item));
      setExperimentDrafts((current) => ({ ...current, [updated.id]: { notes: updated.notes, tags: updated.tags.join(", ") } }));
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const assignRunToExperiment = async (run: GuestRunSnapshot, nextExperimentId: string) => {
    setBusy(true);
    setError("");
    try {
      const updated = await setGuestRunExperiment(run.id, nextExperimentId || null);
      setAnnotations((current) => ({ ...current, [run.id]: updated }));
      await refresh();
    } catch (assignError) {
      setError(assignError instanceof Error ? assignError.message : String(assignError));
    } finally {
      setBusy(false);
    }
  };

  const removeExperiment = async (experiment: GuestExperiment) => {
    if (projectRuns.some((run) => annotations[run.id]?.experiment_id === experiment.id)
      || projectExperiments.some((item) => item.parent_experiment_id === experiment.id)) return;
    if (!window.confirm(`Delete the empty local experiment “${experiment.title}”? Saved runs and project data will remain.`)) return;
    setBusy(true);
    setError("");
    try {
      await deleteGuestExperiment(experiment.id);
      setExperiments(await listGuestExperiments());
      if (experimentId === experiment.id) setExperimentId("");
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : String(deleteError));
    } finally {
      setBusy(false);
    }
  };

  const removeProject = async () => {
    if (projectId === DEFAULT_GUEST_PROJECT_ID || projectRuns.length > 0 || projectDrafts.length > 0 || projectExperiments.length > 0) return;
    const name = projects.find((project) => project.id === projectId)?.name ?? "this project";
    if (!window.confirm(`Delete the empty local project “${name}”? Saved runs are never deleted by this action; saved lab artifacts in this project will be deleted.`)) return;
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
      if (activeExperiment) {
        const updated = await setGuestExperimentBaseline(activeExperiment.id, baselineId);
        setExperiments((current) => current.map((item) => item.id === updated.id ? updated : item));
      } else {
        await setGuestBaselineRun(baselineId, projectId);
        setPersistedBaselineId(baselineId);
      }
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : String(saveError));
    } finally {
      setBusy(false);
    }
  };

  const startBranch = async (run: GuestRunSnapshot) => {
    const sourceProjectId = annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID;
    setBusy(true);
    setError("");
    try {
      const created = createGuestRunDraft(run.config, sourceProjectId, run.id, `Draft from ${run.title}`.slice(0, 80));
      const savedDraft = await saveGuestRunDraft(created);
      setDrafts(await listGuestRunDrafts());
      setActiveDraftId(savedDraft.id);
      setDraftTitle(savedDraft.title);
      setProjectId(sourceProjectId);
      setExperimentId(annotations[run.id]?.experiment_id ?? "");
      setBranchParentId(run.id);
      setCandidateId(run.id);
      setOpened(true);
      onRestoreConfig(savedDraft.config);
    } catch (draftError) {
      setError(draftError instanceof Error ? draftError.message : String(draftError));
    } finally {
      setBusy(false);
    }
  };

  const selectedCloudProject = cloudProjects.find((project) => project.id === cloudProjectId) ?? null;
  const selectedLocalProject = projects.find((project) => project.id === projectId) ?? null;
  const canCreateCloudProject = Boolean(selectedLocalProject
    && !cloudProjects.some((project) => project.id === selectedLocalProject.id));
  const matchingCloudLocalProject = selectedCloudProject ? projects.find((project) => project.id === selectedCloudProject.id) : null;
  const selectedCloudLocalAlignmentNeeded = Boolean(selectedCloudProject && (
    matchingCloudLocalProject && matchingCloudLocalProject.name !== cloudProjectNameDraft.trim()
    || syncOutbox.some((entry) => entry.project_id === selectedCloudProject.id && entry.project_name !== cloudProjectNameDraft.trim())
  ));
  const selectedCloudLocalRunCount = selectedCloudProject
    ? runs.filter((run) => (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === selectedCloudProject.id).length
    : 0;
  const matchingExperimentCloudProject = Boolean(selectedCloudProject && selectedCloudProject.id === projectId
    && cloudExperimentsProjectId === cloudProjectId);
  const canDeleteCloudProject = Boolean(selectedCloudProject && selectedCloudProject.id !== DEFAULT_GUEST_PROJECT_ID
    && cloudExperimentsProjectId === cloudProjectId && selectedCloudProject.runCount === 0 && !cloudExperiments.some((experiment) => experiment.deleted_at === null)
    && (!matchingCloudLocalProject || matchingCloudLocalProject.name === selectedCloudProject.name));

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
        <select id="guest-project-select" value={projectId} disabled={Boolean(activeDraftId)} onChange={(event) => { const nextProjectId = event.target.value; setProjectId(nextProjectId); setExperimentId(""); if (branchParentId && (annotations[branchParentId]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) !== nextProjectId) setBranchParentId(""); }} className="rounded-md border border-border bg-background px-2 py-1.5 text-xs disabled:opacity-60">
          {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
        </select>
        <label className="sr-only" htmlFor="guest-project-name">New local project name</label>
        <input id="guest-project-name" value={projectName} maxLength={60} onChange={(event) => setProjectName(event.target.value)} placeholder="New project" className="w-28 rounded-md border border-border bg-background px-2 py-1.5 text-xs" />
        <button type="button" onClick={() => void createProject()} disabled={busy || !projectName.trim() || projects.length > GUEST_PROJECT_LIMIT} className="rounded-md border border-border px-2 py-1.5 text-xs hover:bg-accent disabled:opacity-50">Create project</button>
        <label className="sr-only" htmlFor="guest-experiment-select">Active local experiment</label>
        <select id="guest-experiment-select" value={experimentId} disabled={Boolean(activeDraftId)} onChange={(event) => setExperimentId(event.target.value)} className="max-w-56 rounded-md border border-border bg-background px-2 py-1.5 text-xs disabled:opacity-60">
          <option value="">All project runs</option>
          {projectExperiments.map((experiment) => <option key={experiment.id} value={experiment.id}>{experiment.title}</option>)}
        </select>
        <label className="sr-only" htmlFor="guest-experiment-name">New experiment name</label>
        <input id="guest-experiment-name" value={experimentName} maxLength={80} disabled={Boolean(activeDraftId)} onChange={(event) => setExperimentName(event.target.value)} placeholder="New experiment" className="w-32 rounded-md border border-border bg-background px-2 py-1.5 text-xs disabled:opacity-60" />
        <button type="button" onClick={() => void createExperiment()} disabled={busy || Boolean(activeDraftId) || projectExperiments.length >= 50} className="rounded-md border border-border px-2 py-1.5 text-xs hover:bg-accent disabled:opacity-50">Create experiment</button>
        {activeExperiment && <button type="button" onClick={() => void createExperiment(activeExperiment.id)} disabled={busy || Boolean(activeDraftId) || projectExperiments.length >= 50} className="rounded-md border border-border px-2 py-1.5 text-xs hover:bg-accent disabled:opacity-50">Branch experiment</button>}
        {projectId !== DEFAULT_GUEST_PROJECT_ID && <button type="button" onClick={() => void removeProject()} disabled={busy || projectRuns.length > 0 || projectDrafts.length > 0 || projectExperiments.length > 0} className="rounded-md border border-border px-2 py-1.5 text-xs text-destructive hover:bg-accent disabled:opacity-50">Delete empty project</button>}
        <p className="text-[10px] text-muted-foreground">Local runs and experiment groups remain primary. Experiment names, baselines, notes, tags and drafts stay in this browser until you explicitly sync metadata for the matching project. The built-in “My experiments” project can be explicitly registered for metadata sync; that does not move local data. Run snapshots upload only after you choose Sync. Uploaded CSV snapshots include the mapped feature values and encoded target labels.</p>
      </div>

      <div className="mt-2 rounded border border-border bg-background/60 p-2" aria-label="Optional private cloud sync">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <strong>Optional private cloud sync</strong>
          {!cloudConfigured ? <span className="text-muted-foreground">Not configured here. Local workspace and exports continue to work.</span> : !cloudDiscoveryChecked ? <>
            <span className="text-muted-foreground">No cloud request has been made. Check availability only if you want to connect an account.</span>
            <button type="button" onClick={() => void discoverCloud()} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">{busy ? "Checking…" : "Check optional sync"}</button>
          </> : !cloudIdentityEnabled || (!cloudExperimentMetadataEnabled && !cloudPersistenceEnabled) ? <>
            <span className="text-muted-foreground">Private account sync is not configured for this Worker. Local workspace and exports continue to work.</span>
            <button type="button" onClick={() => void discoverCloud()} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">{busy ? "Checking…" : "Check again"}</button>
          </> : cloudSession.status === "not-configured" ? <span className="text-muted-foreground">The Worker has no identity configuration.</span> : cloudSession.status === "signed-out" ? <>
            <span className="text-muted-foreground">No upload occurs until you sign in and press Sync project runs.</span>
            <button type="button" onClick={() => void signIn()} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Sign in with GitHub</button>
          </> : <>
            <span className="text-muted-foreground">Signed in as {cloudSession.session?.user.email ?? "GitHub account"}</span>
            {cloudSession.session?.user.emailVerified && cloudPersistenceEnabled ? <button type="button" onClick={() => void syncProject()} disabled={busy || projectRuns.length === 0} className="rounded bg-primary px-2 py-1 font-medium text-primary-foreground disabled:opacity-50">{busy ? "Working…" : `Sync ${projectRuns.length} saved runs in this project`}</button> : cloudSession.session?.user.emailVerified ? <span className="text-muted-foreground">Private run-object storage is not configured; experiment metadata sync remains available.</span> : <span className="text-amber-800 dark:text-amber-200">Verify this GitHub email to use private sync. Account deletion remains available.</span>}
            <button type="button" onClick={() => void signOut()} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Sign out</button>
            <button type="button" onClick={() => void removeCloudAccount()} disabled={busy} className="rounded border border-destructive/50 px-2 py-1 text-destructive hover:bg-accent disabled:opacity-50">Delete account and cloud copies</button>
          </>}
        </div>
        {cloudConfigured && cloudIdentityEnabled && (cloudExperimentMetadataEnabled || cloudPersistenceEnabled) && cloudSession.status === "signed-in" && cloudSession.session.user.emailVerified && <>
          <p className="mt-1 text-[10px] text-muted-foreground">Cloud project names and experiment metadata are private account data. Experiment titles, notes, tags, baseline references and branch relationships sync only after you choose an experiment sync action for a matching project, including the built-in “My experiments” project after you explicitly register it. Deleted experiment metadata stays as a tombstone until account deletion; each project retains at most 5,000 experiment records. Run snapshots and artifacts are separate: they are sent only by explicit run sync/download controls. Uploaded outputs are client-reported and are not independently recomputed by the Worker.</p>
          <div className="mt-2 flex flex-wrap items-end gap-2" role="group" aria-label="Private cloud project management">
            {cloudProjects.length > 0 && <label className="flex items-center gap-2 text-[10px] font-medium" htmlFor="cloud-project-select">Cloud project
              <select id="cloud-project-select" value={cloudProjectId} disabled={busy} onChange={(event) => { cloudProjectIdRef.current = event.target.value; setCloudProjectId(event.target.value); }} className="max-w-xs rounded border border-border bg-background px-2 py-1 text-xs font-normal disabled:opacity-60">
                {cloudProjects.map((project) => <option key={project.id} value={project.id}>{project.name} · {project.runCount} runs</option>)}
              </select>
            </label>}
            {cloudRefreshNeeded && <button type="button" onClick={() => void refreshCloud(cloudProjectId || undefined)} disabled={busy} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">Refresh cloud workspace</button>}
            <button type="button" onClick={() => void createCloudProjectFromLocal()} disabled={busy || !canCreateCloudProject} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">Create cloud project from selected local project</button>
            {selectedCloudProject && <>
              <label htmlFor="cloud-project-name" className="text-[10px] font-medium">Cloud project name
                <input id="cloud-project-name" value={cloudProjectNameDraft} maxLength={60} onChange={(event) => setCloudProjectNameDraft(event.target.value)} className="ml-2 w-40 rounded border border-border bg-background px-2 py-1 text-xs font-normal" />
              </label>
              <button type="button" onClick={() => void renameSelectedCloudProject()} disabled={busy || selectedCloudProject.id === DEFAULT_GUEST_PROJECT_ID || !cloudProjectNameDraft.trim() || cloudProjectNameDraft.trim() === selectedCloudProject.name && !selectedCloudLocalAlignmentNeeded} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">Rename cloud project</button>
              <button type="button" onClick={() => void deleteSelectedCloudProject()} disabled={busy || !canDeleteCloudProject} title={matchingCloudLocalProject && matchingCloudLocalProject.name !== selectedCloudProject.name ? "Align the local project name before deleting its cloud copy." : undefined} className="rounded border border-destructive/50 px-2 py-1 text-[10px] text-destructive hover:bg-accent disabled:opacity-50">Delete empty cloud project</button>
              {!matchingCloudLocalProject && selectedCloudProject.id !== DEFAULT_GUEST_PROJECT_ID && <button type="button" onClick={() => void importCloudProjectMetadata(selectedCloudProject)} disabled={busy} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">Add this project locally</button>}
            </>}
          </div>
          <p className="mt-1 text-[10px] text-muted-foreground">Cloud project names and revisions belong to your account. Creating or renaming a cloud project does not upload runs. Deleting a cloud project requires that it contain no runs or active experiment metadata; local data remains.</p>
          {cloudPersistenceEnabled ? <>
          <p className="mt-2 text-[10px] font-medium">Private cloud runs · {cloudRuns.length}</p>
          {syncOutbox.filter((entry) => entry.project_id === projectId).map((entry) => <p key={entry.project_id} className="mt-1 flex flex-wrap items-center gap-2 text-[10px] text-amber-800 dark:text-amber-200">
            {entry.run_ids.length} run upload{entry.run_ids.length === 1 ? "" : "s"} queued locally since {new Date(entry.queued_at).toLocaleString()}.
            <button type="button" onClick={() => void retryQueuedSync(entry)} disabled={busy} className="rounded border border-border px-2 py-1 text-foreground hover:bg-accent disabled:opacity-50">Retry explicit sync</button>
          </p>)}
          {cloudRuns.length > 0 && <ul className="mt-1 space-y-1" aria-label="Private cloud runs">{cloudRuns.map((manifest) => <li key={manifest.id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border p-2 text-[10px]">
            <span className="min-w-0 truncate">{manifest.title} · {Math.ceil(manifest.payloadBytes / 1024)} KB · saved {new Date(manifest.syncedAt).toLocaleString()}</span>
            <span className="flex gap-1">{manifest.status === "ready" ? <button type="button" onClick={() => void importCloudRun(manifest)} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Download to this browser</button> : <span className="self-center text-amber-700 dark:text-amber-300">{manifest.status === "pending" ? "Sync incomplete · retry from source browser or delete" : "Deletion pending"}</span>}<button type="button" onClick={() => void removeCloudRun(manifest)} disabled={busy} className="rounded border border-border px-2 py-1 text-destructive hover:bg-accent disabled:opacity-50">{manifest.status === "deleting" ? "Retry delete" : "Delete cloud copy"}</button></span>
          </li>)}</ul>}
          <p className="mt-1 text-[10px] text-muted-foreground">Cloud run quota: 25 snapshots / 10 MiB per account; one snapshot is limited to 2 MiB.</p>
          </> : <p className="mt-2 text-[10px] text-muted-foreground">Private run-object storage is not configured. Project and experiment metadata can still sync through D1; run snapshots and artifacts remain local.</p>}
          {cloudExperimentMetadataEnabled && <section className="mt-3 rounded border border-border/70 p-2" aria-label="Private experiment metadata sync">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-[10px] font-semibold">Private experiment metadata · {cloudExperiments.filter((item) => item.deleted_at === null).length} active</h3>
                <p className="mt-0.5 text-[10px] text-muted-foreground">Metadata sync is explicit and requires the selected local project to match the cloud project ID. Register “My experiments” first if you want to sync its metadata. Runs and artifacts are never sent by these controls.</p>
              </div>
              {cloudProjectId && <button type="button" onClick={() => void refreshCloudExperimentList(cloudProjectId).catch((loadError: unknown) => { setCloudError(loadError instanceof Error ? loadError.message : String(loadError)); })} disabled={busy} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">Refresh experiment metadata</button>}
            </div>
            {projectExperiments.length > 0 && <ul className="mt-2 space-y-1" aria-label="Local experiment metadata">
              {projectExperiments.map((experiment) => {
                const remote = cloudExperiments.find((item) => item.id === experiment.id);
                const localDirty = experiment.cloud_synced_updated_at !== experiment.updated_at;
                const syncLabel = remote?.deleted_at ? "Cloud copy deleted" : remote && remote.revision !== experiment.cloud_revision ? "Revision conflict" : !remote && experiment.cloud_revision !== undefined ? "Cloud copy missing" : experiment.cloud_revision === undefined ? (remote ? "Import existing cloud copy" : "Local only") : localDirty ? "Local changes pending" : "Synced";
                return <li key={experiment.id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border/60 px-2 py-1.5 text-[10px]">
                  <span className="min-w-0"><strong>{experiment.title}</strong><span className="ml-2 text-muted-foreground">{syncLabel}</span></span>
                  <button type="button" onClick={() => void syncExperimentMetadata(experiment)} disabled={busy || !matchingExperimentCloudProject || Boolean(experiment.cloud_revision !== undefined && !remote) || Boolean(remote && (experiment.cloud_revision === undefined || remote.revision !== experiment.cloud_revision || remote.deleted_at))} title={!matchingExperimentCloudProject ? "Select this matching named local and cloud project first, then wait for metadata to load." : undefined} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Sync metadata</button>
                </li>;
              })}
            </ul>}
            {cloudExperiments.length > 0 && <ul className="mt-2 space-y-1" aria-label="Cloud experiment metadata">
              {cloudExperiments.map((remote) => {
                const local = projectExperiments.find((item) => item.id === remote.id);
                const canImport = !remote.deleted_at && matchingExperimentCloudProject
                  && (!local || local.cloud_revision !== undefined && local.cloud_synced_updated_at === local.updated_at);
                return <li key={remote.id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border/60 px-2 py-1.5 text-[10px]">
                  <span className="min-w-0"><strong>{remote.title}</strong><span className="ml-2 text-muted-foreground">{remote.deleted_at ? `Deleted · revision ${remote.revision}` : `Cloud revision ${remote.revision}${local ? local.cloud_revision === remote.revision && local.cloud_synced_updated_at === local.updated_at ? " · current locally" : " · local copy exists" : " · not imported"}`}</span></span>
                  {!remote.deleted_at && <span className="flex gap-1">
                    <button type="button" onClick={() => void importCloudExperimentMetadata(remote)} disabled={busy || !canImport} title={!matchingExperimentCloudProject ? "Select the matching local and cloud project first." : local && !canImport ? "This local experiment has unconfirmed edits or an unresolved ID conflict." : undefined} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">{local ? "Refresh local metadata" : "Import metadata"}</button>
                    <button type="button" onClick={() => void deleteCloudExperiment(remote)} disabled={busy || !matchingExperimentCloudProject} title={!matchingExperimentCloudProject ? "Select the matching local and cloud project and wait for its metadata to load first." : undefined} className="rounded border border-destructive/50 px-2 py-1 text-destructive hover:bg-accent disabled:opacity-50">Delete cloud metadata</button>
                  </span>}
                </li>;
              })}
            </ul>}
            {cloudExperimentsProjectId !== cloudProjectId ? <p className="mt-2 text-[10px] text-muted-foreground">Loading cloud experiment metadata for the selected project…</p> : cloudExperiments.length === 0 && <p className="mt-2 text-[10px] text-muted-foreground">No cloud experiment metadata is present for this project yet.</p>}
          </section>}
        </>}
        {cloudError && <p role="alert" className="mt-2 text-xs text-destructive">Cloud sync: {cloudError}</p>}
        {cloudNotice && <p role="status" className="mt-2 text-xs text-muted-foreground">{cloudNotice}</p>}
      </div>

      <GuestLabArtifactLibrary projectId={projectId} projectName={projects.find((project) => project.id === projectId)?.name ?? "My experiments"} />

      {opened && (
        <div className="mt-3 grid gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div className="min-w-0 space-y-2">
            <h2 className="text-sm font-semibold">{activeExperiment ? `Experiment · ${activeExperiment.title}` : "Immutable local snapshots"}</h2>
            {activeExperiment && <div className="rounded border border-border bg-background/60 p-2">
              {activeExperiment.parent_experiment_id && <p className="text-[10px] text-muted-foreground">Branch of {projectExperiments.find((item) => item.id === activeExperiment.parent_experiment_id)?.title ?? "a prior experiment"}</p>}
              <div className="mt-1 grid gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(10rem,0.6fr)_auto] sm:items-end">
                <label className="text-[10px] text-muted-foreground">Experiment notes
                  <textarea value={experimentDrafts[activeExperiment.id]?.notes ?? activeExperiment.notes} maxLength={2000} rows={2} onChange={(event) => setExperimentDrafts((current) => ({ ...current, [activeExperiment.id]: { notes: event.target.value, tags: current[activeExperiment.id]?.tags ?? activeExperiment.tags.join(", ") } }))} className="mt-1 w-full resize-y rounded border border-border bg-background p-1.5 text-foreground" />
                </label>
                <label className="text-[10px] text-muted-foreground">Experiment tags
                  <input value={experimentDrafts[activeExperiment.id]?.tags ?? activeExperiment.tags.join(", ")} maxLength={310} onChange={(event) => setExperimentDrafts((current) => ({ ...current, [activeExperiment.id]: { notes: current[activeExperiment.id]?.notes ?? activeExperiment.notes, tags: event.target.value } }))} className="mt-1 w-full rounded border border-border bg-background p-1.5 text-foreground" />
                </label>
                <button type="button" onClick={() => void saveExperimentMetadata(activeExperiment)} disabled={busy} className="rounded border border-border px-2 py-1 text-xs hover:bg-accent disabled:opacity-50">Save experiment notes</button>
                <button type="button" onClick={() => downloadExperimentManifest(activeExperiment, runs, annotations, lineage)} className="rounded border border-border px-2 py-1 text-xs hover:bg-accent">Export manifest</button>
                <p className="text-[10px] text-muted-foreground sm:col-span-3">The manifest includes configuration, lineage, output shapes, and runtime provenance. It excludes free-text titles, notes, tags, uploaded rows, point coordinates, and result tensors; export individual runs for those artifacts.</p>
                <p className="text-[10px] text-muted-foreground sm:col-span-3">The experiment groups immutable run snapshots. Editing its notes, tags, or baseline never changes recorded results.</p>
              </div>
              {!projectRuns.some((run) => annotations[run.id]?.experiment_id === activeExperiment.id)
                && !projectExperiments.some((item) => item.parent_experiment_id === activeExperiment.id)
                && <button type="button" onClick={() => void removeExperiment(activeExperiment)} disabled={busy} className="mt-1 rounded border border-border px-2 py-1 text-[10px] text-destructive hover:bg-accent disabled:opacity-50">Delete empty experiment</button>}
            </div>}
            <LocalStorageStatus />
            <div className="rounded border border-border bg-background/60 p-2">
              <label htmlFor="guest-run-import" className={`inline-flex cursor-pointer rounded border border-border px-2 py-1.5 text-xs hover:bg-accent ${busy ? "pointer-events-none opacity-50" : ""}`}>
                Import run JSON into this project
              </label>
              <input
                id="guest-run-import"
                type="file"
                accept=".json,application/json"
                disabled={busy}
                className="sr-only"
                onChange={(event) => {
                  const file = event.currentTarget.files?.[0];
                  event.currentTarget.value = "";
                  if (file) void importLocalRunFile(file);
                }}
              />
              <p className="mt-1 text-[10px] leading-4 text-muted-foreground">Validates and restores one exported snapshot locally. It does not rerun the experiment or upload the file.</p>
            </div>
            {activeDraftId && <div className="rounded border border-primary/40 bg-primary/5 p-2 text-xs">
              <p>Local draft from <strong>{runs.find((run) => run.id === branchParentId)?.title ?? "saved run"}</strong>. Restored settings do not include a computed result. Run the model locally to create a child snapshot.</p>
              <label className="mt-2 block text-[10px] text-muted-foreground" htmlFor="guest-draft-title">Draft title</label>
              <input id="guest-draft-title" value={draftTitle} maxLength={80} onChange={(event) => setDraftTitle(event.target.value)} className="mt-1 w-full rounded border border-border bg-background px-2 py-1" />
              <div className="mt-2 flex flex-wrap gap-1">
                <button type="button" onClick={() => void saveDraftSettings()} disabled={busy || !config || !draftTitle.trim()} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Save draft settings</button>
                <button type="button" onClick={() => { const draft = drafts.find((item) => item.id === activeDraftId); if (draft) void discardDraft(draft); }} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Discard draft</button>
              </div>
            </div>}
            <div className="rounded border border-border p-2">
              <h3 className="text-xs font-medium">Saved local drafts · {projectDrafts.length}</h3>
              {projectDrafts.length === 0 ? <p className="mt-1 text-[10px] text-muted-foreground">Fork a saved run to create a draft. Drafts store settings and lineage only; they do not contain results.</p> : (
                <ul className="mt-1 space-y-1" aria-label="Saved local experiment drafts">
                  {projectDrafts.map((draft) => (
                    <li key={draft.id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border p-2 text-xs">
                      <div className="min-w-0"><p className="truncate font-medium">{draft.title}</p><p className="text-muted-foreground">Draft from {runs.find((run) => run.id === draft.parent_run_id)?.title ?? `run ${draft.parent_run_id.slice(0, 8)}`} · {draft.config.algorithm} · updated {new Date(draft.updated_at).toLocaleString()}</p></div>
                      <div className="flex gap-1">
                        <button type="button" onClick={() => restoreDraft(draft)} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50">Restore draft</button>
                        <button type="button" onClick={() => downloadText(JSON.stringify(draft, null, 2), `confluence-draft-${draft.id.slice(0, 8)}.json`, "application/json")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export draft ${draft.title} as JSON`}>JSON</button>
                        <button type="button" onClick={() => void discardDraft(draft)} disabled={busy} className="rounded border border-border px-2 py-1 text-destructive hover:bg-accent disabled:opacity-50">Delete</button>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
              {draftRecoveries.length > 0 && <div className="mt-3 rounded border border-amber-500/40 bg-amber-500/5 p-2">
                <p className="text-[10px] font-medium">{draftRecoveries.length} saved draft{draftRecoveries.length === 1 ? " needs" : "s need"} recovery</p>
                <p className="mt-1 text-[10px] leading-4 text-muted-foreground">These drafts use an unsupported or damaged config, or no longer point to a saved parent in this project. Their original local JSON is preserved. Export it before clearing browser data.</p>
                <ul className="mt-1 space-y-1" aria-label="Guest drafts available for recovery export">
                  {draftRecoveries.map((record, index) => <li key={`${record.id ?? "unknown"}-${index}`} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border p-2 text-[10px]">
                    <span className="min-w-0"><strong className="block truncate">{record.title ?? `Unlabeled draft ${index + 1}`}</strong><span className="text-muted-foreground">{record.reason}</span></span>
                    <button type="button" onClick={() => downloadDraftRecovery(record, index)} className="shrink-0 rounded border border-border px-2 py-1 hover:bg-accent">Export original JSON</button>
                  </li>)}
                </ul>
              </div>}
            </div>
            {activeExperimentRuns.length === 0 ? <p className="text-xs text-muted-foreground">{activeExperiment ? `No runs in ${activeExperiment.title}. Save a computed local run to this experiment.` : `No runs in ${projects.find((project) => project.id === projectId)?.name ?? "this project"}. Run the supported local preview, then save it here.`}</p> : (
              <ul className="max-h-52 space-y-1 overflow-auto" aria-label="Saved guest runs">
                {projectTimeline.map(({ run, depth }) => (
                  <li key={run.id} style={{ marginInlineStart: `${Math.min(depth, 6) * 12}px` }} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border p-2 text-xs">
                    <div className="min-w-0">
                      <p className="truncate font-medium">{run.title}</p>
                      <p className="text-muted-foreground">{new Date(run.created_at).toLocaleString()} · {run.config.family === "classification" ? "classification" : run.config.family === "regression" ? "regression" : run.config.family === "clustering" ? "clustering" : "dimensionality reduction"} · {run.config.algorithm} · {Object.entries(run.config.hyperparameters).map(([name, value]) => `${name}=${value}`).join(", ") || "default parameters"} · noise={run.config.noise} · {Math.ceil(run.byte_length / 1024)} KB</p>
                      {runLineageLabel(run.id, runs, lineage) && <p className="text-muted-foreground">{runLineageLabel(run.id, runs, lineage)}</p>}
                    </div>
                    <div className="flex flex-wrap gap-1">
                      <button type="button" onClick={() => onReplay(run)} className="rounded border border-border px-2 py-1 hover:bg-accent">Replay</button>
                      <button type="button" onClick={() => { setProjectId(annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID); setActiveDraftId(""); setBranchParentId(""); setDraftTitle(""); onRestoreConfig(run.config); }} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Restore settings from ${run.title}`}>Restore settings</button>
                      <button type="button" onClick={() => void startBranch(run)} disabled={busy} className="rounded border border-border px-2 py-1 hover:bg-accent disabled:opacity-50" aria-label={`Fork a new local run from ${run.title}`}>Fork</button>
                      <button type="button" onClick={() => { void downloadJson(run, lineage[run.id]?.parent_run_id ?? null).catch((exportError: unknown) => setError(exportError instanceof Error ? exportError.message : "The run artifact could not be exported.")); }} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} as JSON`}>JSON</button>
                      <button type="button" onClick={() => downloadText(guestRunSvg(run), `confluence-run-${run.id.slice(0, 8)}.svg`, "image/svg+xml")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} visualization as SVG`}>SVG</button>
                      <button type="button" onClick={() => downloadText(guestRunPythonSource(run), `confluence-run-${run.id.slice(0, 8)}.py`, "text/x-python")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} as Python`}>.py</button>
                      <button type="button" onClick={() => downloadText(guestRunNotebook(run), `confluence-run-${run.id.slice(0, 8)}.ipynb`, "application/x-ipynb+json")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} as a Python notebook`}>.ipynb</button>
                      <button type="button" onClick={() => downloadText(guestRunRowsCsv(run), `confluence-run-${run.id.slice(0, 8)}-rows.csv`, "text/csv")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} sample rows as CSV`}>Rows CSV</button>
                      <button type="button" onClick={() => downloadText(guestRunMetricsCsv(run), `confluence-run-${run.id.slice(0, 8)}-metrics.csv`, "text/csv")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} recorded metrics as CSV`}>Metrics CSV</button>
                      <button type="button" onClick={() => downloadText(guestRunGridCsv(run), `confluence-run-${run.id.slice(0, 8)}-${run.config.family === "dim-reduction" ? "embedding" : run.config.family === "clustering" ? "cluster-labels" : "grid"}.csv`, "text/csv")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} ${run.config.family === "dim-reduction" ? "embedding coordinates" : run.config.family === "clustering" ? "cluster labels" : "grid"} as CSV`}>{run.config.family === "dim-reduction" ? "Embedding CSV" : run.config.family === "clustering" ? "Cluster CSV" : "Grid CSV"}</button>
                      <button type="button" onClick={() => downloadText(guestRunRequirements(run), `confluence-run-${run.id.slice(0, 8)}.requirements.txt`, "text/plain")} className="rounded border border-border px-2 py-1 hover:bg-accent" aria-label={`Export ${run.title} dependencies`}>Deps</button>
                    </div>
                    <div className="flex w-full items-center gap-2 border-t border-border pt-2">
                      <label className="text-[10px] text-muted-foreground" htmlFor={`project-move-${run.id}`}>Move to project</label>
                      <select id={`project-move-${run.id}`} value={projectMoves[run.id] ?? (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID)} onChange={(event) => setProjectMoves((current) => ({ ...current, [run.id]: event.target.value }))} className="min-w-0 flex-1 rounded border border-border bg-background p-1 text-xs">
                        {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
                      </select>
                      <button type="button" onClick={() => void moveRun(run)} disabled={busy || Boolean(annotations[run.id]?.experiment_id) || drafts.some((draft) => draft.parent_run_id === run.id) || (projectMoves[run.id] ?? annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID) === (annotations[run.id]?.project_id ?? DEFAULT_GUEST_PROJECT_ID)} title={annotations[run.id]?.experiment_id ? "Unassign this run from its experiment before moving it." : drafts.some((draft) => draft.parent_run_id === run.id) ? "Delete this run's fork drafts before moving it." : undefined} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">Move</button>
                    </div>
                    <div className="flex w-full items-center gap-2 border-t border-border pt-2">
                      <label className="text-[10px] text-muted-foreground" htmlFor={`experiment-run-${run.id}`}>Experiment</label>
                      <select id={`experiment-run-${run.id}`} value={annotations[run.id]?.experiment_id ?? ""} onChange={(event) => void assignRunToExperiment(run, event.target.value)} disabled={busy || drafts.some((draft) => draft.parent_run_id === run.id)} title={drafts.some((draft) => draft.parent_run_id === run.id) ? "Save or delete this run's fork drafts before changing its experiment." : undefined} className="min-w-0 flex-1 rounded border border-border bg-background p-1 text-xs">
                        <option value="">Unassigned</option>
                        {projectExperiments.map((experiment) => <option key={experiment.id} value={experiment.id}>{experiment.title}</option>)}
                      </select>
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
            <button type="button" onClick={clearHistory} disabled={busy || (runs.length === 0 && drafts.length === 0 && experiments.length === 0)} className="rounded border border-border px-2 py-1 text-xs text-destructive disabled:opacity-50">Clear local runs, experiments, and drafts</button>
            <button type="button" onClick={resetWorkspace} disabled={busy} className="ml-2 rounded border border-border px-2 py-1 text-xs text-destructive disabled:opacity-50">Reset all local guest data</button>
          </div>

          <div className="min-w-0 space-y-2">
            <h2 className="text-sm font-semibold">Compare saved runs</h2>
            {activeExperimentRuns.length < 2 ? <p className="text-xs text-muted-foreground">Save a second local run{activeExperiment ? ` to ${activeExperiment.title}` : " to this project"} to compare compatible parameters and computed surfaces.</p> : (
              <div className="grid gap-2 sm:grid-cols-2">
                <label className="text-xs">Baseline
                  <select value={baselineId} onChange={(event) => setBaselineId(event.target.value)} className="mt-1 w-full rounded border border-border bg-background p-1.5">
                    {activeExperimentRuns.map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
                  </select>
                  <button type="button" onClick={() => void saveBaseline()} disabled={busy || !baselineId || (activeExperiment ? activeExperiment.baseline_run_id === baselineId : persistedBaselineId === baselineId)} className="mt-1 rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">{activeExperiment ? activeExperiment.baseline_run_id === baselineId ? "Saved experiment baseline" : "Save as experiment baseline" : persistedBaselineId === baselineId ? "Saved workspace baseline" : "Save as workspace baseline"}</button>
                </label>
                <label className="text-xs">Candidate
                  <select value={candidateId} onChange={(event) => setCandidateId(event.target.value)} className="mt-1 w-full rounded border border-border bg-background p-1.5">
                    {activeExperimentRuns.map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
                  </select>
                </label>
                {comparison && <div className="sm:col-span-2 rounded border border-border p-2 text-xs">
                  {comparison.compatible ? <>
                    {comparison.grid_change_label === "embedding-distance-rank-correlation"
                      ? <p>Pairwise embedding-distance rank correlation: <strong>{comparison.embedding_distance_rank_correlation?.toFixed(5) ?? "unavailable"}</strong>. This measures how consistently the two embeddings order pairwise distances; it is not an accuracy or embedding-quality score.</p>
                      : comparison.grid_change_label === "adjusted-rand-index"
                        ? <p>Adjusted Rand index: <strong>{comparison.adjusted_rand_index?.toFixed(5) ?? "unavailable"}</strong>. This measures sample-cluster partition agreement after allowing cluster IDs to permute; it is not a clustering quality score.</p>
                      : comparison.grid_change_label === "class-grid"
                        ? <p>Prediction-grid cells assigned a different class: <strong>{comparison.class_grid_disagreement_fraction === null || comparison.class_grid_disagreement_fraction === undefined ? "unavailable" : `${(comparison.class_grid_disagreement_fraction * 100).toFixed(2)}%`}</strong>. Class labels are categorical; this reports disagreement without treating their codes as ordered values.</p>
                        : <p>Mean absolute {comparison.grid_change_label} change: <strong>{comparison.mean_absolute_grid_change?.toFixed(5) ?? "unavailable"}</strong>. This describes a difference between stored outputs; it is not a quality or accuracy score.</p>}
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
