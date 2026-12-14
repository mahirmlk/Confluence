"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import type { RunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { DEFAULT_GUEST_PROJECT_ID, listGuestProjects, saveGuestLabArtifact, type GuestProject } from "@confluence/storage-core/guest-runs";

export function SaveGuestLabArtifactButton({ buildEnvelope, title }: { buildEnvelope: () => Promise<RunArtifactEnvelope>; title: string }) {
  const [projects, setProjects] = useState<GuestProject[]>([]);
  const [projectId, setProjectId] = useState(DEFAULT_GUEST_PROJECT_ID);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [projectLoadState, setProjectLoadState] = useState<"loading" | "ready" | "error">("loading");

  const loadProjects = useCallback(async () => {
    setProjectLoadState("loading");
    try {
      const loadedProjects = await listGuestProjects();
      setProjects(loadedProjects);
      setProjectLoadState(loadedProjects.length > 0 ? "ready" : "error");
    } catch {
      setProjects([]);
      setProjectLoadState("error");
    }
  }, []);

  useEffect(() => { void loadProjects(); }, [loadProjects]);

  const save = async () => {
    setBusy(true);
    setMessage("");
    try {
      const envelope = await buildEnvelope();
      await saveGuestLabArtifact(envelope, projectId, title);
      setMessage("Saved locally. No upload occurred.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "The run could not be saved to this browser.");
    } finally { setBusy(false); }
  };

  return <div className="mt-2 flex flex-wrap items-center gap-2">
    <label className="sr-only" htmlFor={`save-lab-project-${title.replace(/[^a-z0-9]+/gi, "-").slice(0, 24)}`}>Project for local lab artifact</label>
    <select id={`save-lab-project-${title.replace(/[^a-z0-9]+/gi, "-").slice(0, 24)}`} value={projectId} onChange={(event) => setProjectId(event.target.value)} disabled={busy || projectLoadState !== "ready"} className="min-w-0 rounded border border-border bg-background px-2 py-1.5 text-xs">
      {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
    </select>
    <button type="button" onClick={() => void save()} disabled={busy || projectLoadState !== "ready"} className="rounded border border-border px-3 py-2 text-xs font-medium hover:bg-accent disabled:opacity-50">
      {busy ? "Saving locally…" : projectLoadState === "loading" ? "Loading local projects…" : "Save to local workspace"}
    </button>
    {projectLoadState === "error" && <span role="status" className="text-xs text-muted-foreground">Local projects could not be loaded, so this run cannot be saved yet.</span>}
    {projectLoadState === "error" && <button type="button" onClick={() => void loadProjects()} className="rounded border border-border px-3 py-2 text-xs font-medium hover:bg-accent">Retry local projects</button>}
    {message && <span role="status" className="text-xs text-muted-foreground">{message}</span>}
    {message.startsWith("Saved locally") && <Link href="/app" className="text-xs underline">Open workspace</Link>}
  </div>;
}
