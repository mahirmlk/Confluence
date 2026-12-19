"use client";

import { GuestRunWorkspace } from "@/components/workspace/GuestRunWorkspace";
import type { NotebookWorkspaceProps } from "@/components/lab/LabSession";

interface NotebookViewProps {
  notebookProps: NotebookWorkspaceProps | null;
  onNavigate: (destination: "explore" | "compare") => void;
}

/**
 * Notebook destination (ML_LAB_DESIGN §1/§6): the single full
 * GuestRunWorkspace instance. The experiment session stays mounted
 * underneath, so saving here never refits or loses the current result;
 * replay/restore return to Experiment with the recorded evidence/draft.
 */
export function NotebookView({ notebookProps, onNavigate }: NotebookViewProps) {
  return (
    <div className="p-4 md:p-8" aria-labelledby="notebook-title">
      <h1 id="notebook-title" className="text-lg font-semibold text-foreground">Notebook</h1>
      <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">
        Save, reopen, group, annotate or export work. Your experiment session stays mounted underneath,
        so saving here never refits or loses the current result. Opening a saved record replays its
        recorded evidence; restoring settings creates a draft; recomputing is a separate explicit action.
      </p>
      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => onNavigate("explore")}
          className="min-h-11 rounded-md border border-border px-4 py-2 text-sm font-medium text-foreground transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          Back to Experiment
        </button>
        <button
          type="button"
          onClick={() => onNavigate("compare")}
          className="min-h-11 rounded-md border border-border px-4 py-2 text-sm font-medium text-foreground transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          Compare runs
        </button>
      </div>
      <div id="guest-run-workspace" className="mt-6">
        {notebookProps ? (
          <GuestRunWorkspace
            result={notebookProps.result}
            config={notebookProps.config}
            provenance={notebookProps.provenance}
            sourceData={notebookProps.sourceData}
            onReplay={(run) => {
              notebookProps.onReplay(run);
              onNavigate("explore");
            }}
            onRestoreConfig={(config) => {
              notebookProps.onRestoreConfig(config);
              onNavigate("explore");
            }}
          />
        ) : (
          <p role="status" className="text-sm text-muted-foreground">
            Preparing your saved runs… Run a model in Experiment first if the current run does not appear.
          </p>
        )}
      </div>
      <p className="mt-4 max-w-2xl text-xs leading-5 text-muted-foreground">
        Guest saving works without signing in and writes to this browser first. Cloud sync, when configured,
        is described inside the workspace — metadata and full snapshots are kept distinct there, and snapshot
        data can include mapped CSV values and encoded labels.
      </p>
    </div>
  );
}
