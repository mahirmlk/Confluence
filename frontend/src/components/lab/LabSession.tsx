"use client";

/**
 * Lab session boundary (ML_LAB_DESIGN §8): the types and publishing hook
 * that let one persistent experiment survive destination switches. The
 * shell (LabShell) owns destinations; the session owner (ExperimentView)
 * publishes its live Notebook props here without unmounting.
 */
import { useCallback, useEffect, useRef, type ComponentProps } from "react";
import type { GuestRunWorkspace } from "@/components/workspace/GuestRunWorkspace";
import type { GuestRunConfig, GuestRunSnapshot } from "@confluence/storage-core/guest-runs";
import type { LocalCsvRunInput } from "@/components/controls/UploadPanel";
import type { AlgorithmFamily } from "@confluence/ui-core/store";

export type NotebookWorkspaceProps = ComponentProps<typeof GuestRunWorkspace>;

export type LabDataSource = "synthetic" | "upload" | "custom" | "inline" | "generator";

export interface LabCustomPoint {
  x: number;
  y: number;
  label: number;
}

/** Snapshot taken when dataset staging begins, restored on Cancel (§4). */
export interface DatasetStagingSnapshot {
  dataSource: LabDataSource;
  family: AlgorithmFamily;
  algorithm: string;
  hyperparameters: Record<string, number>;
  datasetName: string;
  noise: number;
  nSamples: number;
  resolution: number;
  uploadedDatasetId: string | null;
  customDatasetId: string | null;
  localCsvInput: LocalCsvRunInput | null;
  customPoints: LabCustomPoint[];
}

interface NotebookPublishArgs {
  onNotebookProps?: (props: NotebookWorkspaceProps) => void;
  result: NotebookWorkspaceProps["result"];
  config: NotebookWorkspaceProps["config"];
  provenance: NotebookWorkspaceProps["provenance"];
  sourceData: NotebookWorkspaceProps["sourceData"];
  onReplay: (run: GuestRunSnapshot) => void;
  onRestoreConfig: (config: GuestRunConfig) => void;
}

/**
 * Publish live workspace props to the shell with stable callback wrappers
 * forwarding to the latest replay/restore closures via refs. The shell
 * guards identity, so publishing every render never loops.
 */
export function useNotebookPublish(args: NotebookPublishArgs): void {
  const { onNotebookProps, result, config, provenance, sourceData } = args;
  const replayRef = useRef(args.onReplay);
  replayRef.current = args.onReplay;
  const restoreRef = useRef(args.onRestoreConfig);
  restoreRef.current = args.onRestoreConfig;
  const stableReplay = useCallback((run: GuestRunSnapshot) => replayRef.current(run), []);
  const stableRestore = useCallback((config: GuestRunConfig) => restoreRef.current(config), []);

  useEffect(() => {
    if (!onNotebookProps) return;
    onNotebookProps({
      result,
      config,
      provenance,
      sourceData,
      onReplay: stableReplay,
      onRestoreConfig: stableRestore,
    });
  }, [onNotebookProps, result, config, provenance, sourceData, stableReplay, stableRestore]);
}
