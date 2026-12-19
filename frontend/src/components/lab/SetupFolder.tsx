"use client";

import { AlgorithmPanel } from "@/components/controls/AlgorithmPanel";

/**
 * Setup folder (ML_LAB_DESIGN §8): task, dataset, model, data settings and
 * model settings in the specified order, all owned by AlgorithmPanel.
 * The shell mounts this folder in the sidebar; dataset/model state itself
 * lives in the shared store so the experiment session retains it.
 */
export function LabSetupFolder() {
  return <AlgorithmPanel />;
}
