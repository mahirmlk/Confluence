import type { LabModule } from "../../module-registry/index.cjs";

export type LabRouteReadiness =
  | { status: "ready"; engine: LabModule["compute"]; reason: string }
  | { status: "unavailable"; engine: LabModule["compute"]; reason: string }
  | { status: "unverified"; engine: LabModule["compute"]; reason: string };

export interface BrowserComputeCapabilities {
  javascript: boolean;
  worker: boolean;
  webAssembly: boolean;
  pyodideProbePassed: boolean;
  pyodideProbeFailed?: boolean;
  tensorflowProbePassed?: boolean;
  tensorflowProbeFailed?: boolean;
}

/** Resolve only capabilities the browser actually proved; never infer speed from device fingerprints. */
export function resolveLabRouteReadiness(
  engine: LabModule["compute"],
  capabilities: BrowserComputeCapabilities,
): LabRouteReadiness {
  if (engine === "javascript") {
    return capabilities.javascript
      ? { status: "ready", engine, reason: "This lab's JavaScript route is available in the active browser." }
      : { status: "unavailable", engine, reason: "JavaScript is unavailable in this browser context." };
  }
  if (engine === "sandbox") {
    if (!capabilities.javascript) return { status: "unavailable", engine, reason: "JavaScript is unavailable in this browser context." };
    return capabilities.worker
      ? { status: "ready", engine, reason: "The dedicated worker route is available; this does not enable arbitrary code execution." }
      : { status: "unavailable", engine, reason: "This browser cannot start the dedicated worker required by the bounded sandbox route." };
  }
  if (engine === "pyodide") {
    if (!capabilities.worker) {
      return { status: "unavailable", engine, reason: "This browser cannot start the local compute worker required by this route." };
    }
    if (!capabilities.webAssembly) {
      return { status: "unavailable", engine, reason: "WebAssembly is unavailable for this local Python route." };
    }
    if (capabilities.pyodideProbeFailed) {
      return { status: "unavailable", engine, reason: "The local worker or WebAssembly startup canary failed." };
    }
    return capabilities.pyodideProbePassed
      ? { status: "ready", engine, reason: "The local worker and WebAssembly canary passed; Pyodide assets load only when the lab starts." }
      : { status: "unverified", engine, reason: "The worker and WebAssembly are present, but the local runtime probe has not passed yet." };
  }
  if (!capabilities.worker) return { status: "unavailable", engine, reason: "This browser cannot start the worker required by this route." };
  if (capabilities.tensorflowProbeFailed) return { status: "unavailable", engine, reason: "The TensorFlow.js worker startup canary failed." };
  return capabilities.tensorflowProbePassed
    ? { status: "ready", engine, reason: "The lab worker initialized TensorFlow.js and passed a CPU arithmetic canary; training performance is not measured." }
    : { status: "unverified", engine, reason: "The lab worker and TensorFlow.js CPU runtime have not been checked in this browser yet." };
}
