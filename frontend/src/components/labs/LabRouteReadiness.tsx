"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { LabModule } from "@/lib/compute/lab-registry.cjs";
import { resolveLabRouteReadiness, type LabRouteReadiness } from "@confluence/compute-core/lab-route-capability";
import { probeLocalRuntime } from "@confluence/compute-core/local-runtime-probe";

type ProbeState = "idle" | "checking" | "passed" | "failed";

const subscribeToBrowser = () => () => undefined;
let browserCapabilitiesSnapshot: { javascript: boolean; worker: boolean; webAssembly: boolean } | undefined;
const serverCapabilitiesSnapshot = { javascript: false, worker: false, webAssembly: false };
const getBrowserCapabilities = () => {
  browserCapabilitiesSnapshot ??= {
    javascript: typeof window !== "undefined",
    worker: typeof Worker !== "undefined",
    webAssembly: typeof WebAssembly !== "undefined",
  };
  return browserCapabilitiesSnapshot;
};
const getServerCapabilities = () => serverCapabilitiesSnapshot;

export function LabRouteReadiness({ engine }: { engine: LabModule["compute"] }) {
  const [probeState, setProbeState] = useState<ProbeState>(engine === "pyodide" ? "checking" : "idle");
  const [probeError, setProbeError] = useState<string | null>(null);
  const tensorflowProbeCleanup = useRef<(() => void) | null>(null);
  const browserCapabilities = useSyncExternalStore(subscribeToBrowser, getBrowserCapabilities, getServerCapabilities);
  const [retryCount, setRetryCount] = useState(0);

  useEffect(() => () => { tensorflowProbeCleanup.current?.(); }, []);

  useEffect(() => {
    if (engine !== "pyodide") return;
    let active = true;
    probeLocalRuntime().then(
      () => { if (active) setProbeState("passed"); },
      (error: unknown) => {
        if (!active) return;
        setProbeState("failed");
        setProbeError(error instanceof Error ? error.message : "The local runtime probe failed.");
      },
    );
    return () => { active = false; };
  }, [engine, retryCount]);

  const checkTensorFlowRuntime = () => {
    if (typeof Worker === "undefined") return;
    tensorflowProbeCleanup.current?.();
    setProbeState("checking");
    setProbeError(null);
    const probeId = crypto.randomUUID();
    let worker: Worker;
    try {
      worker = new Worker(new URL("../../app/labs/neural/training.worker.ts", import.meta.url), {
        type: "module",
        name: "confluence-tensorflow-runtime-probe",
      });
    } catch {
      setProbeState("failed");
      setProbeError("The browser could not start the TensorFlow.js lab worker.");
      return;
    }
    let settled = false;
    const finish = (passed: boolean, reason?: string) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      worker.terminate();
      if (tensorflowProbeCleanup.current === cancelProbe) tensorflowProbeCleanup.current = null;
      setProbeState(passed ? "passed" : "failed");
      setProbeError(reason ?? null);
    };
    const cancelProbe = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      worker.terminate();
      if (tensorflowProbeCleanup.current === cancelProbe) tensorflowProbeCleanup.current = null;
    };
    tensorflowProbeCleanup.current = cancelProbe;
    const timeout = setTimeout(() => finish(false, "TensorFlow.js did not complete its startup check within 15 seconds."), 15_000);
    worker.onmessage = (event: MessageEvent<unknown>) => {
      const value = event.data;
      if (!value || typeof value !== "object") return;
      const response = value as Record<string, unknown>;
      if (response.probe_id !== probeId) return;
      if (response.type === "runtime-probe-error") {
        finish(false, typeof response.message === "string" ? response.message : "TensorFlow.js startup check failed.");
      } else if (response.type === "runtime-probe-result") {
        const valid = response.backend === "cpu" && response.version === "4.22.0" && response.checksum === 14;
        finish(valid, valid ? undefined : "TensorFlow.js returned an unexpected runtime version or canary result.");
      }
    };
    worker.onerror = () => finish(false, "The TensorFlow.js lab worker could not load or run.");
    worker.onmessageerror = () => finish(false, "The TensorFlow.js startup response could not be read.");
    try {
      worker.postMessage({ type: "probe-runtime", probe_id: probeId });
    } catch {
      finish(false, "The TensorFlow.js startup check could not be sent to the worker.");
    }
  };

  const route: LabRouteReadiness = resolveLabRouteReadiness(engine, {
    ...browserCapabilities,
    pyodideProbePassed: probeState === "passed",
    pyodideProbeFailed: probeState === "failed" && engine === "pyodide",
    tensorflowProbePassed: probeState === "passed" && engine === "tensorflow-worker",
    tensorflowProbeFailed: probeState === "failed" && engine === "tensorflow-worker",
  });
  const status = (engine === "pyodide" || engine === "tensorflow-worker") && probeState === "checking" ? "checking" : route.status;
  const detail = probeError ?? route.reason;
  const statusLabel = status === "checking" ? "Checking local runtime" : status === "ready" ? "Local route ready" : status === "unavailable" ? "Local route unavailable" : "Startup check pending";

  return (
    <p className="mt-2 text-[10px] leading-4 text-muted-foreground" role="status" aria-live="polite" aria-atomic="true">
      <span className="font-semibold text-foreground">{statusLabel}: </span>{detail}
      {engine === "pyodide" && status === "unavailable" && <button type="button" className="ml-1 underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring" onClick={() => { setProbeState("checking"); setProbeError(null); setRetryCount((current) => current + 1); }}>Retry check</button>}
      {engine === "tensorflow-worker" && browserCapabilities.worker && status !== "checking" && status !== "ready" && <button type="button" className="ml-1 underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring" onClick={checkTensorFlowRuntime}>{status === "unavailable" ? "Retry startup check" : "Check startup"}</button>}
    </p>
  );
}
