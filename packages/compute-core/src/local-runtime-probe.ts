export interface LocalRuntimeProbeResult {
  workerReady: true;
  webassemblyReady: true;
  /** Runtime of a fixed 20,000-step worker canary; this is not a benchmark. */
  elapsedMs: number;
}

let probePromise: Promise<LocalRuntimeProbeResult> | null = null;

const EXPECTED_CANARY_CHECKSUM = 1_150_424_344;

/**
 * Check the same-origin local compute worker and WebAssembly before downloading
 * Pyodide assets. The canary uses fixed synthetic arithmetic and sends no data.
 */
export function probeLocalRuntime(): Promise<LocalRuntimeProbeResult> {
  if (probePromise) return probePromise;
  probePromise = new Promise<LocalRuntimeProbeResult>((resolve, reject) => {
    if (typeof Worker === "undefined") {
      reject(new Error("This browser does not support local compute workers."));
      return;
    }

    const probeId = `${Date.now().toString(16)}-${Math.random().toString(16).slice(2)}`;
    let worker: Worker;
    try {
      worker = new Worker("/workers/ml-core.worker.js", { name: "confluence-runtime-probe" });
    } catch {
      reject(new Error("The browser could not start the local compute worker. Check worker restrictions and retry."));
      return;
    }

    let settled = false;
    const finish = (error?: Error, result?: LocalRuntimeProbeResult) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      worker.terminate();
      if (error) reject(error);
      else if (result) resolve(result);
      else reject(new Error("The local runtime probe returned no result."));
    };
    const timeout = setTimeout(() => finish(new Error("The local compute worker did not answer its startup probe in time.")), 2_000);

    worker.onmessage = (event: MessageEvent<unknown>) => {
      const value = event.data;
      if (typeof value !== "object" || value === null || Array.isArray(value)) return;
      const response = value as Record<string, unknown>;
      if (response.type !== "capability-probe-result" || response.probe_id !== probeId) return;
      if (response.workerReady !== true || response.webassemblyReady !== true) {
        finish(new Error("This browser worker is running, but WebAssembly is unavailable for the local Python runtime."));
        return;
      }
      if (response.checksum !== EXPECTED_CANARY_CHECKSUM
        || !Number.isInteger(response.elapsedMs) || (response.elapsedMs as number) < 0 || (response.elapsedMs as number) > 2_000) {
        finish(new Error("The local runtime probe returned an unexpected canary result."));
        return;
      }
      finish(undefined, { workerReady: true, webassemblyReady: true, elapsedMs: response.elapsedMs as number });
    };
    worker.onerror = () => finish(new Error("The browser could not load the local compute worker."));
    worker.onmessageerror = () => finish(new Error("The browser could not read the local runtime probe response."));
    try {
      worker.postMessage({ type: "capability-probe", probe_id: probeId });
    } catch {
      finish(new Error("The browser could not send the startup probe to its local compute worker."));
    }
  }).catch((error: unknown) => {
    probePromise = null;
    throw error;
  });
  return probePromise;
}
