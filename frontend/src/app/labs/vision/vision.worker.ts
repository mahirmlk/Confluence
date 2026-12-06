import {
  compareMasks,
  convolveValid,
  detectComponents,
  makeSyntheticGroundTruth,
  makeSyntheticImage,
  maxPoolValid,
  relu,
  thresholdMask,
  VISION_KERNELS,
  type VisionKernelName,
} from "@/lib/vision/image-ops";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@/lib/compute/worker-contract";

type VisionRequest = {
  type: "run";
  request_id: number;
  run_id: string;
  attempt_id: string;
  operation: "preview";
  kernel: VisionKernelName;
  stride: 1 | 2;
  threshold: number;
};

type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};
const workerScope = self as unknown as WorkerScope;

function eventBase(request: VisionRequest, sequence: number) {
  return {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: request.run_id,
    attempt_id: request.attempt_id,
    request_id: request.request_id,
    sequence,
    timestamp: new Date().toISOString(),
    source: "JavaScript Web Worker" as const,
  } as const;
}

function isRequest(value: unknown): value is VisionRequest {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.getPrototypeOf(value) !== Object.prototype) return false;
  const request = value as Record<string, unknown>;
  return Object.keys(request).length === 8
    && ["type", "request_id", "run_id", "attempt_id", "operation", "kernel", "stride", "threshold"].every((key) => Object.hasOwn(request, key))
    && request.type === "run" && Number.isInteger(request.request_id)
    && (request.request_id as number) >= 1 && (request.request_id as number) <= 2_147_483_647
    && typeof request.run_id === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(request.run_id)
    && typeof request.attempt_id === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(request.attempt_id)
    && request.operation === "preview" && Object.hasOwn(VISION_KERNELS, String(request.kernel))
    && (request.stride === 1 || request.stride === 2)
    && Number.isInteger(request.threshold) && (request.threshold as number) >= 0 && (request.threshold as number) <= 255;
}

workerScope.addEventListener("message", (message) => {
  if (!isRequest(message.data)) return;
  const request = message.data;
  workerScope.postMessage({ ...eventBase(request, 1), type: "queued", message: "The fixed synthetic-image preview passed its worker-boundary schema and pixel budget." });
  workerScope.postMessage({ ...eventBase(request, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const image = makeSyntheticImage();
    const truth = makeSyntheticGroundTruth();
    const kernel = VISION_KERNELS[request.kernel];
    const rawFeature = convolveValid(image, kernel.values, { stride: request.stride });
    const activated = relu(rawFeature);
    const pooled = maxPoolValid(activated, 2, 2);
    const mask = thresholdMask(image, request.threshold);
    const result = {
      image,
      truth,
      rawFeature,
      activated,
      pooled,
      mask,
      metrics: compareMasks(mask, truth),
      components: detectComponents(mask),
    };
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "result",
      result,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "computer-vision",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local image operation failed safely.").slice(0, 4096) || "The local image operation failed safely.",
    });
  }
});
