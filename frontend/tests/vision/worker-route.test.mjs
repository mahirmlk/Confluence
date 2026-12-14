import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("computer vision runs the existing image kernels through a fixed catalogued worker", async () => {
  const [worker, engine, ui] = await Promise.all([
    read("../../src/app/labs/vision/vision.worker.ts"),
    read("../../../packages/compute-core/src/experiment-engine.ts"),
    read("../../src/app/labs/vision/VisionLab.tsx"),
  ]);

  assert.match(worker, /from "@confluence\/vision-core\/image-ops"/u);
  assert.match(worker, /import \{ runVisionExperiment, VISION_KERNELS, type VisionKernelName \} from "@confluence\/vision-core\/image-ops"/u);
  assert.match(worker, /const result = runVisionExperiment\(\{ operation: request\.operation, kernel: request\.kernel, stride: request\.stride, threshold: request\.threshold \}\)/u,
    "the validated worker request reaches the shared, tested vision kernels");
  assert.match(worker, /Object\.keys\(request\)\.length === 8/u);
  assert.match(worker, /request\.threshold as number\) <= 255/u);
  assert.match(worker, /algorithm: "computer-vision"/u);
  assert.match(engine, /"computer-vision"/u);
  assert.match(ui, /new JavaScriptRunCoordinator/u);
  assert.match(ui, /isVisionPreviewResult\(result, stride\)/u);
  assert.match(ui, /coordinatorRef\.current\?\.cancel\(run\.runId\)/u);
  assert.match(ui, /metricValues\.pixelAccuracy - correct \/ 81/u);
});
