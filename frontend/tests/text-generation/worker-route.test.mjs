import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");

test("token sampling runs the existing decoder in its catalogued local worker", () => {
  const page = read("src/app/labs/text-generation/TextGenerationLab.tsx");
  const worker = read("src/app/labs/text-generation/sampling.worker.ts");
  const engine = read("../packages/compute-core/src/experiment-engine.ts");

  assert.match(page, /new JavaScriptRunCoordinator/u);
  assert.match(page, /new Worker\(new URL\("\.\/sampling\.worker\.ts"/u);
  assert.match(page, /validateSamplingResult\(output\.result, prompt, options\)/u);
  assert.doesNotMatch(page, /runSamplingExperiment\(/u);
  assert.match(worker, /runSamplingExperiment\(request\.prompt, request\.options\)/u);
  assert.match(worker, /algorithm: "text-generation"/u);
  assert.match(worker, /request\.options\.seed/u);
  assert.match(engine, /"text-generation"/u);
  assert.match(engine, /this\.validSamplingRequest\(request\)/u);
});
