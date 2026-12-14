import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("Transformer Microscope routes the authored forward pass and LoRA kernels through a fixed worker", async () => {
  const [component, worker, engine, schema, registry, core, lora, experiment] = await Promise.all([
    read("../src/app/labs/transformer/TransformerMicroscope.tsx"),
    read("../src/app/labs/transformer/transformer.worker.ts"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/module-registry/config-schemas.cjs"),
    read("../../packages/module-registry/index.cjs"),
    read("../../packages/transformer-core/src/tiny-transformer.ts"),
    read("../../packages/transformer-core/src/lora-adapter.ts"),
    read("../../packages/transformer-core/src/experiment.ts"),
  ]);

  assert.match(component, /new JavaScriptRunCoordinator\(/u);
  assert.match(component, /ComputeEstimateNote estimate=\{computeEstimate\}/u);
  assert.match(component, /if \(generation === generationRef\.current\) setComputeEstimate\(estimate\)/u);
  assert.match(component, /ComputeEstimateNote/u);
  assert.match(component, /new Worker\(new URL\("\.\/transformer\.worker\.ts"/u);
  assert.match(component, /onClick=\{cancelRun\}/u);
  assert.match(component, /role="status" aria-live="polite"/u);
  assert.match(component, /validateTransformerResult\(computed, request\)/u);
  assert.match(component, /expectedTokens\.length !== length/u);
  assert.match(component, /const normalizedPrompt = prompt\.trim\(\)/u);
  assert.match(component, /provenance\.algorithm !== "transformer-microscope"/u);
  assert.doesNotMatch(component, /runTinyTransformer\(|computeLoraUpdate\(|getTinyTransformerMlpInputWeights\(/u);
  assert.match(component, /values=\{base\.queries\}/u);
  assert.match(component, /values=\{base\.keys\}/u);
  assert.match(component, /values=\{base\.values\}/u);
  assert.match(component, /attention\.scores\.map/u);
  assert.match(component, /attention\.weights\[rowIndex\]\[colIndex\]/u);
  assert.match(component, /values=\{base\.afterAttention\}/u);
  assert.match(component, /values=\{base\.mlpPreActivation\}/u);
  assert.match(component, /base\.logits\[index\]/u);
  assert.match(component, /values=\{update\.effectiveWeights\}/u);
  assert.doesNotMatch(component, /Array\.from\(\{ length: 4 \}, \(\) => Array\(4\)\.fill\(0\)\)/u);

  assert.match(worker, /from "@confluence\/transformer-core\/tiny-transformer"/u);
  assert.match(worker, /from "@confluence\/transformer-core\/lora-adapter"/u);
  assert.match(worker, /from "@confluence\/transformer-core\/experiment"/u);
  assert.match(worker, /runTransformerExperiment\(\{ prompt: request\.prompt, factors: request\.factors \}\)/u);
  assert.match(worker, /algorithm: "transformer-microscope"/u);
  assert.match(worker, /transformerSequenceLength\(value\.prompt\) > 8/u);

  // The three kernel calls moved from the worker into the experiment module
  // when the worker gained bounded-request identity/schema handling; the
  // worker now delegates to runTransformerExperiment (see above) and must
  // not call the kernels directly.
  assert.doesNotMatch(worker, /runTinyTransformer\(|computeLoraUpdate\(|runTinyTransformerWithMlpInputWeights\(/u);
  assert.match(experiment, /runTinyTransformer\(config\.prompt\)/u);
  assert.match(experiment, /computeLoraUpdate\(getTinyTransformerMlpInputWeights\(\), config\.factors\)/u);
  assert.match(experiment, /runTinyTransformerWithMlpInputWeights\(config\.prompt, update\.effectiveWeights\)/u);

  assert.match(schema, /"transformer-microscope": Object\.freeze\(\{\s*version: 1/u);
  assert.match(schema, /transformerMicroscopeConfig = alternatives/u);
  assert.match(schema, /array\(array\(number\(-4, 4\), rank, rank\), 4, 4\)/u);
  assert.match(schema, /array\(array\(number\(-4, 4\), 4, 4\), rank, rank\)/u);
  assert.match(engine, /"transformer-microscope"/u);
  assert.match(engine, /transformerSequenceLength\(request\.prompt\) > 8/u);
  assert.match(registry, /id: "transformer-microscope"[\s\S]*?schemaVersion: 1/u);
  assert.match(registry, /loraRank: \{ min: 1, max: 4 \}/u);
  assert.match(registry, /sequenceTokensIncludingBos: \{ max: 8 \}/u);
  assert.match(core, /const logits = output\[output\.length - 1\]/u);
  assert.match(lora, /const scaling = factors\.alpha \/ rank/u);
});
