import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("tokenizer position lesson uses the shared fixed JavaScript worker lifecycle", async () => {
  const [component, worker, engine, schema, contract] = await Promise.all([
    read("../src/components/llm/TokenizerLab.tsx"),
    read("../src/components/llm/tokenizer.worker.ts"),
    read("../../packages/compute-core/src/experiment-engine.ts"),
    read("../../packages/module-registry/config-schemas.cjs"),
    read("../../packages/schemas/src/worker-contract.ts"),
  ]);

  assert.match(component, /new JavaScriptRunCoordinator\(/u);
  assert.match(component, /tokenizer-position.*tokenizer\.worker\.ts/su);
  assert.match(component, /onClick=\{cancelRun\}/u);
  assert.match(component, /role="status" aria-live="polite"/u);
  assert.match(component, /snapshot\.provenance\.engine/u);
  assert.match(component, /validateTokenizerResult\(computed, request\)/u);
  assert.match(component, /pendingRunTimerRef/u);
  assert.match(component, /setInput\(event\.target\.value\); setPlaying\(false\)/u);
  assert.doesNotMatch(component, /\blearnBpe\(|\btokenize\(|\bbuildContextVectors\(/u);
  assert.match(engine, /"tokenizer-position"/u);
  assert.match(engine, /new TextEncoder\(\)\.encode\(request\.corpus\)\.length <= 2_048/u);
  assert.match(engine, /tokenizer-position worker reuses deterministic byte-level BPE[\s\S]*32 merge steps \(64 compact before\/after states\)/u);
  assert.match(engine, /playback selects stored compact frames locally/u);
  assert.match(engine, /Corpus, input, merge-count, position, or selection edits start a bounded worker run/u);
  assert.match(schema, /"tokenizer-position": Object\.freeze\(\{\s*version: 1/u);
  const tokenizerSchema = schema.slice(schema.indexOf('"tokenizer-position"'), schema.indexOf('"computer-vision"'));
  assert.doesNotMatch(tokenizerSchema, /traceIndex/u);
  assert.match(component, /type TokenizerRequest = \{ corpus: string; input: string; mergeCount: number; position: number; selectedTokenId: number \| null \}/u);
  assert.match(engine, /Object\.keys\(request\)\.length === 5[\s\S]*?selectedTokenId/u);
  assert.match(component, /const overlappingPoints = points\.filter\(\(point\) => point\.byteStart < nextByteOffset && point\.byteEnd > byteOffset\)/u);
  assert.match(component, /byteOffset === sourceBytes\.length/u);
  assert.match(component, /steps: CompactStep\[\]/u);
  assert.match(component, /const selectedStep = result\?\.steps\[traceIndex - 1\]/u);
  assert.match(component, /FRAME_MAX_CHUNKS = 4/u);
  assert.match(component, /FRAME_CHUNK_TEXT_LIMIT = 4_096/u);
  assert.match(contract, /MAX_RESULT_NODES = 150_000/u);
  assert.match(contract, /MAX_RESULT_TEXT_TOTAL = 1_500_000/u);
  assert.ok(64 * 2_048 * 6 * 4 / 3 < 1_500_000, "the full before/after trace stays below the shared text limit");
  assert.match(component, /getUint16\(index \+ 2\)/u);
});

test("tokenizer worker reuses the authored math and bounds its structured-clone request", async () => {
  const [worker, registry] = await Promise.all([
    read("../src/components/llm/tokenizer.worker.ts"),
    read("../../packages/module-registry/index.cjs"),
  ]);

  assert.match(worker, /from "\.\.\/\.\.\/lib\/llm\/tokenizer-core\.mjs"/u);
  assert.match(worker, /corpusBytes\.length > MAX_INPUT_BYTES \* 4 \|\| inputBytes\.length > MAX_INPUT_BYTES/u);
  assert.match(worker, /tokenize\(request\.corpus, model, MAX_INPUT_BYTES \* 4\)/u);
  assert.match(worker, /tokenize\(request\.corpus, learnBpe\(request\.corpus, 0\), MAX_INPUT_BYTES \* 4\)/u);
  assert.match(worker, /steps: model\.steps\.map\(\(step\) =>/u);
  assert.match(worker, /FRAME_CHUNK_BYTES = 3_072/u);
  assert.match(worker, /view\.setUint16\(offset \+ 2, token\.start\)/u);
  assert.match(worker, /beforeCompact: compactFrame\(step\.before\)/u);
  assert.match(worker, /afterCompact: compactFrame\(step\.after\)/u);
  assert.match(worker, /algorithm: "tokenizer-position"/u);
  assert.match(registry, /id: "tokenizer-position"[\s\S]*?compute: "javascript"/u);
  assert.match(registry, /storedMergeSteps: \{ max: 32 \}[\s\S]*storedBeforeAfterStates: \{ max: 64 \}[\s\S]*compactFrameChunks: \{ max: 4 \}/u);
  assert.doesNotMatch(worker, /traceIndex/u);
});
