import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));

test("tokenizer route binds the actual bounded BPE and position computations to the lab", async () => {
  const component = await readFile(resolve(here, "../../src/components/llm/TokenizerLab.tsx"), "utf8");
  const worker = await readFile(resolve(here, "../../src/components/llm/tokenizer.worker.ts"), "utf8");
  const route = await readFile(resolve(here, "../../src/app/labs/tokenizer/page.tsx"), "utf8");

  assert.match(route, /<TokenizerLab\s*\/>/u);
  assert.match(component, /new Worker\(new URL\("\.\/tokenizer\.worker\.ts", import\.meta\.url\)/u);
  assert.match(component, /coordinator\.start<TokenizerResult>\("tokenizer-position"/u);
  assert.match(component, /validateTokenizerResult\(computed, request\)/u);
  assert.match(worker, /import \{ runTokenizerExperiment \} from "\.\.\/\.\.\/lib\/llm\/tokenizer-experiment\.mjs"/u);
  assert.match(worker, /const result = runTokenizerExperiment\(\{/u,
    "the worker and artifact validator share the same bounded deterministic computation");
  for (const field of ["corpus", "input", "mergeCount", "position", "selectedTokenId"]) {
    assert.match(worker, new RegExp(`${field}: request\\.${field}`, "u"));
  }
  assert.match(component, /Source text with computed token coverage/u);
  assert.match(component, /Step through actual merge evidence/u);
  assert.match(component, /No special tokens in this fixture/u);
  assert.match(component, /not a pretrained model tokenizer/u);
  assert.match(component, /Content version/u);
  assert.match(component, /Export this run as JSON/u);
});
