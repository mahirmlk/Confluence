import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));

test("tokenizer route binds the actual bounded BPE and position computations to the lab", async () => {
  const component = await readFile(resolve(here, "../../src/components/llm/TokenizerLab.tsx"), "utf8");
  const route = await readFile(resolve(here, "../../src/app/labs/tokenizer/page.tsx"), "utf8");

  assert.match(route, /<TokenizerLab\s*\/>/u);
  assert.match(component, /learnBpe\(corpus, mergeCount\)/u);
  assert.match(component, /tokenize\(input, model\)/u);
  assert.match(component, /buildContextVectors\(corpusTokens, 2\)/u);
  assert.match(component, /compareContextVectors\(selectedVector, vector\)/u);
  assert.match(component, /sinusoidalPosition\(position, 8\)/u);
  assert.match(component, /rotateWithPosition\(BASE_VECTOR, position\)/u);
  assert.match(component, /Source text with computed token coverage/u);
  assert.match(component, /Step through actual merge evidence/u);
  assert.match(component, /No special tokens in this fixture/u);
  assert.match(component, /not a pretrained model tokenizer/u);
  assert.match(component, /Content version/u);
  assert.match(component, /Export this run as JSON/u);
});
