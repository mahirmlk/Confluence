import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { createRequire } from "node:module";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const { PALETTE_PAGES, filterPaletteItems } = require("../src/components/layout/search-palette-contract.cjs");

test("retrieval lab is linked from the command palette to its implemented route", async () => {
  const palette = await readFile(resolve(here, "../src/components/layout/SearchPalette.tsx"), "utf8");
  const route = resolve(here, "../src/app/labs/retrieval/page.tsx");

  assert.match(palette, /PALETTE_PAGES/u);
  assert.deepEqual(filterPaletteItems(PALETTE_PAGES, "retrieval"), [
    { label: "Your documents (RAG ingestion)", href: "/labs/retrieval/ingestion", hint: "Tool" },
    { label: "Retrieval Lab", href: "/labs/retrieval", hint: "Lab" },
  ]);
  await readFile(route, "utf8");
});

test("retrieval lab routes computation through its bounded local worker and shared engine", async () => {
  const component = await readFile(resolve(here, "../src/components/retrieval/RetrievalLab.tsx"), "utf8");
  const worker = await readFile(resolve(here, "../src/components/retrieval/retrieval.worker.ts"), "utf8");
  const registry = await readFile(resolve(here, "../../packages/module-registry/index.cjs"), "utf8");

  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /retrieval\.worker\.ts/u);
  assert.match(component, /window\.setTimeout\(\(\) => \{/u);
  assert.match(component, /window\.clearTimeout\(timer\)/u);
  assert.match(component, /aria-live="polite"/u);
  assert.doesNotMatch(component, /API_URL|axios|fetch\(/u);
  assert.match(worker, /import \{ runRetrievalExperiment \} from "@confluence\/retrieval-core\/experiment"/u);
  assert.match(worker, /const \{ result \} = runRetrievalExperiment\(\{/u,
    "the bounded worker delegates to the shared retrieval computation used by artifact validation");
  assert.match(worker, /graphDepth: request\.graphDepth/u);
  assert.match(worker, /Object\.keys\(value\)\.length !== REQUEST_KEYS\.length/u);
  assert.match(worker, /algorithm: "retrieval"/u);
  assert.match(registry, /id: "retrieval"[\s\S]*?compute: "javascript"/u);
});
