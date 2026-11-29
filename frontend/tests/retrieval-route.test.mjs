import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));

test("retrieval lab is linked from the command palette to its implemented route", async () => {
  const palette = await readFile(resolve(here, "../src/components/layout/SearchPalette.tsx"), "utf8");
  const route = resolve(here, "../src/app/labs/retrieval/page.tsx");

  assert.match(palette, /label:\s*["']Retrieval lab["']/u);
  assert.match(palette, /href:\s*["']\/labs\/retrieval["']/u);
  assert.match(palette, /PAGES\.filter\(\(p\) => p\.label\.toLowerCase\(\)\.includes\(q\)\)/u);
  await readFile(route, "utf8");
});
