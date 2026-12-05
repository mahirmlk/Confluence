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
    { label: "Retrieval Lab", href: "/labs/retrieval", hint: "Lab" },
  ]);
  await readFile(route, "utf8");
});
