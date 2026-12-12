import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const requireCjs = createRequire(import.meta.url);
const FILES = ["csv-handoff.ts", "csv-studio.cjs", "csv-studio.d.cts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/datasets", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/datasets-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./csv-studio"], "./src/csv-studio.cjs");
  assert.equal(pkg.exports["./csv-handoff"], "./src/csv-handoff.ts");
  assert.match(pkg.scripts.sync, /sync-datasets-core/u);
});

test("csv-studio parsing runs standalone (shapes, profile, bounds, copy detection)", () => {
  const studio = requireCjs("../src/csv-studio.cjs");
  assert.deepEqual(studio.DEFAULT_LIMITS, { maxRows: 10000, maxColumns: 50, maxCellLength: 1048576 });

  const parsed = studio.parseCsvText("a,b,label\n1,2,yes\n2,4,no\n3,,yes\n4,8,no\n");
  assert.deepEqual(parsed.columns, ["a", "b", "label"]);
  assert.equal(parsed.rows.length, 4);
  assert.deepEqual(parsed.rows[2], ["3", "", "yes"]);
  const profileByName = Object.fromEntries(parsed.profile.columns.map((c) => [c.name, c]));
  assert.equal(profileByName.a.inferred_type, "numeric");
  assert.equal(profileByName.b.missing_count, 1);
  assert.equal(profileByName.label.missing_count, 0);

  const tsv = studio.parseTabSeparatedText("a\tb\n1\t2\n");
  assert.deepEqual(tsv.columns, ["a", "b"]);
  assert.deepEqual(tsv.rows, [["1", "2"]]);

  const json = studio.parseJsonTable('[{"x":1,"y":"a"},{"x":2,"y":"b"}]');
  assert.deepEqual(json.columns, ["x", "y"]);
  assert.deepEqual(json.rows, [["1", "a"], ["2", "b"]]);

  assert.throws(() => studio.parseCsvText("a,a\n1,2\n"), /unique/u);
  assert.throws(() => studio.parseCsvText("a,b\n1\n"), /same number/u);
  assert.throws(() => studio.parseCsvText("a\n1\n2\n", { maxRows: 1 }), /row limit/u);

  const copyFixture = studio.parseCsvText("x,label\na,a\nb,b\na,a\n");
  assert.deepEqual(studio.findExactTargetCopyColumns(copyFixture.columns, copyFixture.rows, "label"), [
    { name: "x", comparableRows: 3, totalRows: 3 },
  ]);
  assert.deepEqual(studio.findExactTargetCopyColumns(parsed.columns, parsed.rows, "label"), []);
});

test("csv-handoff validation runs standalone and fails closed without IndexedDB", async () => {
  const handoff = await import("../src/csv-handoff.ts");
  assert.equal(typeof globalThis.indexedDB, "undefined", "precondition: Node test runtime has no IndexedDB");

  const validFile = () => new File(["a,b,y\n1,2,0\n"], "data.csv", { type: "text/csv" });
  // File-type validation happens before any storage access.
  await assert.rejects(
    handoff.saveCsvHandoff(new File(["x"], "data.exe", { type: "text/csv" }), "y", ["a", "b"]),
    /Only a CSV/,
  );
  // Feature validation: target must not be listed as a feature.
  await assert.rejects(handoff.saveCsvHandoff(validFile(), "y", ["y", "a"]), /do not include the target/u);
  // Fully valid input reaches storage — which honestly reports unsupported here.
  await assert.rejects(handoff.saveCsvHandoff(validFile(), "y", ["a", "b"]), /does not support local dataset handoff/u);
  await assert.rejects(handoff.consumeCsvHandoff(), /does not support local dataset handoff/u);
  await assert.rejects(handoff.clearCsvHandoff(), /does not support local dataset handoff/u);
});
