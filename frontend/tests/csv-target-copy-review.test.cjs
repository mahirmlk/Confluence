const test = require("node:test");
const assert = require("node:assert/strict");
const { findExactTargetCopyColumns, parseCsvText } = require("@confluence/datasets-core/csv-studio");

test("exact target-copy review includes unselected categorical and numeric fields", () => {
  const parsed = parseCsvText([
    "target,selected_numeric,unselected_category,unrelated",
    "approved,approved,approved,red",
    "rejected,rejected,rejected,blue",
    "approved,approved,approved,red",
  ].join("\n"));

  assert.deepEqual(findExactTargetCopyColumns(parsed.columns, parsed.rows, "target"), [
    { name: "selected_numeric", comparableRows: 3, totalRows: 3 },
    { name: "unselected_category", comparableRows: 3, totalRows: 3 },
  ]);
});

test("direct-copy review compares nonblank pairs only and excludes partial matches", () => {
  const parsed = parseCsvText([
    "target,partial,exact",
    "yes,yes,yes",
    "no,maybe,no",
    " , , ",
  ].join("\n"));

  assert.deepEqual(findExactTargetCopyColumns(parsed.columns, parsed.rows, "target"), [
    { name: "exact", comparableRows: 2, totalRows: 3 },
  ]);
  assert.deepEqual(findExactTargetCopyColumns(parsed.columns, parsed.rows, "missing"), []);
});
