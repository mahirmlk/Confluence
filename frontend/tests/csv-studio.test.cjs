const test = require("node:test");
const assert = require("node:assert/strict");
const { parseCsvText } = require("../src/lib/datasets/csv-studio.cjs");

test("parses UTF-8 CSV quoting, escaped quotes, commas and embedded line breaks", () => {
  const parsed = parseCsvText('\ufeffname,note,value\r\nA,"contains, comma",1\r\nB,"two lines\nwith ""quotes""",2\r\n');
  assert.deepEqual(parsed.columns, ["name", "note", "value"]);
  assert.deepEqual(parsed.rows, [
    ["A", "contains, comma", "1"],
    ["B", 'two lines\nwith "quotes"', "2"],
  ]);
});

test("profiles blanks, numeric quantiles, category counts and pairwise correlations from rows", () => {
  const parsed = parseCsvText("a,b,label\n1,2,yes\n2,4,no\n3,,yes\n4,8,no\n");
  assert.deepEqual(parsed.profile.columns[0].numeric, { min: 1, q1: 1.75, median: 2.5, q3: 3.25, max: 4 });
  assert.equal(parsed.profile.columns[1].missing_count, 1);
  assert.equal(parsed.profile.columns[2].inferred_type, "categorical");
  assert.deepEqual(parsed.profile.columns[2].categories, [{ value: "no", count: 2 }, { value: "yes", count: 2 }]);
  assert.equal(parsed.profile.correlations.length, 1);
  assert.equal(parsed.profile.correlations[0].pearson_r, 1);
  assert.equal(parsed.profile.correlations[0].complete_pair_count, 3);
});

test("leaves formula-looking content as inert text and profiles blank-only columns", () => {
  const parsed = parseCsvText("formula,empty\n=1+1,\n@SUM(A1:A2),\n");
  assert.equal(parsed.rows[0][0], "=1+1");
  assert.equal(parsed.rows[1][0], "@SUM(A1:A2)");
  assert.equal(parsed.profile.columns[0].inferred_type, "categorical");
  assert.equal(parsed.profile.columns[1].inferred_type, "empty");
  assert.equal(parsed.profile.columns[1].missing_count, 2);
});

test("keeps quartiles and correlation finite for large but finite input values", () => {
  const parsed = parseCsvText("a,b\n-1e308,1e308\n1e308,-1e308\n");
  assert.equal(Number.isFinite(parsed.profile.columns[0].numeric.q1), true);
  assert.equal(Number.isFinite(parsed.profile.columns[0].numeric.median), true);
  assert.equal(parsed.profile.correlations[0].pearson_r, -1);
});

test("rejects malformed headers, row widths, quotes, NUL and bounded-input overflow", () => {
  assert.throws(() => parseCsvText("a,a\n1,2\n"), /unique/);
  assert.throws(() => parseCsvText("a,b\n1\n"), /same number/);
  assert.throws(() => parseCsvText('a\n"unfinished'), /inside a quoted cell/);
  assert.throws(() => parseCsvText("a\n\u0000\n"), /NUL/);
  assert.throws(() => parseCsvText("a\n1\n2\n", { maxRows: 1 }), /row limit/);
  assert.throws(() => parseCsvText("a,b\n1,2\n", { maxColumns: 1 }), /column limit/);
  assert.throws(() => parseCsvText("a\n12345\n", { maxCellLength: 4 }), /cell exceeds/);
});
