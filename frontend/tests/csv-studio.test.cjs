const test = require("node:test");
const assert = require("node:assert/strict");
const { parseCsvText, parseTabSeparatedText, parseTextTable } = require("../src/lib/datasets/csv-studio.cjs");

test("parses UTF-8 CSV quoting, escaped quotes, commas and embedded line breaks", () => {
  const parsed = parseCsvText('\ufeffname,note,value\r\nA,"contains, comma",1\r\nB,"two lines\nwith ""quotes""",2\r\n');
  assert.deepEqual(parsed.columns, ["name", "note", "value"]);
  assert.deepEqual(parsed.rows, [
    ["A", "contains, comma", "1"],
    ["B", 'two lines\nwith "quotes"', "2"],
  ]);
});

test("parses quoted TSV fields, embedded tabs and line breaks while treating commas as content", () => {
  const parsed = parseTabSeparatedText('\ufeffname\tnote\tvalue\r\nA\t"contains\ttab, and comma"\t1\r\nB\t"two lines\nwith ""quotes"""\t2\r\n');
  assert.deepEqual(parsed.columns, ["name", "note", "value"]);
  assert.deepEqual(parsed.rows, [["A", "contains\ttab, and comma", "1"], ["B", 'two lines\nwith "quotes"', "2"]]);
  assert.equal(parsed.profile.columns[2].numeric.max, 2);
});

test("detects only one strict comma or tab table in TXT", () => {
  assert.deepEqual(parseTextTable('x,y\r\n1,"a,b"\r\n').rows, [["1", "a,b"]]);
  assert.deepEqual(parseTextTable('x\ty\r\n1\t"a\tb"\r\n').rows, [["1", "a\tb"]]);
  assert.throws(() => parseTextTable("plain text\nwithout a table"), /consistent comma- or tab-delimited/);
  assert.throws(() => parseTextTable("a,b\tc\n1,2\t3\n"), /ambiguous/);
  assert.throws(() => parseTextTable('a,b\n1,"unfinished'), /consistent comma- or tab-delimited/);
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

test("exact duplicate profile counts repeated rows and bounds example row positions", () => {
  const parsed = parseCsvText("x,label\n1,a\n1,a\n2,b\n1,a\n");
  assert.deepEqual(parsed.duplicate_rows, {
    duplicate_row_count: 2,
    duplicate_group_count: 1,
    sample_row_numbers: [2, 4],
  });
});

test("duplicate profiling compares parsed cell strings without normalizing numeric spellings", () => {
  const parsed = parseCsvText("value,label\n1,a\n1.0,a\n1,a\n");
  assert.equal(parsed.duplicate_rows.duplicate_row_count, 1);
  assert.equal(parsed.duplicate_rows.duplicate_group_count, 1);
  assert.deepEqual(parsed.duplicate_rows.sample_row_numbers, [3]);
});

test("duplicate row examples remain capped while total counts cover the full bounded file", () => {
  const csv = ["value", ...Array.from({ length: 12 }, () => "same")].join("\n");
  const parsed = parseCsvText(csv);
  assert.equal(parsed.duplicate_rows.duplicate_row_count, 11);
  assert.equal(parsed.duplicate_rows.duplicate_group_count, 1);
  assert.deepEqual(parsed.duplicate_rows.sample_row_numbers, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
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
  assert.throws(() => parseTabSeparatedText("a\tb\n1\n"), /same number/);
  assert.throws(() => parseTabSeparatedText("a\ta\n1\t2\n"), /unique/);
  assert.throws(() => parseTextTable("a\tb\n1\t\u0000\n"), /NUL/);
});

