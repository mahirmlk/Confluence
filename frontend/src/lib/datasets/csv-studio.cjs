const DEFAULT_LIMITS = Object.freeze({
  maxRows: 10000,
  maxColumns: 50,
  maxCellLength: 1024 * 1024,
});

const NUMBER_PATTERN = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

function finiteNumber(value) {
  const trimmed = value.trim();
  if (!trimmed || !NUMBER_PATTERN.test(trimmed)) return null;
  const number = Number(trimmed);
  return Number.isFinite(number) ? number : null;
}

function quantile(sorted, probability) {
  if (sorted.length === 0) return null;
  const position = (sorted.length - 1) * probability;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const fraction = position - lower;
  return sorted[lower] * (1 - fraction) + sorted[upper] * fraction;
}

function parseRecords(text, limits, delimiter) {
  if (typeof text !== "string") throw new TypeError("CSV input must be decoded text.");
  if (text.includes("\0")) throw new Error("CSV contains a NUL byte and is not accepted as UTF-8 text.");

  const records = [];
  let record = [];
  let cell = "";
  let quoted = false;
  let closedQuote = false;

  const finishCell = () => {
    if (cell.length > limits.maxCellLength) throw new Error(`A CSV cell exceeds the ${limits.maxCellLength.toLocaleString()} character limit.`);
    record.push(cell);
    cell = "";
    closedQuote = false;
    if (record.length > limits.maxColumns) throw new Error(`CSV exceeds the ${limits.maxColumns} column limit.`);
  };

  const finishRecord = () => {
    finishCell();
    if (record.some((value) => value.length > 0)) {
      records.push(record);
      if (records.length > limits.maxRows + 1) throw new Error(`CSV exceeds the ${limits.maxRows.toLocaleString()} data row limit.`);
    }
    record = [];
  };

  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        cell += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
        closedQuote = true;
      } else {
        cell += character;
      }
      if (cell.length > limits.maxCellLength) throw new Error(`A CSV cell exceeds the ${limits.maxCellLength.toLocaleString()} character limit.`);
      continue;
    }

    if (closedQuote) {
      if (character === delimiter) finishCell();
      else if (character === "\n") finishRecord();
      else if (character === "\r") {
        if (text[index + 1] === "\n") index += 1;
        finishRecord();
      } else {
        throw new Error(`Unexpected character after a closing quote at character ${index + 1}.`);
      }
    } else if (character === '"') {
      if (cell.length !== 0) throw new Error(`Unexpected quote in an unquoted CSV cell at character ${index + 1}.`);
      quoted = true;
    } else if (character === delimiter) {
      finishCell();
    } else if (character === "\n") {
      finishRecord();
    } else if (character === "\r") {
      if (text[index + 1] === "\n") index += 1;
      finishRecord();
    } else {
      cell += character;
      if (cell.length > limits.maxCellLength) throw new Error(`A CSV cell exceeds the ${limits.maxCellLength.toLocaleString()} character limit.`);
    }
  }

  if (quoted) throw new Error("CSV ends inside a quoted cell.");
  if (record.length > 0 || cell.length > 0 || closedQuote) finishRecord();
  return records;
}

function profileColumns(columns, rows) {
  const columnProfiles = columns.map((name, columnIndex) => {
    const values = rows.map((row) => row[columnIndex]);
    const nonMissing = values.filter((value) => value.trim().length > 0);
    const uniqueCount = new Set(nonMissing).size;
    const parsedNumbers = nonMissing.map(finiteNumber);
    const isNumeric = nonMissing.length > 0 && parsedNumbers.every((value) => value !== null);
    const profile = {
      name,
      inferred_type: nonMissing.length === 0 ? "empty" : isNumeric ? "numeric" : "categorical",
      missing_count: rows.length - nonMissing.length,
      non_missing_count: nonMissing.length,
      unique_count: uniqueCount,
      numeric: null,
      categories: null,
    };

    if (isNumeric) {
      const sorted = parsedNumbers.slice().sort((left, right) => left - right);
      profile.numeric = {
        min: sorted[0],
        q1: quantile(sorted, 0.25),
        median: quantile(sorted, 0.5),
        q3: quantile(sorted, 0.75),
        max: sorted[sorted.length - 1],
      };
    } else if (nonMissing.length > 0) {
      const counts = new Map();
      nonMissing.forEach((value) => counts.set(value, (counts.get(value) ?? 0) + 1));
      profile.categories = [...counts.entries()]
        .sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0))
        .slice(0, 5)
        .map(([value, count]) => ({ value, count }));
    }
    return profile;
  });

  const numericIndexes = columnProfiles
    .map((profile, index) => ({ profile, index }))
    .filter(({ profile }) => profile.inferred_type === "numeric")
    .slice(0, 10);
  const correlations = [];
  for (let first = 0; first < numericIndexes.length; first += 1) {
    for (let second = first + 1; second < numericIndexes.length; second += 1) {
      const leftIndex = numericIndexes[first].index;
      const rightIndex = numericIndexes[second].index;
      const pairs = rows.flatMap((row) => {
        const x = finiteNumber(row[leftIndex]);
        const y = finiteNumber(row[rightIndex]);
        return x === null || y === null ? [] : [[x, y]];
      });
      const leftScale = Math.max(0, ...pairs.map((pair) => Math.abs(pair[0])));
      const rightScale = Math.max(0, ...pairs.map((pair) => Math.abs(pair[1])));
      const normalizedPairs = pairs.map(([x, y]) => [leftScale ? x / leftScale : 0, rightScale ? y / rightScale : 0]);
      const leftMean = normalizedPairs.length ? normalizedPairs.reduce((sum, pair) => sum + pair[0] / normalizedPairs.length, 0) : 0;
      const rightMean = normalizedPairs.length ? normalizedPairs.reduce((sum, pair) => sum + pair[1] / normalizedPairs.length, 0) : 0;
      let covariance = 0;
      let leftVariance = 0;
      let rightVariance = 0;
      normalizedPairs.forEach(([x, y]) => {
        covariance += (x - leftMean) * (y - rightMean);
        leftVariance += (x - leftMean) ** 2;
        rightVariance += (y - rightMean) ** 2;
      });
      const denominator = Math.sqrt(leftVariance * rightVariance);
      const pearson = pairs.length > 1 && denominator > 0 && Number.isFinite(denominator) && Number.isFinite(covariance)
        ? Math.max(-1, Math.min(1, covariance / denominator))
        : null;
      correlations.push({
        feature_a: columns[leftIndex],
        feature_b: columns[rightIndex],
        pearson_r: pearson,
        complete_pair_count: pairs.length,
      });
    }
  }

  return { columns: columnProfiles, correlations, correlation_feature_limit: 10 };
}

function profileExactDuplicateRows(rows) {
  const seen = new Map();
  const sampleRowNumbers = [];
  let duplicateRowCount = 0;
  let duplicateGroupCount = 0;
  rows.forEach((row, index) => {
    const key = JSON.stringify(row);
    const previous = seen.get(key);
    if (previous) {
      if (previous.count === 1) duplicateGroupCount += 1;
      previous.count += 1;
      duplicateRowCount += 1;
      if (sampleRowNumbers.length < 10) sampleRowNumbers.push(index + 1);
    } else {
      seen.set(key, { count: 1 });
    }
  });
  return { duplicate_row_count: duplicateRowCount, duplicate_group_count: duplicateGroupCount, sample_row_numbers: sampleRowNumbers };
}

function parseDelimitedText(input, options = {}) {
  if (typeof input !== "string") throw new TypeError("CSV input must be decoded text.");
  const delimiter = options.delimiter ?? ",";
  if (delimiter !== "," && delimiter !== "\t") throw new TypeError("The local dataset parser supports comma or tab delimiters.");
  const { delimiter: _delimiter, ...limitOptions } = options;
  const limits = { ...DEFAULT_LIMITS, ...limitOptions };
  for (const key of Object.keys(DEFAULT_LIMITS)) {
    if (!Number.isInteger(limits[key]) || limits[key] < 1) throw new TypeError(`${key} must be a positive integer.`);
  }
  const text = input.charCodeAt(0) === 0xfeff ? input.slice(1) : input;
  const records = parseRecords(text, limits, delimiter);
  if (records.length < 2) throw new Error("CSV must contain a header and at least one non-empty data row.");
  const header = records[0].map((value) => value.trim());
  if (header.some((value) => value.length === 0)) throw new Error("CSV column headers cannot be blank.");
  if (new Set(header).size !== header.length) throw new Error("CSV column headers must be unique after trimming whitespace.");
  if (records.slice(1).some((row) => row.length !== header.length)) throw new Error("Every non-empty data row must have the same number of cells as the header.");
  const rows = records.slice(1);
  return { columns: header, rows, profile: profileColumns(header, rows), duplicate_rows: profileExactDuplicateRows(rows) };
}

function parseTextTable(input, options = {}) {
  const candidates = [",", "\t"].flatMap((delimiter) => {
    try {
      const parsed = parseDelimitedText(input, { ...options, delimiter });
      return parsed.columns.length > 1 ? [{ delimiter, parsed }] : [];
    } catch {
      return [];
    }
  });
  if (candidates.length === 0) throw new Error("TXT must contain a consistent comma- or tab-delimited header and data rows.");
  if (candidates.length > 1) throw new Error("TXT delimiter is ambiguous; save the data as .csv or .tsv and try again.");
  return candidates[0].parsed;
}

function parseCsvText(input, options = {}) {
  return parseDelimitedText(input, { ...options, delimiter: "," });
}

function parseTabSeparatedText(input, options = {}) {
  return parseDelimitedText(input, { ...options, delimiter: "\t" });
}

module.exports = { DEFAULT_LIMITS, parseCsvText, parseTabSeparatedText, parseTextTable };

