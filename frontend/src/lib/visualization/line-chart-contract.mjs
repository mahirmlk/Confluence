const VALID_PROVENANCE = new Set([
  "live-computation",
  "deterministic-simulation",
  "recorded-replay",
  "concept-illustration",
]);

function requiredText(value, name) {
  if (typeof value !== "string" || value.trim() === "") {
    throw new TypeError(`${name} must be a non-empty string.`);
  }
  return value.trim();
}

function finiteNumber(value, name) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number.`);
  }
  return value;
}

function paddedDomain(min, max) {
  if (min !== max) return [min, max];
  const padding = Math.max(Math.abs(min) * 0.05, 0.5);
  return [min - padding, max + padding];
}

/**
 * Validate and freeze measured line-series data for reusable visualizations.
 * This contract preserves raw observations and computes domains from values;
 * chart consumers must not silently replace invalid values with zero.
 */
export function createLineChartContract(input) {
  if (!input || typeof input !== "object") {
    throw new TypeError("Chart input must be an object.");
  }
  const xAxis = Object.freeze({
    label: requiredText(input.xAxis?.label, "xAxis.label"),
    unit: requiredText(input.xAxis?.unit, "xAxis.unit"),
  });
  const yAxis = Object.freeze({
    label: requiredText(input.yAxis?.label, "yAxis.label"),
    unit: requiredText(input.yAxis?.unit, "yAxis.unit"),
  });
  if (!VALID_PROVENANCE.has(input.provenance)) {
    throw new TypeError("provenance must identify how the plotted values were produced.");
  }
  if (!Array.isArray(input.series) || input.series.length === 0) {
    throw new TypeError("At least one data series is required.");
  }

  const ids = new Set();
  const allX = [];
  const allY = [];
  const series = input.series.map((candidate, seriesIndex) => {
    const id = requiredText(candidate?.id, `series[${seriesIndex}].id`);
    if (ids.has(id)) throw new TypeError(`Series id '${id}' is duplicated.`);
    ids.add(id);
    const label = requiredText(candidate?.label, `series[${seriesIndex}].label`);
    if (!Array.isArray(candidate.points) || candidate.points.length === 0) {
      throw new TypeError(`Series '${id}' must contain at least one point.`);
    }
    let previousX = -Infinity;
    const points = candidate.points.map((point, pointIndex) => {
      const x = finiteNumber(point?.x, `series '${id}' point ${pointIndex} x`);
      const y = finiteNumber(point?.y, `series '${id}' point ${pointIndex} y`);
      if (x <= previousX) {
        throw new TypeError(`Series '${id}' x-values must be strictly increasing.`);
      }
      previousX = x;
      allX.push(x);
      allY.push(y);
      return Object.freeze({ x, y });
    });
    return Object.freeze({ id, label, points: Object.freeze(points) });
  });

  const [xMin, xMax] = paddedDomain(Math.min(...allX), Math.max(...allX));
  const [yMin, yMax] = paddedDomain(Math.min(...allY), Math.max(...allY));
  return Object.freeze({
    xAxis,
    yAxis,
    provenance: input.provenance,
    series: Object.freeze(series),
    xDomain: Object.freeze([xMin, xMax]),
    yDomain: Object.freeze([yMin, yMax]),
  });
}

/** Project the actual numeric observations to an SVG plot rectangle. */
export function projectLineChart(contract, bounds) {
  const left = finiteNumber(bounds?.left, "bounds.left");
  const top = finiteNumber(bounds?.top, "bounds.top");
  const width = finiteNumber(bounds?.width, "bounds.width");
  const height = finiteNumber(bounds?.height, "bounds.height");
  if (width <= 0 || height <= 0) {
    throw new RangeError("Plot width and height must be greater than zero.");
  }
  const [xMin, xMax] = contract.xDomain;
  const [yMin, yMax] = contract.yDomain;
  const xRange = xMax - xMin;
  const yRange = yMax - yMin;
  return Object.freeze(contract.series.map((series) => Object.freeze({
    id: series.id,
    label: series.label,
    points: Object.freeze(series.points.map(({ x, y }) => Object.freeze({
      x,
      y,
      px: left + ((x - xMin) / xRange) * width,
      py: top + height - ((y - yMin) / yRange) * height,
    }))),
  })));
}

export function summarizeLineChart(contract) {
  const seriesLabels = contract.series.map(({ label }) => label).join(", ");
  return `${contract.series.length} measured series (${seriesLabels}). ` +
    `Horizontal axis: ${contract.xAxis.label} in ${contract.xAxis.unit}, ` +
    `from ${contract.xDomain[0]} to ${contract.xDomain[1]}. ` +
    `Vertical axis: ${contract.yAxis.label} in ${contract.yAxis.unit}, ` +
    `from ${contract.yDomain[0]} to ${contract.yDomain[1]}. ` +
    `Data source: ${contract.provenance}.`;
}
