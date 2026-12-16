export type LineChartProvenance =
  | "live-computation"
  | "deterministic-simulation"
  | "recorded-replay"
  | "concept-illustration";

export interface LineChartAxis {
  label: string;
  unit: string;
}

export interface LineChartPoint {
  x: number;
  y: number;
}

export interface LineChartSeriesInput {
  id: string;
  label: string;
  points: LineChartPoint[];
}

export interface LineChartContractInput {
  xAxis: LineChartAxis;
  yAxis: LineChartAxis;
  provenance: LineChartProvenance;
  series: LineChartSeriesInput[];
}

export interface LineChartContract {
  readonly xAxis: Readonly<LineChartAxis>;
  readonly yAxis: Readonly<LineChartAxis>;
  readonly provenance: LineChartProvenance;
  readonly series: readonly Readonly<{
    id: string;
    label: string;
    points: readonly Readonly<LineChartPoint>[];
  }>[];
  readonly xDomain: readonly [number, number];
  readonly yDomain: readonly [number, number];
}

export interface PlotBounds {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface ProjectedLineChartSeries {
  readonly id: string;
  readonly label: string;
  readonly points: readonly Readonly<LineChartPoint & { px: number; py: number }>[];
}

export function createLineChartContract(input: LineChartContractInput): LineChartContract;
export function projectLineChart(
  contract: LineChartContract,
  bounds: PlotBounds,
): readonly ProjectedLineChartSeries[];
export function summarizeLineChart(contract: LineChartContract): string;
