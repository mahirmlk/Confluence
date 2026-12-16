export type NumericColumnSummary = { min: number; q1: number; median: number; q3: number; max: number };
export type CategoryCount = { value: string; count: number };
export type CsvColumnProfile = {
  name: string;
  inferred_type: "empty" | "numeric" | "categorical";
  missing_count: number;
  non_missing_count: number;
  unique_count: number;
  numeric: NumericColumnSummary | null;
  categories: CategoryCount[] | null;
};
export type CsvProfile = {
  columns: CsvColumnProfile[];
  correlations: Array<{ feature_a: string; feature_b: string; pearson_r: number | null; complete_pair_count: number }>;
  correlation_feature_limit: number;
};
export type ExactDuplicateRowSummary = { duplicate_row_count: number; duplicate_group_count: number; sample_row_numbers: number[] };
export type ParsedCsv = { columns: string[]; rows: string[][]; profile: CsvProfile; duplicate_rows: ExactDuplicateRowSummary };
export type CsvLimits = { maxRows?: number; maxColumns?: number; maxCellLength?: number };
export type DelimitedTextOptions = CsvLimits & { delimiter?: "," | "\t" };
export const DEFAULT_LIMITS: Readonly<{ maxRows: 10000; maxColumns: 50; maxCellLength: number }>;
export function parseCsvText(input: string, options?: CsvLimits): ParsedCsv;
export function parseTabSeparatedText(input: string, options?: CsvLimits): ParsedCsv;
export function parseTextTable(input: string, options?: CsvLimits): ParsedCsv;
export function parseJsonTable(input: string, options?: CsvLimits): ParsedCsv;
export function findExactTargetCopyColumns(columns: readonly string[], rows: readonly string[][], targetName: string): Array<{ name: string; comparableRows: number; totalRows: number }>;

