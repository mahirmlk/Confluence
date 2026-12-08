import type { ReactNode } from "react";

export interface AccessibleDataTableColumn {
  id: string;
  label: string;
  unit?: string;
}

export interface AccessibleDataTableRow {
  id: string;
  cells: ReactNode[];
}

/** Semantic table companion for charts, using the exact values that drive the visualization. */
export function AccessibleDataTable({
  caption,
  columns,
  rows,
  rowHeaderColumn = 0,
  maxHeightClassName = "max-h-64",
}: {
  caption: string;
  columns: AccessibleDataTableColumn[];
  rows: AccessibleDataTableRow[];
  rowHeaderColumn?: number | null;
  maxHeightClassName?: string;
}) {
  if (columns.length === 0 || rows.some((row) => row.cells.length !== columns.length)) return null;

  return (
    <div className={`overflow-auto ${maxHeightClassName}`} role="region" aria-label={caption} tabIndex={0}>
      <table className="w-full border-collapse text-left">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column.id} scope="col" className="p-1">
                {column.label}{column.unit ? ` (${column.unit})` : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id} className="border-t border-border">
              {row.cells.map((cell, index) => rowHeaderColumn === index
                ? <th key={columns[index].id} scope="row" className="p-1 font-normal">{cell}</th>
                : <td key={columns[index].id} className="p-1">{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
