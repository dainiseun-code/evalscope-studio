import { useMemo } from "react";
import {
  useReactTable,
  getCoreRowModel,
  flexRender,
  type ColumnDef,
} from "@tanstack/react-table";
export function ChipBar({
  chips,
  remove,
  clear,
}: {
  chips: { id: string; label: string }[];
  remove: (id: string) => void;
  clear: () => void;
}) {
  return (
    <div className="chipbar" aria-label="Active row filters">
      <strong>Explorer cohort</strong>
      {chips.length ? (
        <>
          {chips.map((c) => (
            <button
              key={c.id}
              aria-label={`Remove ${c.label}`}
              onClick={() => remove(c.id)}
            >
              <span className="chip-label">{c.label}</span>{" "}
              <span aria-hidden="true" className="chip-label">
                ×
              </span>
            </button>
          ))}
          <button onClick={clear}>Reset filters</button>
        </>
      ) : (
        <span>All evaluation rows</span>
      )}
    </div>
  );
}
export function RowTable({
  rows,
  columns,
  sort,
  descending,
  onSort,
  sample = false,
}: {
  rows: Record<string, unknown>[];
  columns: string[];
  sort: string | null;
  descending: boolean;
  onSort: (name: string) => void;
  sample?: boolean;
}) {
  const defs = useMemo<ColumnDef<Record<string, unknown>>[]>(
    () =>
      columns.map((name) => ({
        id: name,
        accessorFn: (r) => r[name],
        header: name,
        cell: ({ getValue }) => {
          const v = getValue();
          return v == null
            ? "—"
            : typeof v === "object"
              ? JSON.stringify(v)
              : String(v);
        },
      })),
    [columns],
  );
  const table = useReactTable({
    data: rows,
    columns: defs,
    getCoreRowModel: getCoreRowModel(),
    getRowId: (_, i) => String(i),
  });
  return (
    <div
      className="table-scroll"
      role="region"
      aria-label="Scrollable matching records"
      tabIndex={0}
    >
      <table className="records">
        <caption className="sr">
          {sample
            ? "Embedded sample matches"
            : "Current page of matching population rows"}
        </caption>
        <thead>
          {table.getHeaderGroups().map((g) => (
            <tr key={g.id}>
              {g.headers.map((h) => (
                <th
                  key={h.id}
                  scope="col"
                  aria-sort={
                    sort === h.id
                      ? descending
                        ? "descending"
                        : "ascending"
                      : "none"
                  }
                >
                  <button onClick={() => onSort(h.id)}>
                    {h.id}
                    {sort === h.id ? (descending ? " ↓" : " ↑") : ""}
                  </button>
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((r) => (
            <tr key={r.id}>
              {r.getVisibleCells().map((c) => (
                <td key={c.id}>
                  {flexRender(c.column.columnDef.cell, c.getContext())}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
