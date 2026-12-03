import { useMemo, useState } from "react";
import {
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
  type ColumnDef,
  type SortingState,
} from "@tanstack/react-table";
import { ChevronsUpDown } from "lucide-react";
import { modelNames, type Estimate, type Overview } from "./api/contracts";
import { fmt } from "./PopulationChart";

type Row = { name: string; metrics: Record<string, Estimate> };
export function Leaderboard({ report }: { report: Overview }) {
  const [sorting, setSorting] = useState<SortingState>([]);
  const rows = useMemo(
    () =>
      modelNames(report).flatMap((name) =>
        report.leaderboard?.[name]
          ? [{ name, metrics: report.leaderboard[name] }]
          : [],
      ),
    [report],
  );
  const columns = useMemo<ColumnDef<Row>[]>(
    () => [
      { accessorKey: "name", header: "Model" },
      ...Array.from(new Set(rows.flatMap((r) => Object.keys(r.metrics)))).map(
        (metric): ColumnDef<Row> => ({
          id: `metric:${metric}`,
          header: metric.replaceAll("_", " "),
          accessorFn: (r) => r.metrics[metric]?.value ?? undefined,
          sortUndefined: "last",
          sortingFn: "basic",
          cell: ({ row }) => {
            const m = row.original.metrics[metric];
            if (m?.value == null)
              return <span>{m?.reason || "Unavailable"}</span>;
            return (
              <>
                <strong>{fmt(m.value)}</strong>
                {m.interval && (
                  <small>
                    {fmt(m.interval.level * 100)}% CI [{fmt(m.interval.lower)},{" "}
                    {fmt(m.interval.upper)}]
                  </small>
                )}
                {m.reason && <small>{m.reason}</small>}
                {m.uncertainty_reason && <small>{m.uncertainty_reason}</small>}
                <small>
                  {m.unit?.replaceAll("_", " ")}
                  {m.denominator != null
                    ? ` · denominator ${fmt(m.denominator)}`
                    : m.support != null
                      ? ` · n = ${fmt(m.support)}`
                      : ""}
                  {m.weighted_support != null
                    ? ` · w = ${fmt(m.weighted_support)}`
                    : ""}
                </small>
              </>
            );
          },
        }),
      ),
    ],
    [rows],
  );
  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });
  return (
    <section>
      <h2>Model leaderboard</h2>
      <p>
        Full population at each model’s captured operating point. Intervals,
        when available, apply only to that point.
      </p>
      {!rows.length ? (
        <p>No metric estimates captured.</p>
      ) : (
        <div
          className="table-scroll"
          role="region"
          aria-label="Scrollable model leaderboard"
          tabIndex={0}
        >
          <table className="leaderboard">
            <caption className="sr">
              Population metrics at captured operating points
            </caption>
            <thead>
              {table.getHeaderGroups().map((g) => (
                <tr key={g.id}>
                  {g.headers.map((h) => (
                    <th
                      key={h.id}
                      scope="col"
                      aria-sort={
                        h.column.getIsSorted() === "asc"
                          ? "ascending"
                          : h.column.getIsSorted() === "desc"
                            ? "descending"
                            : "none"
                      }
                    >
                      <button onClick={h.column.getToggleSortingHandler()}>
                        {flexRender(h.column.columnDef.header, h.getContext())}{" "}
                        <ChevronsUpDown size={14} aria-hidden="true" />
                      </button>
                    </th>
                  ))}
                </tr>
              ))}
            </thead>
            <tbody>
              {table.getRowModel().rows.map((r) => (
                <tr key={r.id}>
                  {r.getVisibleCells().map((c, i) =>
                    i === 0 ? (
                      <th key={c.id} scope="row">
                        {r.original.name}
                      </th>
                    ) : (
                      <td key={c.id}>
                        {flexRender(c.column.columnDef.cell, c.getContext())}
                      </td>
                    ),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
