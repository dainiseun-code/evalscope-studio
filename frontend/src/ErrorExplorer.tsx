import { useMemo, useState, useEffect } from "react";
import {
  useReactTable,
  getCoreRowModel,
  type ColumnDef,
  flexRender,
} from "@tanstack/react-table";
import type { DatasetMetadata } from "./api/contracts";
import type { Chip, LiveActions, RequestBody, Rows } from "./api/liveTypes";
import type { Predicate } from "./api/slices";
import { fmt } from "./PopulationChart";
import { copyText, saveFile, useQuery } from "./store/live";

export function ChipBar({
  chips,
  remove,
  clear,
}: {
  chips: Chip[];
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
              onClick={() => remove(c.id)}
              aria-label={`Remove ${c.label}`}
            >
              {c.label} ×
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
function RowTable({
  rows,
  columns,
  sort,
  descending,
  onSort,
}: {
  rows: Rows["rows"];
  columns: string[];
  sort: string | null;
  descending: boolean;
  onSort: (name: string) => void;
}) {
  const defs = useMemo<ColumnDef<Record<string, unknown>>[]>(
    () =>
      columns.map((name) => ({
        id: name,
        accessorFn: (row) => row[name],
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
          Current page of matching population rows
        </caption>
        <thead>
          {table.getHeaderGroups().map((g) => (
            <tr key={g.id}>
              {g.headers.map((h) => (
                <th
                  key={h.id}
                  scope="col"
                  aria-sort={
                    h.id === sort
                      ? descending
                        ? "descending"
                        : "ascending"
                      : "none"
                  }
                >
                  <button onClick={() => onSort(h.id)}>
                    {h.id}
                    {h.id === sort ? (descending ? " ↓" : " ↑") : ""}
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
function FeatureFilter({
  metadata,
  onChip,
}: {
  metadata: DatasetMetadata;
  onChip: (chip: Chip) => void;
}) {
  const columns = metadata.columns ?? [];
  const [column, setColumn] = useState(columns[0]?.name ?? ""),
    [op, setOp] = useState("eq"),
    [one, setOne] = useState(""),
    [two, setTwo] = useState("");
  if (!columns.length) return null;
  const dtype = columns.find((c) => c.name === column)?.dtype ?? "",
    numeric = /^(u?int|float|decimal)/i.test(dtype);
  const scalar = (v: string) =>
    numeric
      ? Number(v)
      : /^bool/i.test(dtype) && ["true", "false"].includes(v)
        ? v === "true"
        : v;
  const nullCheck = op === "is_null" || op === "is_not_null";
  const valid = (v: string) =>
    numeric
      ? v.trim() !== "" && Number.isFinite(Number(v))
      : /^bool/i.test(dtype)
        ? ["true", "false"].includes(v)
        : true;
  function apply() {
    const predicate: Predicate = nullCheck
      ? { column, operator: op }
      : op === "range"
        ? {
            operator: "and",
            children: [
              { column, operator: "ge", value: scalar(one) },
              { column, operator: "le", value: scalar(two) },
            ],
          }
        : { column, operator: op, value: scalar(one) };
    onChip({
      id: `feature:${column}`,
      label: `${column} ${op.replaceAll("_", " ")}${nullCheck ? "" : ` ${one}${op === "range" ? ` … ${two}` : ""}`}`,
      filter: { kind: "feature", predicate },
    });
  }
  return (
    <details>
      <summary>Filter by column</summary>
      <form
        className="controls"
        onSubmit={(e) => {
          e.preventDefault();
          apply();
        }}
      >
        <label>
          Column
          <select
            value={column}
            onChange={(e) => {
              setColumn(e.target.value);
              setOp("eq");
              setOne("");
              setTwo("");
            }}
          >
            {columns.map((c) => (
              <option key={c.name}>{c.name}</option>
            ))}
          </select>
        </label>
        <label>
          Condition
          <select value={op} onChange={(e) => setOp(e.target.value)}>
            {[
              ["eq", "Equals"],
              ["ne", "Does not equal"],
              ...(numeric
                ? [
                    ["range", "Inclusive range"],
                    ["lt", "Less than"],
                    ["gt", "Greater than"],
                  ]
                : []),
              ["is_null", "Is missing"],
              ["is_not_null", "Is not missing"],
            ].map(([v, s]) => (
              <option key={v} value={v}>
                {s}
              </option>
            ))}
          </select>
        </label>
        {!nullCheck && (
          <label>
            {op === "range" ? "Minimum" : "Value"}
            <input value={one} onChange={(e) => setOne(e.target.value)} />
          </label>
        )}
        {op === "range" && (
          <label>
            Maximum
            <input value={two} onChange={(e) => setTwo(e.target.value)} />
          </label>
        )}
        <button
          disabled={
            !nullCheck &&
            (!valid(one) ||
              (op === "range" && (!valid(two) || Number(one) > Number(two))))
          }
        >
          Apply column filter
        </button>
      </form>
    </details>
  );
}
export function ErrorExplorer({
  api,
  context,
  chips,
  metadata,
  onChip,
  onQuery,
}: {
  api: LiveActions;
  context: RequestBody;
  chips: Chip[];
  metadata: DatasetMetadata;
  onChip: (chip: Chip) => void;
  onQuery?: (q: RequestBody) => void;
}) {
  const [paging, setPaging] = useState({ key: "", page: 1 }),
    [size, setSize] = useState(20),
    [sort, setSort] = useState<string | null>(null),
    [desc, setDesc] = useState(false);
  const [search, setSearch] = useState(""),
    [lang, setLang] = useState<"polars" | "pandas">("polars"),
    [msg, setMsg] = useState(""),
    [busy, setBusy] = useState(false);
  const filters = chips.map((c) => c.filter),
    key = JSON.stringify([context, filters, sort, desc, size]),
    page = paging.key === key ? paging.page : 1;
  const request = {
    ...context,
    filters,
    page,
    page_size: size,
    sort_by: sort,
    descending: desc,
  };
  useEffect(() => {
    onQuery?.({ sort_by: sort, descending: desc });
  }, [sort, desc, onQuery]);
  const { data, error } = useQuery(api, "rows", request);
  const cols = useMemo(
    () => (data?.rows.length ? Object.keys(data.rows[0]) : []),
    [data],
  );
  const code =
    (lang === "polars" ? data?.polars_code : data?.pandas_code) ?? "";
  async function download(format: "parquet" | "csv") {
    setBusy(true);
    try {
      await saveFile(api, "export/rows", { ...request, format });
      setMsg(`Downloaded all matching rows (${format}).`);
    } catch (e) {
      setMsg(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <section
      className="explorer view-stack"
      aria-label="Persistent error explorer"
    >
      <div>
        <h2>Error explorer</h2>
        <p>
          Full evaluation rows matching all active filters. Default order:
          errors first by confidence, then original order when no score is
          available.
        </p>
        <form
          className="controls"
          onSubmit={(e) => {
            e.preventDefault();
            if (search.trim())
              onChip({
                id: "search",
                label: `Search: ${search}`,
                filter: { kind: "search", text: search },
              });
          }}
        >
          <label>
            Search rows
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </label>
          <button disabled={!search.trim()}>Apply search</button>
        </form>
        <FeatureFilter metadata={metadata} onChip={onChip} />
        {error ? (
          <p role="alert">{error}</p>
        ) : !data ? (
          <p role="status">Loading matching records…</p>
        ) : (
          <>
            <p>
              <strong>{fmt(data.total)} matching population rows</strong> of{" "}
              {fmt(metadata.row_count)}. Page {page} of{" "}
              {Math.max(1, Math.ceil(data.total / size))}.
            </p>
            {data.rows.length ? (
              <RowTable
                columns={cols}
                rows={data.rows}
                sort={sort}
                descending={desc}
                onSort={(n) => {
                  setDesc(n === sort ? !desc : false);
                  setSort(n);
                }}
              />
            ) : (
              <p>No rows match the current filters.</p>
            )}
            <div className="controls">
              <label>
                Rows per page
                <select
                  value={size}
                  onChange={(e) => setSize(Number(e.target.value))}
                >
                  {[10, 20, 50, 100].map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
              <button
                disabled={page === 1}
                onClick={() => setPaging({ key, page: page - 1 })}
              >
                Previous
              </button>
              <button
                disabled={page * size >= data.total}
                onClick={() => setPaging({ key, page: page + 1 })}
              >
                Next
              </button>
              {sort !== null && (
                <button
                  onClick={() => {
                    setSort(null);
                    setDesc(false);
                  }}
                >
                  Restore confidence order
                </button>
              )}
            </div>
            <details>
              <summary>Selected vs. overall feature distributions</summary>
              {(data.distributions ?? []).length ? (
                data.distributions.map((d) => (
                  <div className="table-scroll" key={d.column}>
                    <table>
                      <caption>
                        {d.column} · {d.kind}
                      </caption>
                      <thead>
                        <tr>
                          <th>Bin</th>
                          <th>Selected rows</th>
                          <th>Population rows</th>
                        </tr>
                      </thead>
                      <tbody>
                        {d.bins.map((b, i) => (
                          <tr key={i}>
                            <th scope="row">{b.label}</th>
                            <td>{fmt(b.selected)}</td>
                            <td>{fmt(b.overall)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))
              ) : (
                <p>No feature distributions available.</p>
              )}
            </details>
            <div className="controls">
              <button disabled={busy} onClick={() => download("csv")}>
                Download all matches (CSV)
              </button>
              <button disabled={busy} onClick={() => download("parquet")}>
                Download all matches (Parquet)
              </button>
            </div>
            <details>
              <summary>Reproduce this filter</summary>
              <div className="controls">
                <label>
                  Code language
                  <select
                    value={lang}
                    onChange={(e) => setLang(e.target.value as typeof lang)}
                  >
                    <option value="polars">Polars</option>
                    <option value="pandas">pandas</option>
                  </select>
                </label>
                <button
                  disabled={!code}
                  onClick={async () =>
                    setMsg(
                      (await copyText(code))
                        ? "Filter code copied."
                        : "Clipboard unavailable. Select the code below and copy it manually.",
                    )
                  }
                >
                  Copy filter code
                </button>
              </div>
              <pre tabIndex={0}>{code || "Code not available."}</pre>
            </details>
          </>
        )}
        {msg && <p role="status">{msg}</p>}
      </div>
    </section>
  );
}
