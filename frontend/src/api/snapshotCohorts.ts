import type { Overview } from "./contracts";
import type {
  SavedFilter,
  SnapshotState,
  CapturedCohort,
  SavedChip,
} from "./snapshotTypes";
import type { Predicate } from "./slices";
import { decisionLabel } from "./decisions";

function canonical(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(canonical);
  if (v !== null && typeof v === "object")
    return Object.fromEntries(
      Object.entries(v)
        .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
        .map(([k, x]) => [k, canonical(x)]),
    );
  return v;
}
export function filterKey(f: SavedFilter) {
  // The same correctness cohort is invariant under a correctly oriented swap.
  if (f.kind === "disagreement" && f.b < f.a)
    f = {
      ...f,
      a: f.b,
      b: f.a,
      quadrant:
        f.quadrant === "only_a_right"
          ? "only_b_right"
          : f.quadrant === "only_b_right"
            ? "only_a_right"
            : f.quadrant,
    };
  if (f.kind === "search" && !f.columns?.length)
    f = { kind: "search", text: f.text };
  return JSON.stringify(canonical(f));
}
const keys = (fs: SavedFilter[]) => fs.map(filterKey).sort();
const same = (a: string[], b: string[]) =>
  JSON.stringify(a) === JSON.stringify(b);
export function savedFilters(s: SnapshotState): SavedFilter[] {
  return s.filters?.length
    ? s.filters
    : s.filter
      ? [{ kind: "feature", predicate: s.filter }]
      : [];
}
export function toChip(f: SavedFilter, i: number): SavedChip {
  switch (f.kind) {
    case "decision":
      return {
        id: `decision:${f.model}`,
        label: decisionLabel(f.model, f.positive),
        filter: f,
      };
    case "redacted":
      return { id: `private:${i}`, label: "Filter redacted", filter: f };
    case "confusion":
      return {
        id: `confusion:${f.model}`,
        label: `${f.model}: ${f.cell}`,
        filter: f,
      };
    case "multiclass_confusion":
      return {
        id: `multiclass_confusion:${f.model}`,
        label: `${f.model}: true ${String(f.true_class)} → pred ${String(f.predicted_class)}`,
        filter: f,
      };
    case "disagreement":
      return {
        id: "pair",
        label: `${f.a} → ${f.b}: ${f.quadrant.replaceAll("_", " ")}`,
        filter: f,
      };
    case "slice":
      return {
        id: `slice:${i}`,
        label: `${f.population} · ${f.lens.replaceAll("_", " ")}${f.target_class != null ? ` (${String(f.target_class)})` : ""}: ${describe(f.predicate)}`,
        filter: f,
      };
    case "feature":
      return { id: `feature:${i}`, label: describe(f.predicate), filter: f };
    case "search":
      return { id: `search:${i}`, label: `Search: ${f.text}`, filter: f };
  }
}
const describe = (p: Predicate): string =>
  p.children
    ? `(${p.children.map(describe).join(` ${p.operator} `)})`
    : `${p.column ?? ""} ${p.operator.replaceAll("_", " ")} ${p.values?.length ? JSON.stringify(p.values) : p.value != null ? JSON.stringify(p.value) : ""}`.trim();
/** Executed on visible sample rows only; missing columns or unknown operators
 * are unknown membership, never a reason to count a row as a match. */
function testPredicate(
  p: Predicate,
  row: Record<string, unknown>,
): boolean | null {
  if (p.children) {
    const a = p.children.map((c) => testPredicate(c, row));
    return p.operator === "and"
      ? a.includes(false)
        ? false
        : a.includes(null)
          ? null
          : true
      : p.operator === "or"
        ? a.includes(true)
          ? true
          : a.includes(null)
            ? null
            : false
        : null;
  }
  if (!p.column || !Object.hasOwn(row, p.column)) return null;
  const x = row[p.column],
    y = p.value,
    missing = x == null;
  if (p.operator === "is_null") return missing;
  if (p.operator === "is_not_null") return !missing;
  if (p.operator === "ne_missing") return x !== y;
  if (p.operator === "is_null_or_in" && missing) return true;
  if (p.operator === "f32_le" || p.operator === "f32_gt") {
    const value = missing ? p.impute : x;
    if (typeof value !== "number" || typeof y !== "number") return null;
    return p.operator === "f32_le"
      ? Math.fround(value) <= y
      : Math.fround(value) > y;
  }
  if (missing) return false;
  if (["is_in", "not_in", "is_null_or_in"].includes(p.operator)) {
    const member = (p.values ?? []).some((v) => v === x);
    return p.operator === "not_in" ? !member : member;
  }
  if (p.operator === "eq") return x === y;
  if (p.operator === "ne") return x !== y;
  if (!(
    (typeof x === "number" && typeof y === "number") ||
    (typeof x === "string" && typeof y === "string")
  ))
    return null;
  switch (p.operator) {
    case "lt":
      return x < y;
    case "le":
      return x <= y;
    case "gt":
      return x > y;
    case "ge":
      return x >= y;
    default:
      return null;
  }
}
export function isRedacted(r: Overview) {
  return !!(
    r.privacy?.redacted ||
    r.privacy?.sample_cap === 0 ||
    r.config?.no_samples ||
    r.config?.max_sample_rows === 0
  );
}

export function resolveCohort(
  report: Overview,
  state: SnapshotState,
  filters: SavedFilter[],
) {
  const pool = isRedacted(report) ? [] : (report.sample_rows ?? []),
    all = pool.map((_, i) => i);
  const wanted = keys(filters),
    original = same(wanted, keys(savedFilters(state))),
    opaque = filters.some((f) => f.kind === "redacted");
  const cohorts = report.cohorts ?? [];
  // Never treat a generic "redacted" marker as interchangeable with another
  // hidden expression. It is meaningful only in the original saved context.
  const exact =
    !opaque || original
      ? cohorts.find((c) => same(wanted, keys(c.filters)))
      : undefined;
  const valid = (c: CapturedCohort) =>
    c.sample_indices.filter(
      (i) => Number.isInteger(i) && i >= 0 && i < pool.length,
    );
  const total =
    original && state.matched != null
      ? state.matched
      : (exact?.total ??
        (!filters.length ? report.metadata?.row_count : null) ??
        null);
  if (exact)
    return { total, indices: valid(exact), exact, membershipKnown: true };
  if (!filters.length)
    return { total, indices: all, exact, membershipKnown: true };
  let indices = all;
  const covered = new Set<string>();
  if (!opaque)
    for (const c of cohorts) {
      const group = keys(c.filters);
      if (!group.length || !group.every((k) => wanted.includes(k))) continue;
      const membership = new Set(valid(c));
      indices = indices.filter((i) => membership.has(i));
      group.forEach((k) => covered.add(k));
    }
  for (const f of filters) {
    if (covered.has(filterKey(f))) continue;
    if (f.kind === "search") {
      indices = indices.filter((i) => {
        const row = pool[i];
        const cols = f.columns?.length ? f.columns : Object.keys(row);
        return cols.some(
          (k) =>
            typeof row[k] === "string" && (row[k] as string).includes(f.text),
        );
      });
      continue;
    }
    if (f.kind === "feature") {
      const matches = indices.map((i) => testPredicate(f.predicate, pool[i]));
      if (!matches.includes(null)) {
        indices = indices.filter((_, j) => matches[j]);
        continue;
      }
    }
    // No saved membership for this predicate/partition. In particular do not
    // guess Top-K ties or Discovery/Verification from the sample rows.
    return { total, indices: [], exact, membershipKnown: false };
  }
  return { total, indices, exact, membershipKnown: true };
}
export function sortedRows(
  rows: Record<string, unknown>[],
  column: string | null,
  descending: boolean,
  integerColumn = false,
) {
  if (!column) return rows;
  return [...rows].sort((a, b) => {
    const x = a[column],
      y = b[column];
    if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1;
    let v: number;
    if (
      integerColumn &&
      /^-?\d+$/.test(String(x)) &&
      /^-?\d+$/.test(String(y))
    ) {
      const left = BigInt(String(x)),
        right = BigInt(String(y));
      v = left < right ? -1 : left > right ? 1 : 0;
    } else
      v =
        typeof x === "number" && typeof y === "number"
          ? x - y
          : String(x).localeCompare(String(y));
    return descending ? -v : v;
  });
}
export function sampleCsv(rows: Record<string, unknown>[], cols: string[]) {
  const quote = (v: unknown) => {
    let s =
      v == null ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
    if (typeof v === "string" && /^(?:\s*[=+\-@]|[\t\r\n])/.test(s))
      s = `'${s}`;
    return `"${s.replaceAll('"', '""')}"`;
  };
  return (
    [cols, ...rows.map((r) => cols.map((k) => r[k]))]
      .map((a) => a.map(quote).join(","))
      .join("\r\n") + "\r\n"
  );
}
