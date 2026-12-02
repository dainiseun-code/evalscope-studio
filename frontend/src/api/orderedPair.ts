import type { PairedComparison } from "./contracts";

/** Re-express saved population summaries; never fit a statistic or invert a slice. */
export function orderedPair(
  pairs: PairedComparison[],
  a: string,
  b: string,
  redacted: boolean,
) {
  const direct = pairs.find((p) => p.model_a === a && p.model_b === b);
  const p = direct ?? pairs.find((p) => p.model_a === b && p.model_b === a);
  if (!p) return null;
  if (direct)
    return {
      comparison: redacted ? { ...direct, scatter: [] } : direct,
      reversed: false,
    };
  const q = p.quadrants,
    h = p.delta_histogram,
    bins = p.score_bins;
  const negate = (n: number) => (n === 0 ? 0 : -n);
  const comparison: PairedComparison = {
    model_a: a,
    model_b: b,
    reason: p.reason,
    score_reason: p.score_reason,
    mcnemar: p.mcnemar,
    quadrants: q && {
      ...q,
      only_a_right: q.only_b_right,
      only_b_right: q.only_a_right,
    },
    deltas: Object.fromEntries(
      Object.entries(p.deltas ?? {}).map(([k, d]) => [
        k,
        {
          ...d,
          value: d.value == null ? null : negate(d.value),
          interval: d.interval && {
            ...d.interval,
            lower: negate(d.interval.upper),
            upper: negate(d.interval.lower),
          },
        },
      ]),
    ),
    scatter: redacted ? [] : p.scatter?.map(([x, y, t]) => [y, x, t]),
    score_bins: bins && {
      edges: bins.edges,
      counts: bins.edges
        .slice(1)
        .map((_, x) => bins.counts.map((col) => col[x])),
    },
    delta_histogram: h && {
      edges: [...h.edges].reverse().map(negate),
      counts: [...h.counts].reverse(),
    },
  };
  return { comparison, reversed: true };
}
