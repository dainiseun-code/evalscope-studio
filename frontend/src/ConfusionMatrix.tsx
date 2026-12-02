import { useState } from "react";
import type { Confusion, Quadrant } from "./api/contracts";

const labels = {
  TP: "True positives",
  FN: "False negatives",
  FP: "False positives",
  TN: "True negatives",
};
const rows = [
  ["Positive", "TP", "FN"],
  ["Negative", "FP", "TN"],
] as const;
export function ConfusionMatrix({
  model,
  counts,
  showModel = true,
  selected,
  onSelect,
}: {
  model: string;
  counts: Confusion;
  showModel?: boolean;
  selected?: Quadrant | null;
  onSelect?: (cell: Quadrant | null) => void;
}) {
  const [local, setSelection] = useState<Quadrant | null>(null);
  const selection = selected === undefined ? local : selected;
  const all = [counts.TP, counts.FN, counts.FP, counts.TN];
  const total = all.every((n) => typeof n === "number")
    ? all.reduce<number>((a, b) => a + b!, 0)
    : null;
  const count = selection ? counts[selection] : undefined;
  return (
    <section className="matrix">
      {showModel && <h3>{model}</h3>}
      <p className="denominator">
        {total == null
          ? "Population size unavailable"
          : `${total.toLocaleString()} evaluated rows`}
      </p>
      <table>
        <caption className="sr">
          Confusion matrix for {model}. Population counts, not sample rows.
        </caption>
        <thead>
          <tr>
            <th scope="col">Actual</th>
            <th scope="col">Predicted +</th>
            <th scope="col">Predicted −</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([actual, ...keys]) => (
            <tr key={actual}>
              <th scope="row">{actual}</th>
              {keys.map((k) => (
                <td key={k}>
                  <button
                    aria-label={`${model}: ${labels[k]}, ${counts[k] ?? "unavailable"} rows`}
                    aria-pressed={selection === k}
                    onClick={() => {
                      const next = selection === k ? null : k;
                      setSelection(next);
                      onSelect?.(next);
                    }}
                  >
                    <span>{counts[k]?.toLocaleString() ?? "—"}</span>
                    <small>{k}</small>
                  </button>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="detail" aria-live="polite">
        {selection
          ? `${labels[selection]}: ${count?.toLocaleString() ?? "unknown"} of ${total?.toLocaleString() ?? "unknown"} evaluated rows${count != null && total ? ` (${((100 * count) / total).toFixed(1)}%)` : ""}.`
          : "Select a count to see its share of evaluated rows."}
      </p>
    </section>
  );
}
