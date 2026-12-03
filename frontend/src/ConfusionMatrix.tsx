import { useState } from "react";
import type {
  Confusion,
  MulticlassConfusion,
  Quadrant,
  ScalarLabel,
} from "./api/contracts";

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

export interface MulticlassCell {
  trueClass: ScalarLabel;
  predictedClass: ScalarLabel;
}

export function MulticlassConfusionMatrix({
  model,
  confusion,
  showModel = true,
  selected,
  onSelect,
}: {
  model: string;
  confusion: MulticlassConfusion;
  showModel?: boolean;
  selected?: MulticlassCell | null;
  onSelect?: (cell: MulticlassCell | null) => void;
}) {
  const [local, setSelection] = useState<MulticlassCell | null>(null);
  const selection = selected === undefined ? local : selected;
  const total = confusion.counts.reduce(
    (sum, row) => sum + row.reduce((a, b) => a + b, 0),
    0,
  );
  const same = (a: MulticlassCell | null | undefined, i: ScalarLabel, j: ScalarLabel) =>
    a != null && a.trueClass === i && a.predictedClass === j;
  const selectedCount = selection
    ? (() => {
        const ri = confusion.labels.indexOf(selection.trueClass);
        const ci = confusion.labels.indexOf(selection.predictedClass);
        return ri >= 0 && ci >= 0 ? confusion.counts[ri]?.[ci] : undefined;
      })()
    : undefined;
  return (
    <section className="matrix">
      {showModel && <h3>{model}</h3>}
      <p className="denominator">{total.toLocaleString()} evaluated rows</p>
      <div className="table-scroll">
        <table>
          <caption className="sr">
            Multiclass confusion matrix for {model}. Population counts, not
            sample rows.
          </caption>
          <thead>
            <tr>
              <th scope="col">Actual \ Pred</th>
              {confusion.labels.map((lbl) => (
                <th scope="col" key={String(lbl)}>
                  {String(lbl)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {confusion.labels.map((trueLbl, i) => (
              <tr key={String(trueLbl)}>
                <th scope="row">{String(trueLbl)}</th>
                {confusion.labels.map((predLbl, j) => {
                  const cnt = confusion.counts[i]?.[j] ?? 0;
                  const pressed = same(selection, trueLbl, predLbl);
                  return (
                    <td key={String(predLbl)}>
                      <button
                        aria-label={`${model}: true ${String(trueLbl)}, predicted ${String(predLbl)}, ${cnt} rows`}
                        aria-pressed={pressed}
                        onClick={() => {
                          const next = pressed
                            ? null
                            : { trueClass: trueLbl, predictedClass: predLbl };
                          setSelection(next);
                          onSelect?.(next);
                        }}
                      >
                        <span>{cnt.toLocaleString()}</span>
                        {i === j && <small>correct</small>}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="detail" aria-live="polite">
        {selection
          ? `True ${String(selection.trueClass)} → Pred ${String(selection.predictedClass)}: ${selectedCount?.toLocaleString() ?? "unknown"} of ${total.toLocaleString()} evaluated rows${selectedCount != null && total ? ` (${((100 * selectedCount) / total).toFixed(1)}%)` : ""}.`
          : "Select a cell to see its share of evaluated rows."}
      </p>
    </section>
  );
}
