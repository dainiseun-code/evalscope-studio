import { useMemo, useState } from "react";
import { ArrowLeftRight } from "lucide-react";
import {
  modelNames,
  type Overview,
  type PairedComparison,
  type VerdictCell,
} from "./api/contracts";
import { orderedPair } from "./api/orderedPair";
import { fmt, PopulationChart } from "./PopulationChart";
import { pointLabel } from "./OverviewView";
import { RegressionSlices } from "./SliceCards";
import type { InspectCallback } from "./api/slices";

export interface ComparisonCohort {
  model_a: string;
  model_b: string;
  quadrant: VerdictCell;
}
const names: Record<VerdictCell, string> = {
  both_right: "Both right",
  both_wrong: "Both wrong",
  only_a_right: "Only A right",
  only_b_right: "Only B right",
};
function Disagreement({
  pair,
  cell,
  onCell,
}: {
  pair: PairedComparison;
  cell: VerdictCell | null;
  onCell: (k: VerdictCell | null) => void;
}) {
  const q = pair.quadrants;
  if (!q) return <p>Population disagreement counts not captured.</p>;
  const n = q.both_right + q.both_wrong + q.only_a_right + q.only_b_right;
  return (
    <>
      <p>{fmt(n)} population rows. Choose a cell to select that cohort.</p>
      <div className="matrix">
        <table>
          <caption className="sr">
            Disagreement matrix for {pair.model_a} and {pair.model_b}
          </caption>
          <thead>
            <tr>
              <th scope="col">Model A</th>
              <th scope="col">B right</th>
              <th scope="col">B wrong</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ["A right", "both_right", "only_a_right"],
                ["A wrong", "only_b_right", "both_wrong"],
              ] as const
            ).map(([label, ...keys]) => (
              <tr key={label}>
                <th scope="row">{label}</th>
                {keys.map((k) => (
                  <td key={k}>
                    <button
                      aria-pressed={cell === k}
                      aria-label={`${names[k]}: ${q[k]} of ${n} rows`}
                      onClick={() => onCell(cell === k ? null : k)}
                    >
                      <span>{fmt(q[k])}</span>
                      <small>{names[k]}</small>
                    </button>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p role="status">
        {cell
          ? `${names[cell]}: ${fmt(q[cell])} of ${fmt(n)} population rows.${cell === "only_a_right" ? ` These are regressions for ${pair.model_b} relative to ${pair.model_a}.` : ""}`
          : "No disagreement cohort selected."}
      </p>
    </>
  );
}

function BinGrid({ pair }: { pair: PairedComparison }) {
  const bins = pair.score_bins;
  if (!bins?.counts.length) return <p>No aggregate score grid captured.</p>;
  const n = bins.edges.length - 1,
    idx = bins.edges.slice(1).map((_, i) => i),
    max = Math.max(1, ...bins.counts.map((col) => Math.max(0, ...col)));
  const label = (i: number) =>
    `[${fmt(bins.edges[i])}, ${fmt(bins.edges[i + 1])}${i === n - 1 ? "]" : ")"}`;
  return (
    <figure className="population-chart">
      <figcaption>Population score density</figcaption>
      <p>
        Aggregate rows per score bin. Horizontal: A ({pair.model_a}); vertical:
        B ({pair.model_b}). Darker bins contain more rows.
      </p>
      <svg
        className="density-grid"
        role="img"
        aria-label="Score density, with numeric counts in the table below"
        viewBox="-2 -1 104 104"
      >
        <rect width="100" height="100" fill="#eef2f6" />
        {bins.counts.flatMap((col, x) =>
          col.map((value, y) => (
            <rect
              key={`${x}-${y}`}
              x={(x * 100) / n}
              y={((n - y - 1) * 100) / n}
              width={100 / n}
              height={100 / n}
              fill="#195798"
              opacity={value / max}
            />
          )),
        )}
      </svg>
      <p>Scores increase from 0 to 1, left to right and bottom to top.</p>
      <details>
        <summary>Aggregate score-bin counts</summary>
        <div className="table-scroll">
          <table>
            <caption className="sr">
              Population counts by score interval
            </caption>
            <thead>
              <tr>
                <th>B ↓ / A →</th>
                {idx.map((x) => (
                  <th key={x} scope="col">
                    {label(x)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[...idx].reverse().map((y) => (
                <tr key={y}>
                  <th scope="row">{label(y)}</th>
                  {idx.map((x) => (
                    <td key={x}>{fmt(bins.counts[x]?.[y])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
const pFormat = (p: number | null | undefined) =>
  p == null ? "Not captured" : p > 0 && p < 0.0001 ? "< 0.0001" : fmt(p);
function Diagnostics({
  pair,
  redacted,
  isRegression,
}: {
  pair: PairedComparison;
  redacted: boolean;
  isRegression: boolean;
}) {
  const h = pair.delta_histogram;
  const hard = Boolean(pair.score_reason);
  return (
    <section>
      <h2>{isRegression ? "Prediction agreement" : "Score agreement"}</h2>
      {hard ? (
        <p>{pair.score_reason}</p>
      ) : (
        <>
          {redacted ? (
            <>
              <p>
                {isRegression
                  ? "Row-level predictions omitted."
                  : "Row-level scores omitted."}{" "}
                Only aggregate population bins are shown.
              </p>
              <BinGrid pair={pair} />
            </>
          ) : pair.scatter?.length ? (
            <>
              <p>
                Scatter contains {fmt(pair.scatter.length)} sampled prediction
                pairs; it is not a population count.
              </p>
              <PopulationChart
                title={
                  isRegression
                    ? "Sampled predictions (B vs A)"
                    : "Sampled scores by observed label"
                }
                kind="scatter"
                unitAxes={!isRegression}
                xLabel={`A (${pair.model_a})`}
                yLabel={`B (${pair.model_b})`}
                series={
                  isRegression
                    ? [
                        {
                          name: "Sampled pairs",
                          points: pair.scatter.map(([x, y]) => [x, y]),
                        },
                      ]
                    : [0, 1].map((t) => ({
                        name: t ? "Actual positive" : "Actual negative",
                        points: pair
                          .scatter!.filter((p) => p[2] === t)
                          .map(([x, y]) => [x, y]),
                      }))
                }
              />
            </>
          ) : (
            <BinGrid pair={pair} />
          )}
          {h?.counts.length ? (
            <PopulationChart
              title="Population score differences"
              kind="bar"
              xLabel="B score minus A score"
              yLabel="Population rows"
              xLabels={h.counts.map(
                (_, i) => `${fmt(h.edges[i])} to ${fmt(h.edges[i + 1])}`,
              )}
              series={[
                { name: "Population", points: h.counts.map((v, i) => [i, v]) },
              ]}
            />
          ) : (
            <p>Population score-difference histogram not captured.</p>
          )}
        </>
      )}
    </section>
  );
}
export function ComparisonView({
  report,
  onCohortChange,
  initialPair,
  onSliceInspect,
  controlledPair,
  controlledCell,
}: {
  report: Overview;
  onCohortChange?: (selection: ComparisonCohort | null) => void;
  initialPair?: [string, string];
  onSliceInspect?: InspectCallback;
  controlledPair?: [string, string];
  controlledCell?: VerdictCell | null;
}) {
  const models = modelNames(report);
  const saved = initialPair ?? report.config?.default_pair;
  const [localPair, setPair] = useState<[string, string]>(
    saved && saved[0] !== saved[1] && saved.every((n) => models.includes(n))
      ? saved
      : [models[0], models[1]],
  );
  const [a, b] = controlledPair ?? localPair;
  const [localCell, setCell] = useState<VerdictCell | null>(null);
  const cell = controlledCell === undefined ? localCell : controlledCell;
  const redacted = Boolean(
    report.privacy?.redacted ||
    report.privacy?.sample_cap === 0 ||
    report.config?.no_samples ||
    report.config?.max_sample_rows === 0,
  );
  const match = useMemo(
    () => orderedPair(report.comparisons ?? [], a, b, redacted),
    [report, a, b, redacted],
  );
  const pair = match?.comparison;
  const change = (A: string, B: string) => {
    setPair([A, B]);
    setCell(null);
    onCohortChange?.(null);
    onSliceInspect?.(null);
  };
  const pick = (k: VerdictCell | null) => {
    setCell(k);
    onCohortChange?.(k ? { model_a: a, model_b: b, quadrant: k } : null);
  };
  return (
    <div className="view-stack">
      <section>
        <h2>Model comparison</h2>
        {models.length < 2 ? (
          <p>
            Comparison needs two models. Single-model metrics remain available
            in Overview.
          </p>
        ) : (
          <>
            <p>
              Paired differences are model B minus model A, evaluated on the
              same population.
            </p>
            {!controlledPair && (
              <div className="pair-controls">
                <label>
                  Model A
                  <select
                    aria-label="Model A"
                    value={a}
                    onChange={(e) =>
                      change(e.target.value, e.target.value === b ? a : b)
                    }
                  >
                    {models.map((m) => (
                      <option key={m}>{m}</option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  className="swap"
                  onClick={() => change(b, a)}
                >
                  <ArrowLeftRight size={16} aria-hidden="true" /> Swap A and B
                </button>
                <label>
                  Model B
                  <select
                    aria-label="Model B"
                    value={b}
                    onChange={(e) =>
                      change(e.target.value === a ? b : a, e.target.value)
                    }
                  >
                    {models.map((m) => (
                      <option key={m}>{m}</option>
                    ))}
                  </select>
                </label>
              </div>
            )}
            <p>
              A: {pointLabel(report.operating_points?.[a])} · B:{" "}
              {pointLabel(report.operating_points?.[b])}
            </p>
            {!pair && <p>This pair was not captured.</p>}
            {pair?.reason && <p>{pair.reason}</p>}
          </>
        )}
      </section>
      {pair && models.length >= 2 && (
        <>
          <section>
            <h2>Paired metric differences</h2>
            <p>
              Δ = {b} − {a}. Metric direction is independent of statistical
              uncertainty.
            </p>
            {Object.keys(pair.deltas ?? {}).length ? (
              <div className="table-scroll">
                <table>
                  <caption className="sr">
                    Paired population estimates at captured points
                  </caption>
                  <thead>
                    <tr>
                      {[
                        "Metric",
                        "Difference",
                        "Direction",
                        "Interval",
                        "Two-sided p",
                        "Support",
                      ].map((s) => (
                        <th scope="col" key={s}>
                          {s}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(pair.deltas ?? {}).map(([name, d]) => (
                      <tr key={name}>
                        <th scope="row">{name.replaceAll("_", " ")}</th>
                        <td>
                          {fmt(d.value)}
                          {d.reason && <small>{d.reason}</small>}
                        </td>
                        <td>
                          {d.direction === "higher"
                            ? "Higher is better"
                            : d.direction === "lower"
                              ? "Lower is better"
                              : "No preferred direction"}
                        </td>
                        <td>
                          {d.interval
                            ? `${fmt(d.interval.level * 100)}% [${fmt(d.interval.lower)}, ${fmt(d.interval.upper)}]`
                            : "Not captured"}
                          {d.uncertainty_reason && (
                            <small>{d.uncertainty_reason}</small>
                          )}
                          {d.valid_draws != null && (
                            <small>
                              {" "}
                              {fmt(d.valid_draws)} of {fmt(d.requested_draws)}{" "}
                              valid draws
                            </small>
                          )}
                        </td>
                        <td>{pFormat(d.p_value)}</td>
                        <td>{fmt(d.support)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p>Paired estimates not captured.</p>
            )}
          </section>
          {report.metadata?.task !== "regression" && (
            <section>
              <h2>Disagreement matrix</h2>
              <Disagreement pair={pair} cell={cell} onCell={pick} />
              <h3>McNemar’s test</h3>
              {pair.mcnemar ? (
                <>
                  <p>
                    {pair.mcnemar.method.replaceAll("_", " ")} ·{" "}
                    {fmt(pair.mcnemar.discordant)} discordant rows · p ={" "}
                    {pFormat(pair.mcnemar.p_value)}
                  </p>
                  <p>{pair.mcnemar.note}</p>
                </>
              ) : (
                <p>McNemar result not captured.</p>
              )}
            </section>
          )}
          <Diagnostics
            pair={pair}
            redacted={redacted}
            isRegression={report.metadata?.task === "regression"}
          />
        </>
      )}
      {models.length >= 2 && (
        <RegressionSlices
          report={report}
          a={a}
          b={b}
          onInspect={onSliceInspect}
        />
      )}
    </div>
  );
}
