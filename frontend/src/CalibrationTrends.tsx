import { useState } from "react";
import type { Calibration, Overview, TrendPeriod } from "./api/contracts";
import { pointLabel } from "./OverviewView";
import { modelNames } from "./api/contracts";
import { CalibrationBiasRanking } from "./SliceCards";
import { PopulationChart, fmt } from "./PopulationChart";

function Reliability({
  data,
  threshold,
}: {
  data?: Calibration;
  threshold?: number | null;
}) {
  if (!data || data.reason)
    return <p>{data?.reason ?? "Calibration was not captured."}</p>;
  const bins = data.bins ?? [],
    hist = data.histogram;
  const range = (left: number, right: number, last: boolean) =>
    `[${fmt(left)}, ${fmt(right)}${last ? "]" : ")"}`;
  const labels = bins.map((b, i) =>
    range(b.left, b.right, i === bins.length - 1),
  );
  return (
    <>
      <p>
        Expected calibration error <strong>{fmt(data.ece)}</strong> · Maximum
        calibration error <strong>{fmt(data.mce)}</strong>
      </p>
      <div className="reliability-plots">
        <PopulationChart
          title="Reliability"
          xLabel="Mean score"
          yLabel="Observed positive rate"
          unitAxes
          kind="line"
          series={[
            {
              name: "Population bins",
              points: bins.flatMap((b) =>
                b.mean_score == null || b.observed_rate == null
                  ? []
                  : [[b.mean_score, b.observed_rate]],
              ),
            },
            {
              name: "Perfect calibration reference",
              points: [
                [0, 0],
                [1, 1],
              ],
            },
          ]}
        />
        <PopulationChart
          title="Bin support"
          kind="bar"
          xLabel="Score interval"
          yLabel="Rows"
          xLabels={labels}
          series={[
            { name: "Population", points: bins.map((b, i) => [i, b.count]) },
          ]}
        />
      </div>
      <details>
        <summary>Reliability bins with support</summary>
        <div className="table-scroll">
          <table>
            <caption className="sr">Population calibration bins</caption>
            <thead>
              <tr>
                <th>Score interval</th>
                <th>Rows</th>
                <th>Mean score</th>
                <th>Observed rate</th>
              </tr>
            </thead>
            <tbody>
              {bins.map((b, i) => (
                <tr key={i}>
                  <th scope="row">{labels[i]}</th>
                  <td>{fmt(b.count)}</td>
                  <td>{fmt(b.mean_score)}</td>
                  <td>{fmt(b.observed_rate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <h3>Brier decomposition</h3>
      <p>
        Exact uses distinct forecast values. Binned uses the mean forecast in
        each bin.
      </p>
      <div className="table-scroll">
        <table>
          <caption className="sr">
            Exact and binned population Brier decomposition
          </caption>
          <thead>
            <tr>
              <th>Forecast</th>
              {["Reliability", "Resolution", "Uncertainty", "Brier"].map(
                (s) => (
                  <th key={s}>{s}</th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {(["exact", "binned"] as const).map((method) => (
              <tr key={method}>
                <th scope="row">{method}</th>
                {["reliability", "resolution", "uncertainty", "brier"].map(
                  (key) => (
                    <td key={key}>{fmt(data[method]?.[key])}</td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {hist ? (
        <PopulationChart
          title="Score distribution"
          kind="bar"
          yLabel="Rows"
          xLabel="Score interval"
          xLabels={hist.edges
            .slice(0, -1)
            .map(
              (x, i) =>
                range(x, hist.edges[i + 1], i === hist.edges.length - 2) +
                (threshold != null &&
                threshold >= x &&
                (threshold < hist.edges[i + 1] ||
                  (i === hist.edges.length - 2 &&
                    threshold === hist.edges[i + 1]))
                  ? ` · cutoff ${threshold}`
                  : ""),
            )}
          series={[
            {
              name: "Actual positive",
              points: hist.positive.map((n, i) => [i, n]),
            },
            {
              name: "Actual negative",
              points: hist.negative.map((n, i) => [i, n]),
            },
          ]}
        />
      ) : (
        <p>Score distribution unavailable.</p>
      )}
    </>
  );
}
const binaryMetrics = [
  "f1",
  "prevalence",
  "mean_score",
  "roc_auc",
  "average_precision",
] as const satisfies readonly (keyof TrendPeriod)[];
const regressionMetrics = [
  "mae",
  "rmse",
  "bias",
] as const satisfies readonly (keyof TrendPeriod)[];
const multiclassMetrics = [
  "accuracy",
  "macro_f1",
  "mean_score",
  "roc_auc",
  "average_precision",
] as const satisfies readonly (keyof TrendPeriod)[];
export function CalibrationTrends({
  report,
  controlled,
  biases,
}: {
  report: Overview;
  controlled?: { model: string; strategy: "uniform" | "quantile" };
  biases?: import("./api/liveTypes").Routes["calibration"]["biases"];
}) {
  const names = modelNames(report);
  const task = report.metadata?.task;
  const isRegression = task === "regression";
  const isMulticlass = task === "multiclass";
  const metrics = isRegression
    ? regressionMetrics
    : isMulticlass
      ? multiclassMetrics
      : binaryMetrics;
  const [selection, setSelection] = useState(names[0] ?? "");
  const [localStrategy, setStrategy] = useState<"uniform" | "quantile">(
    "uniform",
  );
  const [mcTarget, setMcTarget] = useState<string>("__confidence__");
  const strategy = controlled?.strategy ?? localStrategy;
  const model =
    controlled?.model ?? (names.includes(selection) ? selection : names[0]);
  const mcCal = model ? report.multiclass_calibration?.[model] : undefined;
  const data = isMulticlass
    ? mcTarget === "__confidence__"
      ? (mcCal?.confidence ?? report.calibration?.[model]?.[strategy])
      : mcCal?.ovr?.[mcTarget]
    : report.calibration?.[model]?.[strategy];
  const trend = report.trends?.[model],
    periods = trend?.periods ?? [];
  return (
    <div className="view-stack">
      {!isRegression && (
        <>
          <section>
            <h2>Calibration &amp; trends</h2>
            <div className="flex flex-wrap items-end gap-4">
              {!controlled && (
                <>
                  <label>
                    Model
                    <select
                      aria-label="Model"
                      value={model ?? ""}
                      onChange={(e) => setSelection(e.target.value)}
                    >
                      {names.map((n) => (
                        <option key={n}>{n}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Bin strategy
                    <select
                      aria-label="Bin strategy"
                      value={strategy}
                      onChange={(e) =>
                        setStrategy(e.target.value as typeof strategy)
                      }
                    >
                      <option value="uniform">Uniform width</option>
                      <option value="quantile">Quantiles</option>
                    </select>
                  </label>
                </>
              )}
              {isMulticlass && mcCal && (
                <label>
                  Reliability target
                  <select
                    aria-label="Reliability target"
                    value={mcTarget}
                    onChange={(e) => setMcTarget(e.target.value)}
                  >
                    <option value="__confidence__">
                      Confidence (max probability)
                    </option>
                    {(report.metadata?.class_labels ?? []).map((lbl) => (
                      <option key={String(lbl)} value={String(lbl)}>
                        Class OvR: {String(lbl)}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
            <p>
              Population aggregates · Captured:{" "}
              {pointLabel(report.operating_points?.[model])}
            </p>
            <Reliability
              data={data ?? undefined}
              threshold={report.operating_points?.[model]?.threshold}
            />
          </section>
          <CalibrationBiasRanking report={report} model={model} biases={biases} />
        </>
      )}
      <section>
        <h2>{isRegression ? "Residual trends" : "Time trends"}</h2>
        {!periods.length ? (
          <p>{trend?.reason ?? "No time periods captured."}</p>
        ) : (
          <>
            <p>
              UTC calendar {trend?.period} · {fmt(trend?.invalid_times ?? 0)}{" "}
              rows without a valid timestamp excluded. Undefined estimates are
              shown as —.
            </p>
            <PopulationChart
              title="Performance over time"
              kind="line"
              xLabel="Period start (UTC)"
              yLabel="Metric value"
              xLabels={periods.map((p) => p.start)}
              series={metrics.map((k) => ({
                name: k.replaceAll("_", " "),
                points: periods.map((p, i) => [i, p[k] ?? null]),
              }))}
            />
            <div className="table-scroll">
              <table>
                <caption className="sr">
                  Time periods at the captured operating point
                </caption>
                <thead>
                  <tr>
                    <th>UTC period start</th>
                    <th>Rows</th>
                    {metrics.map((k) => (
                      <th key={k}>{k.replaceAll("_", " ")}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {periods.map((p) => (
                    <tr key={p.start}>
                      <th scope="row">{p.start}</th>
                      <td>{fmt(p.count)}</td>
                      {metrics.map((k) => (
                        <td key={k}>{fmt(p[k])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
