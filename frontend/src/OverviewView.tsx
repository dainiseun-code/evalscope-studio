import { useMemo, useState } from "react";
import {
  ConfusionMatrix,
  MulticlassConfusionMatrix,
  type MulticlassCell,
} from "./ConfusionMatrix";
import { Leaderboard } from "./Leaderboard";
import { PopulationChart, fmt } from "./PopulationChart";
import {
  modelNames,
  type Confusion,
  type Estimate,
  type Overview,
  type Point,
  type Quadrant,
  type SweepPoint,
} from "./api/contracts";

export function pointLabel(p?: Point) {
  if (!p) return "Captured operating point (details unavailable)";
  if (p.method === "continuous") return "Continuous regression · prediction − truth";
  if (p.method === "multiclass_argmax")
    return "Argmax (lowest class index tie-break)";
  if (p.method === "multiclass_hard") return "Supplied hard class labels";
  const label =
    p.method === "capacity"
      ? `Top ${fmt(p.capacity_rows)} rows${p.cutoff != null ? ` · cutoff ${p.cutoff}` : ""} · ties by ${p.tie_rule?.replaceAll("_", " ") ?? "recorded policy"}`
      : p.method === "hard_label"
        ? "Supplied hard labels"
        : p.threshold != null
          ? `Score ≥ ${p.threshold}`
          : "All-negative decision";
  return `${label} · ${(p.provenance ?? "captured").replaceAll("_", " ")}${p.solver ? ` · ${p.solver.replaceAll("_", " ")}` : ""}`;
}
function PreviewMetrics({
  counts,
  point,
}: {
  counts: SweepPoint;
  point?: Point;
}) {
  const estimate = (v: number | null | undefined) =>
    v == null ? "not captured" : fmt(v);
  return (
    <p>
      Population preview: precision {estimate(counts.precision)} · recall{" "}
      {estimate(counts.recall)} · F1 {estimate(counts.f1)} ·{" "}
      {point?.objective ?? "cost"} per row {estimate(counts.mean_value)}.
    </p>
  );
}
export function ModelPoint({
  model,
  counts,
  point,
  grid = [],
  onCell,
  inspectAlerts,
  selected,
  live,
}: {
  model: string;
  counts: Confusion;
  point?: Point;
  grid?: SweepPoint[];
  onCell?: (cell: Quadrant | null) => void;
  inspectAlerts?: () => void;
  selected?: Quadrant | null;
  live?: boolean;
}) {
  const [index, setIndex] = useState<number | null>(null);
  const preview = index == null ? undefined : grid[index];
  const costSeries = useMemo(
    () => [
      {
        name: model,
        points: grid.map(
          (p) => [p.threshold, p.mean_value ?? null] as [number, number | null],
        ),
      },
    ],
    [model, grid],
  );
  const closest = grid.reduce(
    (best, p, i) =>
      Math.abs(p.threshold - (point?.threshold ?? 0.5)) <
      Math.abs(grid[best].threshold - (point?.threshold ?? 0.5))
        ? i
        : best,
    0,
  );
  return (
    <div className="model-point">
      <h3>{model}</h3>
      <p className="point-policy">Captured: {pointLabel(point)}</p>
      {inspectAlerts && point && point.method !== "hard_label" && (
        <div className="finding-actions">
          <button disabled={!!preview} onClick={inspectAlerts}>
            Inspect alerts
          </button>
          <span className="detail">
            {preview
              ? "Return to the captured decision to inspect its alerts."
              : `Rows that ${model} flags at this operating point.`}
          </span>
        </div>
      )}
      {live ? null : grid.length > 0 ? (
        <div className="point-control">
          <label>
            Population grid preview
            <select
              aria-label={`${model} population grid preview`}
              value={preview ? index! : ""}
              onChange={(e) =>
                setIndex(e.target.value === "" ? null : Number(e.target.value))
              }
            >
              <option value="">Use captured decision</option>
              {grid.map((p, i) => (
                <option key={i} value={i}>
                  Score ≥ {p.threshold}
                </option>
              ))}
            </select>
          </label>
          <input
            type="range"
            aria-label={`${model} preview threshold`}
            aria-valuetext={
              preview
                ? `Score at least ${preview.threshold}`
                : `Captured decision; nearest grid threshold ${grid[closest].threshold}`
            }
            min={grid[0].threshold}
            max={grid[grid.length - 1].threshold}
            step={grid.length > 1 ? grid[1].threshold - grid[0].threshold : 1}
            value={(preview ?? grid[closest]).threshold}
            onChange={(e) => {
              const value = Number(e.target.value);
              setIndex(
                grid.reduce(
                  (best, p, i) =>
                    Math.abs(p.threshold - value) <
                    Math.abs(grid[best].threshold - value)
                      ? i
                      : best,
                  0,
                ),
              );
            }}
          />
        </div>
      ) : (
        <p className="point-note">
          {point?.method === "hard_label"
            ? "Hard predictions only — probability required for a threshold preview."
            : "No population sweep captured."}
        </p>
      )}
      {preview && (
        <div className="preview-note" role="status">
          <p>
            Preview at ≥ {preview.threshold}. Leaderboard estimates and
            intervals stay at the captured point.
          </p>
          <PreviewMetrics counts={preview} point={point} />
          <p>Row filters remain tied to the captured operating point.</p>
        </div>
      )}
      <ConfusionMatrix
        key={preview?.threshold ?? "captured"}
        model={model}
        counts={preview ?? counts}
        showModel={false}
        selected={preview ? undefined : selected}
        onSelect={preview ? undefined : onCell}
      />
      {grid.length > 0 && (
        <PopulationChart
          title={`${point?.objective === "payoff" ? "Payoff" : "Cost"} across thresholds`}
          kind="line"
          xLabel="Score threshold"
          yLabel={`${point?.objective === "payoff" ? "Payoff" : "Cost"} per row`}
          series={costSeries}
        />
      )}
    </div>
  );
}
export function OverviewView({
  report,
  onCell,
  onMulticlassCell,
  selected,
  selectedMulticlass,
  live,
  activeModel,
  onInspectAlerts,
}: {
  report: Overview;
  onCell?: (model: string, cell: Quadrant | null) => void;
  onMulticlassCell?: (model: string, cell: MulticlassCell | null) => void;
  selected?: Record<string, Quadrant>;
  selectedMulticlass?: Record<string, MulticlassCell>;
  live?: boolean;
  activeModel?: string;
  onInspectAlerts?: (model: string) => void;
}) {
  const names = modelNames(report),
    task = report.metadata?.task,
    isRegression = task === "regression",
    isMulticlass = task === "multiclass",
    selectedModel = activeModel && names.includes(activeModel) ? activeModel : names[0],
    parity = selectedModel ? report.parity?.[selectedModel] : undefined,
    qq = selectedModel ? report.residual_qq?.[selectedModel] : undefined,
    curves = names.flatMap((name) =>
      report.curves?.[name] ? [[name, report.curves[name]] as const] : [],
    );
  if (isMulticlass) {
    const perClassRows = selectedModel
      ? (report.per_class?.[selectedModel] ?? [])
      : [];
    const formatCellMetric = (m?: Estimate) =>
      m?.value == null ? (m?.reason ?? "Unavailable") : fmt(m.value);
    return (
      <div className="view-stack">
        <Leaderboard report={report} />
        <section>
          <h2>Confusion matrices</h2>
          <p>
            Population counts by actual class label (rows) and predicted class
            (columns). Click any cell to inspect matching rows.
          </p>
          <div className="models">
            {names.map((m) => {
              const mc = report.multiclass_confusions?.[m];
              return (
                <div className="model-point" key={m}>
                  <h3>{m}</h3>
                  <p className="point-policy">
                    Captured: {pointLabel(report.operating_points?.[m])}
                  </p>
                  {mc ? (
                    <MulticlassConfusionMatrix
                      model={m}
                      showModel={false}
                      confusion={mc}
                      selected={
                        selectedMulticlass
                          ? (selectedMulticlass[m] ?? null)
                          : undefined
                      }
                      onSelect={(c) => onMulticlassCell?.(m, c)}
                    />
                  ) : (
                    <p>No multiclass confusion matrix captured.</p>
                  )}
                </div>
              );
            })}
          </div>
        </section>
        {perClassRows.length > 0 && (
          <section>
            <h2>
              Per-class OvR metrics{selectedModel ? ` · ${selectedModel}` : ""}
            </h2>
            <div className="table-scroll">
              <table>
                <caption className="sr">
                  One-vs-rest metrics per declared class label
                </caption>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>True support</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>ROC AUC</th>
                    <th>Average precision</th>
                  </tr>
                </thead>
                <tbody>
                  {perClassRows.map((pc) => (
                    <tr key={String(pc.label)}>
                      <th scope="row">{String(pc.label)}</th>
                      <td>
                        {fmt(pc.support)}
                        {pc.weighted_support != null
                          ? ` (w = ${fmt(pc.weighted_support)})`
                          : ""}
                      </td>
                      <td>{formatCellMetric(pc.metrics.precision)}</td>
                      <td>{formatCellMetric(pc.metrics.recall)}</td>
                      <td>{formatCellMetric(pc.metrics.f1)}</td>
                      <td>{formatCellMetric(pc.metrics.roc_auc)}</td>
                      <td>{formatCellMetric(pc.metrics.average_precision)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    );
  }
  if (isRegression) {
    const lo = parity?.min_val ?? 0,
      hi = parity?.max_val ?? 1,
      qqObs = qq?.observed ?? [],
      qqTheo = qq?.theoretical ?? [],
      qqLo = qqTheo[0] ?? -3,
      qqHi = qqTheo[qqTheo.length - 1] ?? 3;
    return (
      <div className="view-stack">
        <Leaderboard report={report} />
        <section>
          <h2>Parity &amp; residual diagnostics{selectedModel ? ` · ${selectedModel}` : ""}</h2>
          <p>
            Residual = prediction − truth.
            {report.metadata?.weight_col
              ? ` Weighted by ${report.metadata.weight_col}.`
              : ""}
          </p>
          <div className="chart-pair">
            {parity?.points?.length ? (
              <PopulationChart
                title="Parity plot (prediction vs truth)"
                kind="scatter"
                xLabel="Observed truth"
                yLabel="Predicted value"
                series={[
                  { name: selectedModel ?? "Model", points: parity.points },
                  { name: "y = x", points: [[lo, lo], [hi, hi]] },
                ]}
              />
            ) : parity?.bins?.length ? (
              <p>
                Row-level parity scatter omitted (redacted). Binned population
                counts captured across [{fmt(lo)}, {fmt(hi)}].
              </p>
            ) : (
              <p>No parity summary captured.</p>
            )}
            {qqTheo.length && qqObs.length ? (
              <PopulationChart
                title="Residual Q–Q plot"
                kind="line"
                xLabel="Theoretical normal quantile"
                yLabel="Standardized residual quantile"
                series={[
                  {
                    name: "Observed quantiles",
                    points: qqTheo.map((t, i) => [t, qqObs[i]]),
                  },
                  {
                    name: "Normal reference",
                    points: [
                      [qqLo, qqLo],
                      [qqHi, qqHi],
                    ],
                  },
                ]}
              />
            ) : (
              <p>No residual Q–Q summary captured.</p>
            )}
          </div>
        </section>
      </div>
    );
  }
  return (
    <div className="view-stack">
      <Leaderboard report={report} />
      <section>
        <h2>Confusion matrix</h2>
        <p>Population counts by actual label and model prediction.</p>
        <div className="models">
          {names.length ? (
            names.map((model) => (
              <ModelPoint
                key={model}
                model={model}
                inspectAlerts={
                  model === activeModel && onInspectAlerts
                    ? () => onInspectAlerts(model)
                    : undefined
                }
                live={live}
                selected={selected ? (selected[model] ?? null) : undefined}
                onCell={(c) => onCell?.(model, c)}
                counts={report.confusions?.[model] ?? {}}
                grid={report.sweeps?.[model]}
                point={report.operating_points?.[model]}
              />
            ))
          ) : (
            <p>No confusion counts are available in this report.</p>
          )}
        </div>
      </section>
      <section>
        <h2>Discrimination</h2>
        <p>
          Population curves across score boundaries, independent of the preview
          threshold.
        </p>
        {curves
          .filter(([, c]) => c.reason)
          .map(([m, c]) => (
            <p key={m}>
              {m}: {c.reason}
            </p>
          ))}
        <div className="chart-pair">
          <PopulationChart
            title="ROC curve"
            kind="line"
            unitAxes
            xLabel="False positive rate"
            yLabel="True positive rate"
            series={curves
              .filter(([, c]) => c.roc?.length)
              .map(([name, c]) => ({ name, points: c.roc! }))}
          />
          <PopulationChart
            title="Precision–recall curve"
            kind="line"
            unitAxes
            xLabel="Recall"
            yLabel="Precision"
            series={curves
              .filter(([, c]) => c.pr?.length)
              .map(([name, c]) => ({ name, points: c.pr! }))}
          />
        </div>
      </section>
    </div>
  );
}
