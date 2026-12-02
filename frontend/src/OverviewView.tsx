import { useMemo, useState } from "react";
import { ConfusionMatrix } from "./ConfusionMatrix";
import { Leaderboard } from "./Leaderboard";
import { PopulationChart, fmt } from "./PopulationChart";
import {
  modelNames,
  type Confusion,
  type Overview,
  type Point,
  type Quadrant,
  type SweepPoint,
} from "./api/contracts";

export function pointLabel(p?: Point) {
  if (!p) return "Captured operating point (details unavailable)";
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
  selected,
  live,
  activeModel,
  onInspectAlerts,
}: {
  report: Overview;
  onCell?: (model: string, cell: Quadrant | null) => void;
  selected?: Record<string, Quadrant>;
  live?: boolean;
  activeModel?: string;
  onInspectAlerts?: (model: string) => void;
}) {
  const names = modelNames(report),
    curves = names.flatMap((name) =>
      report.curves?.[name] ? [[name, report.curves[name]] as const] : [],
    );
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
