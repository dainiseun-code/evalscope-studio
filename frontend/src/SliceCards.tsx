import { useState } from "react";
import type { Estimate, Overview, StudioDataSource } from "./api/contracts";
import { modelNames } from "./api/contracts";
import {
  lensNames,
  type SliceRun,
  type SliceResult,
  type SliceInspection,
  type InspectCallback,
} from "./api/slices";
import { fmt } from "./PopulationChart";
import { pointLabel } from "./OverviewView";

const txt = (s: string) => s.replaceAll("_", " ");
const signed = (n: number | null | undefined) =>
  n == null ? "—" : `${n > 0 ? "+" : ""}${fmt(n)}`;
const percent = (n: number | null | undefined) =>
  n == null ? "—" : `${fmt(100 * n)}%`;
const pv = (n: number | null | undefined) =>
  n != null && n > 0 && n < 0.0001 ? "< 0.0001" : fmt(n);
const settings = [
  "min_slice_support",
  "max_slice_depth",
  "min_verification_groups",
  "max_candidates",
  "scan_bins",
  "category_limit",
  "inference_rounds",
  "interval_level",
  "fdr",
];
function EstimateText({ data }: { data?: Estimate | null }) {
  const ci = data?.interval;
  return (
    <>
      {fmt(data?.value)}
      {ci && (
        <small>
          {fmt(ci.level * 100)}% CI [{fmt(ci.lower)}, {fmt(ci.upper)}]
          {ci.method ? ` · ${txt(ci.method)}` : ""}
        </small>
      )}
      {(data?.reason || data?.uncertainty_reason) && (
        <small>{data.reason ?? data.uncertainty_reason}</small>
      )}
    </>
  );
}
function LiftComparison({ r }: { r: SliceResult }) {
  const ci = r.lift?.interval;
  const range = Math.max(
    ...[r.discovery_lift, r.lift?.value, ci?.lower, ci?.upper].map((x) =>
      Math.abs(x ?? 0),
    ),
    0.000001,
  );
  const pos = (n: number) => 50 + (48 * n) / range;
  return (
    <div className="lift-plot">
      {(
        [
          ["Discovery", r.discovery_lift],
          ["Verification", r.lift?.value],
        ] as const
      ).map(([label, value]) => (
        <div className="lift-row" key={label}>
          <span>{label} lift</span>
          <svg
            viewBox="0 0 100 12"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <line
              x1="50"
              x2="50"
              y1="0"
              y2="12"
              stroke="currentColor"
              strokeWidth=".6"
            />
            {value != null && (
              <rect
                x={Math.min(50, pos(value))}
                width={Math.abs(pos(value) - 50)}
                y="3"
                height="6"
                fill={label === "Discovery" ? "#778596" : "#195798"}
              />
            )}
            {label === "Verification" && ci && (
              <path
                d={`M ${pos(ci.lower)} 2 v 8 M ${pos(ci.lower)} 6 H ${pos(ci.upper)} M ${pos(ci.upper)} 2 v 8`}
                fill="none"
                stroke="currentColor"
                strokeWidth="1"
              />
            )}
          </svg>
          <strong>{signed(value)}</strong>
        </div>
      ))}
    </div>
  );
}
function Finding({
  r,
  run,
  inspect,
}: {
  r: SliceResult;
  run: SliceRun;
  inspect: (r: SliceResult, scope: SliceInspection["scope"]) => void;
}) {
  return (
    <article className="finding">
      <header className="finding-heading">
        <h4>{r.label}</h4>
        <span>
          {r.status === "verified"
            ? "Verified"
            : r.status === "exploratory"
              ? "Exploratory"
              : "Unavailable"}
        </span>
      </header>
      <p>
        Discovery: {fmt(r.discovery_support)}
        {r.weighted_discovery_support != null
          ? ` (w = ${fmt(r.weighted_discovery_support)})`
          : ""}{" "}
        of {fmt(run.discovery_eligible)} eligible rows · Verification:{" "}
        {fmt(r.verification_support)}
        {r.weighted_support != null ? ` (w = ${fmt(r.weighted_support)})` : ""}{" "}
        of {fmt(run.verification_eligible)} eligible rows (
        {percent(r.verification_fraction)}).
      </p>
      <LiftComparison r={r} />
      <div className="table-scroll">
        <table>
          <caption className="sr">Verification estimates for {r.label}</caption>
          <thead>
            <tr>
              <th>Eligible baseline</th>
              <th>Slice mean / rate</th>
              <th>Lift over baseline</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <EstimateText data={r.baseline} />
              </td>
              <td>
                <EstimateText data={r.slice_estimate} />
              </td>
              <td>
                <EstimateText data={r.lift} />
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        One-sided p: {pv(r.p_value)} · Adjusted q: {pv(r.q_value)} · Family:{" "}
        {fmt(run.family_size)} candidates
      </p>
      {!!r.reasons?.length && (
        <ul>
          {r.reasons.map((s, i) => (
            <li key={i}>{txt(s)}</li>
          ))}
        </ul>
      )}
      <details>
        <summary>Predicate &amp; verification method</summary>
        <p>
          Sources: {r.sources?.map(txt).join(", ") || "not recorded"} · Method:{" "}
          {txt(r.method ?? "not recorded")} · Valid draws: {fmt(r.valid_draws)}
        </p>
        <p>
          Discovery mean: {fmt(r.discovery_mean)} · Verification complement:{" "}
          {fmt(r.complement_support)} eligible rows · Effective groups (slice /
          complement): {fmt(r.effective_slice_groups)} /{" "}
          {fmt(r.effective_complement_groups)}
        </p>
        {r.predicate_redacted || !r.predicate ? (
          <p>The predicate was redacted in this snapshot.</p>
        ) : (
          <pre>{JSON.stringify(r.predicate, null, 2)}</pre>
        )}
      </details>
      <div className="finding-actions">
        <button
          disabled={r.predicate_redacted || !r.predicate}
          onClick={() => inspect(r, "verification")}
        >
          Inspect verification members
        </button>
        <button
          disabled={r.predicate_redacted || !r.predicate}
          onClick={() => inspect(r, "all")}
        >
          Inspect all matching rows
        </button>
      </div>
    </article>
  );
}
export function SliceCards({
  run,
  onInspect,
}: {
  run: SliceRun;
  onInspect?: InspectCallback;
}) {
  const [selection, setSelection] = useState<SliceInspection | null>(null);
  const [showOther, setShowOther] = useState(false);
  const verified = run.results.filter((r) => r.status === "verified"),
    other = run.results.filter((r) => r.status !== "verified");
  const inspect = (r: SliceResult, scope: SliceInspection["scope"]) => {
    if (!r.predicate || r.predicate_redacted) return;
    const s = {
      seed: run.seed,
      partition_id: run.partition_id,
      model: run.model,
      lens: run.lens,
      pair: run.pair,
      target_class: run.target_class,
      scope,
      predicate: r.predicate,
      label: r.label,
    };
    setSelection(s);
    onInspect?.(s);
  };
  return (
    <>
      <p>
        Frozen family: {fmt(run.family_size)} candidates · {lensNames[run.lens]}{" "}
        · {run.pair ? `${run.pair[0]} → ${run.pair[1]}` : run.model}
      </p>
      <p>
        {run.lens === "fnr"
          ? "Eligible denominator: observed positives in each partition."
          : run.lens === "fpr"
            ? "Eligible denominator: observed negatives in each partition."
            : run.lens === "class_error"
              ? `Eligible denominator: rows with true class ${String(run.target_class ?? "selected")} in each partition.`
              : run.lens === "model_b_regression"
                ? "Eligible denominator: all rows in each partition. A regression means A was correct and B was wrong."
                : "Eligible denominator: all rows in each partition."}
      </p>
      <details>
        <summary>Partition &amp; search settings</summary>
        <p>
          Partition {run.partition_id} · Seed {run.seed}
        </p>
        <div className="table-scroll">
          <table>
            <caption className="sr">Slice search partition</caption>
            <thead>
              <tr>
                <th>Partition</th>
                <th>Total rows</th>
                <th>Eligible rows</th>
                <th>Groups</th>
                <th>Prevalence</th>
              </tr>
            </thead>
            <tbody>
              {(["discovery", "verification"] as const).map((k) => (
                <tr key={k}>
                  <th scope="row">{k}</th>
                  <td>{fmt(run[`${k}_rows`])}</td>
                  <td>{fmt(run[`${k}_eligible`])}</td>
                  <td>{fmt(run[`${k}_groups`])}</td>
                  <td>{percent(run[`${k}_prevalence`])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {settings
          .filter((k) => run.settings?.[k] != null)
          .map((k) => (
            <p key={k}>
              {txt(k)}: {String(run.settings![k])}
            </p>
          ))}
        {Object.entries(run.operating_points ?? {}).map(([name, p]) => (
          <p key={name}>
            {name}: {pointLabel(p)}
          </p>
        ))}
      </details>
      {run.reason && <p>{txt(run.reason)}</p>}
      {run.notes?.map((s, i) => (
        <p key={i}>{s}</p>
      ))}
      {selection && (
        <div className="selected-filter">
          <p role="status">
            Selected filter: {selection.label} ·{" "}
            {selection.scope === "verification"
              ? "Eligible verification members"
              : "All matching rows"}{" "}
            · {lensNames[selection.lens]} · {selection.model}
          </p>
          <button
            onClick={() => {
              setSelection(null);
              onInspect?.(null);
            }}
          >
            Clear filter
          </button>
        </div>
      )}
      <h3>Verified weak slices ({verified.length})</h3>
      {verified.length ? (
        verified.map((r, i) => (
          <Finding key={i} r={r} run={run} inspect={inspect} />
        ))
      ) : (
        <p>No verified slices in this captured run.</p>
      )}
      <details
        className="exploratory"
        onToggle={(e) => setShowOther(e.currentTarget.open)}
      >
        <summary>Exploratory / unconfirmed ({other.length})</summary>
        {showOther &&
          (other.length ? (
            other.map((r, i) => (
              <Finding key={i} r={r} run={run} inspect={inspect} />
            ))
          ) : (
            <p>No unconfirmed candidates.</p>
          ))}
      </details>
    </>
  );
}
export function RegressionSlices({
  report,
  a,
  b,
  onInspect,
}: {
  report: Overview;
  a: string;
  b: string;
  onInspect?: InspectCallback;
}) {
  const runs =
    report.slice_runs?.filter(
      (r) =>
        r.lens === "model_b_regression" && r.pair?.[0] === a && r.pair[1] === b,
    ) ?? [];
  return (
    <section>
      <h2>
        Regression slices for {b} relative to {a}
      </h2>
      {runs.length ? (
        runs.map((run, i) => (
          <SliceCards
            key={JSON.stringify([a, b, run.partition_id, i])}
            run={run}
            onInspect={onInspect}
          />
        ))
      ) : (
        <p>
          No regression slice run was captured for this ordered pair. Reversing
          a pair does not reverse its slice rules.
        </p>
      )}
    </section>
  );
}
export function WeakSliceDiscovery({
  report,
  mode,
  onInspect,
}: {
  report: Overview;
  mode: StudioDataSource["mode"];
  onInspect?: InspectCallback;
}) {
  const models = modelNames(report),
    runs = report.slice_runs ?? [];
  const [model, setModel] = useState(
    runs.find((r) => models.includes(r.model))?.model ?? models[0] ?? "",
  );
  const [index, setIndex] = useState(0),
    available = runs.filter((r) => r.model === model),
    run = available[index];
  return (
    <div className="view-stack">
      <section>
        <h2>Weak-slice discovery</h2>
        <p>
          Rules are proposed on Discovery data and checked against a separate
          Verification population.
        </p>
        <div className="pair-controls">
          <label>
            Model
            <select
              aria-label="Slice model"
              value={model}
              onChange={(e) => {
                setModel(e.target.value);
                setIndex(0);
                onInspect?.(null);
              }}
            >
              {models.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          <label>
            Captured lens
            <select
              aria-label="Captured lens"
              disabled={!available.length}
              value={available.length ? index : ""}
              onChange={(e) => {
                setIndex(Number(e.target.value));
                onInspect?.(null);
              }}
            >
              {!available.length && <option value="">No captured runs</option>}
              {available.map((r, i) => (
                <option key={i} value={i}>
                  {lensNames[r.lens]}
                  {r.pair ? ` · ${r.pair[0]} → ${r.pair[1]}` : ""} · run {i + 1}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p>
          {mode === "Snapshot"
            ? "Offline snapshot: only captured searches are available. New searches require Live studio."
            : "Captured searches at their saved operating points."}
        </p>
      </section>
      <section>
        {run ? (
          <SliceCards
            key={JSON.stringify([model, index, run.partition_id])}
            run={run}
            onInspect={onInspect}
          />
        ) : (
          <p>No slice run was captured for this model.</p>
        )}
      </section>
    </div>
  );
}

export function CalibrationBiasRanking({
  report,
  model,
  biases,
}: {
  report: Overview;
  model: string;
  biases?: (SliceResult & { model: string; lens: SliceRun["lens"] })[];
}) {
  const saved = (report.slice_runs ?? [])
    .filter((run) => run.model === model)
    .flatMap((run) =>
      run.results
        .filter((r) => r.status === "verified" && r.calibration_bias != null)
        .map((r) => ({ run, r })),
    );
  const ranked = (
    biases
      ? biases
          .filter(
            (r) =>
              r.model === model &&
              r.status === "verified" &&
              r.calibration_bias != null,
          )
          .map((r) => ({ run: { lens: r.lens, pair: null }, r }))
      : saved
  ).sort(
    (a, b) => Math.abs(b.r.calibration_bias!) - Math.abs(a.r.calibration_bias!),
  );
  return (
    <section>
      <h2>Verification calibration bias</h2>
      <p>
        Mean score minus observed positive rate for verified slice members,
        ranked by absolute bias. Positive means overprediction.
      </p>
      {ranked.length ? (
        <div className="table-scroll">
          <table>
            <caption className="sr">
              Signed verification bias for {model}
            </caption>
            <thead>
              <tr>
                <th>Rule</th>
                <th>Lens</th>
                <th>Verification members</th>
                <th>Signed bias</th>
              </tr>
            </thead>
            <tbody>
              {ranked.map(({ r, run }, i) => (
                <tr key={i}>
                  <th scope="row">{r.label}</th>
                  <td>
                    {lensNames[run.lens]}
                    {run.pair && ` · ${run.pair.join(" → ")}`}
                  </td>
                  <td>{fmt(r.verification_support)}</td>
                  <td>{signed(r.calibration_bias)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p>No signed bias was captured for a verified slice of this model.</p>
      )}
    </section>
  );
}
