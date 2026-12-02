import { useEffect, useRef, useState } from "react";
import type { Overview, Point } from "./api/contracts";
import { modelNames } from "./api/contracts";
import type { Costs, LiveActions, RequestBody } from "./api/liveTypes";
import { pointLabel } from "./OverviewView";
const methods = [
  ["max_f1", "Maximum F1"],
  ["youden", "Youden’s J"],
  ["min_cost", "Minimum cost"],
  ["max_payoff", "Maximum payoff"],
  ["precision_floor", "Precision floor"],
  ["recall_floor", "Recall floor"],
  ["top_k", "Top-K capacity"],
];
export function manualPoint(
  model: string,
  threshold: number,
  costs: Costs,
  objective: "payoff" | "cost" = "cost",
): Point {
  return {
    model,
    method: "threshold",
    decision_rule: ">=",
    threshold,
    costs,
    provenance: "user_selected",
    objective,
  };
}
export function ThresholdControls({
  api,
  initial,
  points,
  context,
  model,
  costs,
  apply,
}: {
  api: LiveActions;
  initial: Overview;
  points: Record<string, Point>;
  context: RequestBody;
  model: string;
  costs: Costs;
  apply: (p: Record<string, Point>, c: Costs) => void;
}) {
  const [locked, setLocked] = useState(false),
    [method, setMethod] = useState("max_f1"),
    [floor, setFloor] = useState(0.8),
    [capacity, setCapacity] = useState(10);
  const [draft, setDraft] = useState(costs),
    [msg, setMsg] = useState(""),
    [busy, setBusy] = useState(false);
  const job = useRef<AbortController | null>(null);
  const [valueMode, setValueMode] = useState<"cost" | "payoff">(
    points[model]?.objective ?? "cost",
  );
  const queryKey = JSON.stringify([context, method, floor, capacity, draft]);
  useEffect(() => {
    setMsg("");
    setBusy(false);
    return () => job.current?.abort();
  }, [queryKey]);
  const probabilities = modelNames(initial).filter(
    (n) => points[n]?.method !== "hard_label",
  );
  function changeThreshold(name: string, t: number) {
    const next = { ...points };
    for (const n of locked ? probabilities : [name])
      next[n] = manualPoint(n, t, costs, points[n]?.objective);
    apply(next, costs);
  }
  async function solve() {
    job.current?.abort();
    const ctrl = new AbortController();
    job.current = ctrl;
    setBusy(true);
    setMsg("");
    try {
      const res = await api.post(
        "threshold/solve",
        {
          ...context,
          model,
          method,
          costs: draft,
          ...(method.endsWith("_floor") ? { floor } : {}),
          ...(method === "top_k" ? { capacity_percent: capacity } : {}),
        },
        ctrl.signal,
      );
      if (ctrl.signal.aborted) return;
      if (!res.point) {
        setMsg(res.reason ?? "No feasible operating point.");
        return;
      }
      const next = Object.fromEntries(
        Object.entries(points).map(([m, p]) => [m, { ...p, costs: draft }]),
      );
      next[model] = { ...res.point, costs: draft };
      if (
        locked &&
        res.point.method === "threshold" &&
        res.point.threshold != null
      )
        for (const n of probabilities)
          if (n !== model)
            next[n] = {
              ...manualPoint(
                n,
                res.point.threshold,
                draft,
                res.point.objective,
              ),
              costs: draft,
            };
      apply(next, draft);
    } catch (e) {
      if (!ctrl.signal.aborted) setMsg(String(e));
    } finally {
      if (!ctrl.signal.aborted) setBusy(false);
    }
  }
  return (
    <section className="op-controls">
      <h2>Operating points</h2>
      <p>
        Live decisions are evaluated on the full dataset. Solvers search exact
        score boundaries, not a preview grid.
      </p>
      {probabilities.length > 1 && (
        <label>
          <input
            type="checkbox"
            checked={locked}
            onChange={(e) => setLocked(e.target.checked)}
          />{" "}
          Lock scalar threshold changes across probability models
        </label>
      )}
      {modelNames(initial).map((name) => (
        <div className="threshold-row" key={name}>
          <strong>{name}</strong>
          {probabilities.includes(name) ? (
            <>
              <input
                aria-label={`${name} live threshold`}
                type="range"
                min={0}
                max={1}
                step={0.001}
                value={points[name]?.threshold ?? 0.5}
                aria-valuetext={pointLabel(points[name])}
                onChange={(e) => changeThreshold(name, Number(e.target.value))}
              />
              <input
                type="number"
                aria-label={`${name} exact scalar threshold`}
                min={0}
                max={1}
                step="any"
                value={points[name]?.threshold ?? ""}
                onChange={(e) => {
                  const v = e.target.valueAsNumber;
                  if (Number.isFinite(v) && v >= 0 && v <= 1)
                    changeThreshold(name, v);
                }}
              />
            </>
          ) : null}
          <span>{pointLabel(points[name])}</span>
        </div>
      ))}
      <details>
        <summary>Decision costs, payoffs &amp; exact solvers</summary>
        <div className="controls">
          <label>
            Value interpretation
            <select
              value={valueMode}
              onChange={(e) => setValueMode(e.target.value as typeof valueMode)}
            >
              <option value="cost">Cost · lower is better</option>
              <option value="payoff">Payoff · higher is better</option>
            </select>
          </label>
          {(["tp", "fp", "fn", "tn"] as const).map((k) => (
            <label key={k}>
              {k.toUpperCase()} value
              <input
                type="number"
                step="any"
                value={draft[k]}
                onChange={(e) =>
                  setDraft({ ...draft, [k]: e.target.valueAsNumber || 0 })
                }
              />
            </label>
          ))}
          <button
            onClick={() =>
              apply(
                Object.fromEntries(
                  Object.entries(points).map(([n, p]) => [
                    n,
                    { ...p, costs: draft, objective: valueMode },
                  ]),
                ),
                draft,
              )
            }
          >
            Apply values
          </button>
        </div>
        <div className="controls">
          <label>
            Solver for {model}
            <select value={method} onChange={(e) => setMethod(e.target.value)}>
              {methods.map(([v, title]) => (
                <option key={v} value={v}>
                  {title}
                </option>
              ))}
            </select>
          </label>
          {method.endsWith("_floor") && (
            <label>
              Minimum {method.split("_")[0]}
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                value={floor}
                onChange={(e) => setFloor(Number(e.target.value))}
              />
            </label>
          )}
          {method === "top_k" && (
            <label>
              Capacity (%)
              <input
                type="number"
                min={0}
                max={100}
                step="any"
                value={capacity}
                onChange={(e) => setCapacity(Number(e.target.value))}
              />
            </label>
          )}
          <button
            disabled={
              busy ||
              !probabilities.includes(model) ||
              floor < 0 ||
              floor > 1 ||
              capacity < 0 ||
              capacity > 100
            }
            onClick={solve}
          >
            {busy ? "Solving…" : "Solve on full dataset"}
          </button>
        </div>
        {!probabilities.includes(model) && (
          <p>Hard predictions have no score threshold to optimize.</p>
        )}
        {msg && <p role="status">{msg}</p>}
      </details>
    </section>
  );
}
