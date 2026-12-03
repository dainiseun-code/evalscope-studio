import { useState } from "react";
import {
  modelNames,
  type Overview,
  type Point,
  type Quadrant,
  type ScalarLabel,
} from "./api/contracts";
import type {
  Chip,
  Costs,
  LiveActions,
  RequestBody,
  View,
} from "./api/liveTypes";
import {
  binaryLenses,
  lensNames,
  multiclassLenses,
  regressionLenses,
  type SliceInspection,
  type SliceLens,
} from "./api/slices";
import type { MulticlassCell } from "./ConfusionMatrix";
import { ChipBar, ErrorExplorer } from "./ErrorExplorer";
import { ThresholdControls } from "./ThresholdControls";
import { OverviewView } from "./OverviewView";
import { ComparisonView } from "./ComparisonView";
import { CalibrationTrends } from "./CalibrationTrends";
import { SliceCards } from "./SliceCards";
import { replaceChip, useQuery, saveFile } from "./store/live";
import { alertsChip } from "./api/decisions";
const titles: Record<View, string> = {
  overview: "Overview & operating point",
  calibration: "Calibration & trends",
  comparison: "Model comparison",
  slices: "Weak-slice discovery",
};
function Wait({ error }: { error?: string }) {
  return error ? (
    <p role="alert">{error}</p>
  ) : (
    <p role="status">Updating population analysis…</p>
  );
}
function ReportExport({
  api,
  context,
  initial,
}: {
  api: LiveActions;
  context: RequestBody;
  initial: Overview;
}) {
  const [format, setFormat] = useState("html"),
    [cap, setCap] = useState(initial.config?.max_sample_rows ?? 200),
    [redacted, setRedacted] = useState(initial.config?.no_samples ?? false),
    [busy, setBusy] = useState(false),
    [msg, setMsg] = useState("");
  return (
    <details className="report-export">
      <summary>Export report</summary>
      <div className="controls">
        <label>
          Report format
          <select value={format} onChange={(e) => setFormat(e.target.value)}>
            <option value="html">Offline HTML</option>
            <option value="json">JSON</option>
            <option value="markdown">Markdown</option>
          </select>
        </label>
        <label>
          Sample row cap
          <input
            type="number"
            min="0"
            value={cap}
            disabled={redacted}
            onChange={(e) => setCap(Number(e.target.value))}
          />
        </label>
        <label>
          <input
            type="checkbox"
            checked={redacted}
            onChange={(e) => setRedacted(e.target.checked)}
          />{" "}
          Omit sample records
        </label>
        <button
          disabled={busy || cap < 0 || !Number.isInteger(cap)}
          onClick={async () => {
            setBusy(true);
            try {
              await saveFile(api, "export/snapshot", {
                ...context,
                format,
                max_sample_rows: cap,
                no_samples: redacted,
              });
              setMsg("Report downloaded.");
            } catch (e) {
              setMsg(String(e));
            } finally {
              setBusy(false);
            }
          }}
        >
          {busy ? "Exporting…" : "Download report"}
        </button>
      </div>
      {msg && <p role="status">{msg}</p>}
    </details>
  );
}
export function LiveWorkspace({
  initial,
  api,
  reload,
  openSetup,
}: {
  initial: Overview;
  api: LiveActions;
  reload: () => void;
  openSetup: () => void;
}) {
  const names = modelNames(initial),
    cfg = initial.config,
    meta = initial.metadata ?? {},
    isRegression = meta.task === "regression",
    isMulticlass = meta.task === "multiclass",
    classLabels = meta.class_labels ?? [],
    taskLenses = isRegression
      ? regressionLenses
      : isMulticlass
        ? multiclassLenses
        : binaryLenses;
  const [view, setView] = useState<View>("overview");
  const [model, setModel] = useState(cfg?.active_model ?? names[0]),
    [pair, setPair] = useState<[string, string]>(
      cfg?.default_pair ?? [names[0], names[1]],
    );
  const [points, setPoints] = useState(initial.operating_points ?? {}),
    [costs, setCosts] = useState<Costs>(
      cfg?.costs ?? { tp: 0, fp: 1, fn: 1, tn: 0 },
    );
  const [changed, setChanged] = useState(false),
    [retuned, setRetuned] = useState(false),
    [chips, setChips] = useState<Chip[]>([]);
  const [lens, setLens] = useState<SliceLens>(
      isRegression && (!cfg?.slice_lens || cfg.slice_lens === "overall_error")
        ? "abs_error"
        : (cfg?.slice_lens ?? "overall_error"),
    ),
    [targetClass, setTargetClass] = useState<ScalarLabel | null>(
      cfg?.target_class ?? classLabels[0] ?? null,
    ),
    [min, setMin] = useState(cfg?.min_slice_support ?? 50),
    [depth, setDepth] = useState(cfg?.max_slice_depth ?? 3);
  const [strategy, setStrategy] = useState<"uniform" | "quantile">("uniform"),
    [bins, setBins] = useState(cfg?.calibration_bins ?? 10),
    [period, setPeriod] = useState("auto");
  const [sortState, setSortState] = useState<RequestBody>({});
  const [inference, setInference] = useState({
    min_verification_groups: cfg?.min_verification_groups ?? 30,
    inference_rounds: cfg?.inference_rounds ?? 1999,
    interval_level: cfg?.interval_level ?? 0.95,
    fdr: cfg?.fdr ?? 0.05,
    seed: cfg?.seed ?? 42,
  });
  const activeModel =
    lens === "model_b_regression" && view === "slices" ? pair[1] : model;
  const context = {
    dataset_version: api.version,
    model: activeModel,
    ...(names.length > 1 ? { a: pair[0], b: pair[1] } : {}),
    points,
    costs,
    lens,
    ...(isMulticlass && lens === "class_error" && targetClass != null
      ? { target_class: targetClass }
      : {}),
    min_slice_support: min,
    max_slice_depth: depth,
    retuned,
    ...inference,
  };
  const update = (id: string, chip?: Chip) =>
    setChips((cs) => replaceChip(cs, id, chip));
  const clearDependent = () =>
    setChips((cs) =>
      cs.filter(
        (c) => c.filter.kind === "feature" || c.filter.kind === "search",
      ),
    );
  const apply = (p: Record<string, Point>, c: Costs) => {
    setPoints(p);
    setCosts(c);
    setChanged(true);
    setRetuned(true);
    clearDependent();
  };
  const choosePair = (a: string, b: string) => {
    setPair([a, b]);
    setChips((cs) =>
      cs.filter(
        (c) => c.filter.kind !== "slice" && c.filter.kind !== "disagreement",
      ),
    );
  };
  const chooseModel = (m: string) => {
    setModel(m);
    update("slice");
  };
  const inspect = (s: SliceInspection | null) => {
    if (!s) {
      update("slice");
      return;
    }
    update("slice", {
      id: "slice",
      label: `${s.scope === "all" ? "All matches" : "Verification"}: ${s.label}`,
      filter: {
        kind: "slice",
        predicate: s.predicate,
        population: s.scope,
        lens: s.lens,
        seed: s.seed,
        ...(s.target_class != null ? { target_class: s.target_class } : {}),
      },
    });
  };
  const confusions = Object.fromEntries(
    chips.flatMap((c) =>
      c.filter.kind === "confusion" ? [[c.filter.model, c.filter.cell]] : [],
    ),
  );
  const mcConfusions: Record<string, MulticlassCell> = Object.fromEntries(
    chips.flatMap((c) =>
      c.filter.kind === "multiclass_confusion"
        ? [
            [
              c.filter.model,
              {
                trueClass: c.filter.true_class,
                predictedClass: c.filter.predicted_class,
              },
            ],
          ]
        : [],
    ),
  );
  const dc = chips.find((c) => c.filter.kind === "disagreement")?.filter;
  const selectCell = (m: string, cell: Quadrant | null) => {
    if (cell) setModel(m);
    const id = `confusion:${m}`;
    update(
      id,
      cell
        ? {
            id,
            label: `${m}: ${cell}`,
            filter: { kind: "confusion", model: m, cell },
          }
        : undefined,
    );
  };
  const selectMcCell = (m: string, cell: MulticlassCell | null) => {
    if (cell) setModel(m);
    const id = `multiclass_confusion:${m}`;
    update(
      id,
      cell
        ? {
            id,
            label: `${m}: true ${String(cell.trueClass)} → pred ${String(cell.predictedClass)}`,
            filter: {
              kind: "multiclass_confusion",
              model: m,
              true_class: cell.trueClass,
              predicted_class: cell.predictedClass,
            },
          }
        : undefined,
    );
  };
  const ov = useQuery(
    api,
    "overview",
    view === "overview" && changed ? context : null,
  );
  const ca = useQuery(
    api,
    "calibration",
    view === "calibration" ? { ...context, strategy, bins, period } : null,
  );
  const co = useQuery(
    api,
    "compare",
    view === "comparison" && names.length > 1 ? context : null,
  );
  const sl = useQuery(api, "slices", view === "slices" ? context : null);
  const base: Overview = {
    metadata: meta,
    config: cfg,
    operating_points: points,
  };
  const activeOverview = changed ? ov.data : initial;
  return (
    <>
      <div className="dataset-heading">
        <div>
          <h1>{meta.display_name ?? "Evaluation overview"}</h1>
          <p>
            {meta.row_count?.toLocaleString()} population rows · {names.length}{" "}
            models
          </p>
        </div>
        <button onClick={reload}>Reload dataset state</button>
        <button onClick={openSetup}>Replace dataset</button>
      </div>
      <ReportExport
        api={api}
        initial={initial}
        context={{
          ...context,
          filters: chips.map((c) => c.filter),
          active_view: view,
          strategy,
          bins,
          period,
          ...sortState,
        }}
      />
      <ChipBar
        chips={chips}
        remove={(id) => update(id)}
        clear={() => setChips([])}
      />
      <nav className="view-nav" aria-label="Evaluation views">
        {(Object.entries(titles) as [View, string][]).map(([k, title]) => (
          <button key={k} aria-pressed={k === view} onClick={() => setView(k)}>
            {k === "calibration" && isRegression ? "Residual trends" : title}
          </button>
        ))}
        <a href="#error-explorer">Error explorer</a>
      </nav>
      <div className="controls">
        <label>
          Active model
          <select value={model} onChange={(e) => chooseModel(e.target.value)}>
            {names.map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        {(view === "comparison" ||
          (view === "slices" && lens === "model_b_regression")) &&
          names.length > 1 && (
            <>
              <label>
                Model A
                <select
                  aria-label="Model A"
                  value={pair[0]}
                  onChange={(e) =>
                    choosePair(
                      e.target.value,
                      e.target.value === pair[1] ? pair[0] : pair[1],
                    )
                  }
                >
                  {names.map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
              <label>
                Model B
                <select
                  aria-label="Model B"
                  value={pair[1]}
                  onChange={(e) =>
                    choosePair(
                      e.target.value === pair[0] ? pair[1] : pair[0],
                      e.target.value,
                    )
                  }
                >
                  {names.map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
              <button onClick={() => choosePair(pair[1], pair[0])}>
                Swap A and B
              </button>
            </>
          )}
      </div>
      {view === "overview" && (
        <>
          {!isRegression && !isMulticlass && (
            <ThresholdControls
              api={api}
              initial={initial}
              points={points}
              context={context}
              costs={costs}
              apply={apply}
              model={model}
            />
          )}
          {activeOverview ? (
            <OverviewView
              report={activeOverview}
              activeModel={model}
              onInspectAlerts={(name) => {
                const chip = alertsChip(name);
                setChips((cs) => [
                  ...cs.filter(
                    (c) => c.id !== chip.id && c.id !== `confusion:${name}`,
                  ),
                  chip,
                ]);
                document.getElementById("error-explorer")?.focus();
              }}
              onCell={selectCell}
              onMulticlassCell={selectMcCell}
              selected={confusions}
              selectedMulticlass={mcConfusions}
              live
            />
          ) : (
            <Wait error={ov.error} />
          )}
        </>
      )}
      {view === "calibration" && (
        <>
          <div className="controls">
            <label>
              Bin strategy
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value as typeof strategy)}
              >
                <option value="uniform">Uniform width</option>
                <option value="quantile">Quantiles</option>
              </select>
            </label>
            <label>
              Number of bins
              <input
                type="number"
                min={1}
                max={100}
                value={bins}
                onChange={(e) =>
                  setBins(Math.max(1, Math.min(100, Number(e.target.value))))
                }
              />
            </label>
            <label>
              Time period
              <select
                value={period}
                onChange={(e) => setPeriod(e.target.value)}
              >
                {["auto", "day", "week", "month"].map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
          </div>
          {ca.data ? (
            <CalibrationTrends
              report={{
                ...base,
                calibration: { [model]: { [strategy]: ca.data.calibration } },
                multiclass_calibration: ca.data.multiclass_calibration
                  ? { [model]: ca.data.multiclass_calibration }
                  : undefined,
                trends: { [model]: ca.data.trends },
              }}
              controlled={{ model, strategy }}
              biases={ca.data.biases}
            />
          ) : (
            <Wait error={ca.error} />
          )}
        </>
      )}
      {view === "comparison" &&
        (co.data || names.length < 2 ? (
          <ComparisonView
            key={JSON.stringify(
              chips.find((c) => c.id === "slice")?.filter ?? null,
            )}
            report={{
              ...base,
              comparisons: co.data ? [co.data.comparison] : [],
              slice_runs: co.data?.regression ? [co.data.regression] : [],
            }}
            controlledPair={pair}
            controlledCell={dc?.kind === "disagreement" ? dc.quadrant : null}
            onSliceInspect={inspect}
            onCohortChange={(c) => {
              if (!c) {
                update("pair");
                return;
              }
              setModel(c.quadrant === "only_a_right" ? c.model_b : c.model_a);
              if (c.quadrant === "only_a_right") setLens("model_b_regression");
              update("pair", {
                id: "pair",
                label: `${pair.join(" → ")}: ${c.quadrant.replaceAll("_", " ")}`,
                filter: {
                  kind: "disagreement",
                  a: c.model_a,
                  b: c.model_b,
                  quadrant: c.quadrant,
                },
              });
            }}
          />
        ) : (
          <Wait error={co.error} />
        ))}
      {view === "slices" && (
        <section className="view-stack">
          <div>
            <h2>Weak-slice discovery</h2>
            <div className="controls">
              <label>
                Slice lens
                <select
                  value={lens}
                  onChange={(e) => {
                    setLens(e.target.value as SliceLens);
                    update("slice");
                    setRetuned(true);
                  }}
                >
                  {taskLenses.map((k) => (
                    <option
                      key={k}
                      value={k}
                      disabled={k === "model_b_regression" && names.length < 2}
                    >
                      {lensNames[k]}
                    </option>
                  ))}
                </select>
              </label>
              {isMulticlass && lens === "class_error" && classLabels.length > 0 && (
                <label>
                  Target class
                  <select
                    aria-label="Target class"
                    value={String(targetClass ?? classLabels[0])}
                    onChange={(e) => {
                      const chosen = classLabels.find(
                        (lbl) => String(lbl) === e.target.value,
                      );
                      setTargetClass(chosen ?? classLabels[0]);
                      update("slice");
                      setRetuned(true);
                    }}
                  >
                    {classLabels.map((lbl) => (
                      <option key={String(lbl)} value={String(lbl)}>
                        {String(lbl)}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label>
                Minimum eligible support
                <input
                  type="number"
                  min={1}
                  value={min}
                  onChange={(e) => {
                    setMin(Math.max(1, Number(e.target.value)));
                    setRetuned(true);
                    update("slice");
                  }}
                />
              </label>
              <label>
                Maximum depth
                <select
                  value={depth}
                  onChange={(e) => {
                    setDepth(Number(e.target.value));
                    setRetuned(true);
                    update("slice");
                  }}
                >
                  <option>2</option>
                  <option>3</option>
                </select>
              </label>
            </div>
            <details>
              <summary>Verification settings</summary>
              <div className="controls">
                {(Object.keys(inference) as (keyof typeof inference)[]).map(
                  (k) => (
                    <label key={k}>
                      {k.replaceAll("_", " ")}
                      <input
                        type="number"
                        value={inference[k]}
                        step={["interval_level", "fdr"].includes(k) ? 0.01 : 1}
                        onChange={(e) => {
                          const v = e.target.valueAsNumber;
                          if (
                            !Number.isFinite(v) ||
                            (["interval_level", "fdr"].includes(k)
                              ? v <= 0 || v >= 1
                              : !Number.isInteger(v) ||
                                v < (k === "seed" ? 0 : 1) ||
                                v > (k === "seed" ? 4294967295 : 10000))
                          )
                            return;
                          setInference({ ...inference, [k]: v });
                          setRetuned(true);
                          setChanged(true);
                          update("slice");
                        }}
                      />
                    </label>
                  ),
                )}
              </div>
            </details>
            {retuned && (
              <p>
                Run settings were changed interactively. Verification status
                follows the server’s provenance checks.
              </p>
            )}
            {sl.data ? (
              <SliceCards
                key={JSON.stringify(
                  chips.find((c) => c.id === "slice")?.filter ?? null,
                )}
                run={sl.data.run}
                onInspect={inspect}
              />
            ) : (
              <Wait error={sl.error} />
            )}
          </div>
        </section>
      )}
      <div id="error-explorer" tabIndex={-1}>
        <ErrorExplorer
          api={api}
          metadata={meta}
          context={context}
          chips={chips}
          onChip={(c) => update(c.id, c)}
          onQuery={setSortState}
        />
      </div>
    </>
  );
}
