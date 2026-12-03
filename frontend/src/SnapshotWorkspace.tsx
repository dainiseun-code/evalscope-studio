import { useMemo, useState } from "react";
import {
  modelNames,
  type Overview,
  type Quadrant,
  type ScalarLabel,
} from "./api/contracts";
import {
  isRedacted,
  resolveCohort,
  sampleCsv,
  savedFilters,
  sortedRows,
  toChip,
} from "./api/snapshotCohorts";
import type {
  SavedChip,
  SavedFilter,
  SnapshotState,
} from "./api/snapshotTypes";
import {
  binaryLenses,
  lensNames,
  multiclassLenses,
  regressionLenses,
  type SliceInspection,
  type SliceLens,
} from "./api/slices";
import type { View } from "./api/liveTypes";
import { ChipBar, RowTable } from "./ExplorerParts";
import type { MulticlassCell } from "./ConfusionMatrix";
import { OverviewView } from "./OverviewView";
import { ComparisonView } from "./ComparisonView";
import { CalibrationTrends } from "./CalibrationTrends";
import { SliceCards } from "./SliceCards";
import { fmt } from "./PopulationChart";
import { downloadBlob, copyText } from "./fileActions";
import { alertsChip } from "./api/decisions";

const titles: Record<View | "explorer", string> = {
  overview: "Overview & operating point",
  calibration: "Calibration & trends",
  comparison: "Model comparison",
  slices: "Weak-slice discovery",
  explorer: "Error explorer",
};
const download = (text: string, type: string, name: string) =>
  downloadBlob(new Blob([text], { type }), name);
type Resolve = (filters: SavedFilter[]) => ReturnType<typeof resolveCohort>;
function EmbeddedExplorer({
  report,
  resolve,
  chips,
  add,
  sort,
  desc,
  onSort,
}: {
  report: Overview;
  resolve: Resolve;
  chips: SavedChip[];
  add: (chip: SavedChip) => void;
  sort: string | null;
  desc: boolean;
  onSort: (name: string) => void;
}) {
  const [text, setText] = useState(""),
    [msg, setMsg] = useState(""),
    [lang, setLang] = useState<"polars" | "pandas">("polars"),
    [paging, setPaging] = useState({ key: "", page: 0 });
  const result = useMemo(
    () => resolve(chips.map((c) => c.filter)),
    [resolve, chips],
  );
  const rows = useMemo(
    () =>
      sortedRows(
        result.indices.map((i) => report.sample_rows![i]),
        sort,
        desc,
        /^(?:u?int)\d+/i.test(
          report.metadata?.columns?.find((c) => c.name === sort)?.dtype ?? "",
        ),
      ),
    [result, report, sort, desc],
  );
  const columns = useMemo(
    () => Array.from(new Set(rows.flatMap((r) => Object.keys(r)))),
    [rows],
  );
  const redacted = isRedacted(report),
    code = result.exact?.[lang === "polars" ? "polars_code" : "pandas_code"];
  const pageKey = JSON.stringify([chips, sort, desc]),
    page = paging.key === pageKey ? paging.page : 0,
    size = 20;
  return (
    <section className="view-stack explorer" id="error-explorer" tabIndex={-1}>
      <div>
        <h2>Error explorer</h2>
        <p>
          <strong>
            {result.total != null
              ? `${fmt(result.total)} matching population rows`
              : "Population total unavailable"}
          </strong>
          {result.total != null
            ? " · captured count"
            : " · this combination was not captured"}
          .
        </p>
        {redacted ? (
          <p>
            Sample records were omitted from this redacted snapshot. Population
            summaries remain available.
          </p>
        ) : (
          <>
            <p>
              {result.membershipKnown
                ? `${fmt(rows.length)} sample matches`
                : "Sample membership unavailable"}{" "}
              · {fmt(report.sample_rows?.length ?? 0)} embedded samples in this
              file. Sorting and searching operate on samples only.
            </p>
            <form
              className="controls"
              onSubmit={(e) => {
                e.preventDefault();
                if (text.trim())
                  add({
                    id: "sample-search",
                    filter: { kind: "search", text },
                    label: `Sample search: ${text}`,
                  });
              }}
            >
              <label>
                Search embedded text
                <input
                  type="search"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                />
              </label>
              <button disabled={!text.trim()}>Apply sample search</button>
            </form>
            {rows.length ? (
              <>
                <RowTable
                  rows={rows.slice(page * size, (page + 1) * size)}
                  columns={columns}
                  sort={sort}
                  descending={desc}
                  onSort={onSort}
                  sample
                />
                <div className="controls">
                  <button
                    disabled={!page}
                    onClick={() => setPaging({ key: pageKey, page: page - 1 })}
                  >
                    Previous sample page
                  </button>
                  <span>
                    Page {page + 1} of {Math.ceil(rows.length / size)}
                  </span>
                  <button
                    disabled={(page + 1) * size >= rows.length}
                    onClick={() => setPaging({ key: pageKey, page: page + 1 })}
                  >
                    Next sample page
                  </button>
                  <button
                    onClick={() =>
                      download(
                        sampleCsv(rows, columns),
                        "text/csv;charset=utf-8",
                        "evalscope-sample-matches.csv",
                      )
                    }
                  >
                    Download sample matches (CSV)
                  </button>
                </div>
              </>
            ) : (
              <p>
                {result.total === 0
                  ? "No population rows match these filters."
                  : result.membershipKnown
                    ? "No embedded samples match. This is not evidence of an empty population."
                    : "No sample membership was saved for one or more filters."}
              </p>
            )}
          </>
        )}
        {result.exact?.distributions?.length ? (
          <details>
            <summary>Captured feature distributions</summary>
            {result.exact.distributions.map((d) => (
              <div key={d.column} className="table-scroll">
                <table>
                  <caption>
                    {d.column} · {d.kind}
                  </caption>
                  <thead>
                    <tr>
                      <th>Bin</th>
                      <th>Selected population rows</th>
                      <th>Overall population rows</th>
                    </tr>
                  </thead>
                  <tbody>
                    {d.bins.map((b, i) => (
                      <tr key={i}>
                        <th scope="row">{b.label}</th>
                        <td>{fmt(b.selected)}</td>
                        <td>{fmt(b.overall)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </details>
        ) : (
          <p>Feature distributions were not captured for this cohort.</p>
        )}
        {!redacted &&
          (result.exact?.polars_code || result.exact?.pandas_code) && (
            <details>
              <summary>Captured filter code</summary>
              <div className="controls">
                <label>
                  Code language
                  <select
                    value={lang}
                    onChange={(e) => setLang(e.target.value as typeof lang)}
                  >
                    <option value="polars">Polars</option>
                    <option value="pandas">pandas</option>
                  </select>
                </label>
                <button
                  disabled={!code}
                  onClick={async () =>
                    setMsg(
                      (await copyText(code!))
                        ? "Filter code copied."
                        : "Clipboard unavailable. Select and copy the code below.",
                    )
                  }
                >
                  Copy filter code
                </button>
              </div>
              <pre tabIndex={0}>
                {code ?? "No code captured in this language."}
              </pre>
            </details>
          )}
        {msg && <p role="status">{msg}</p>}
      </div>
    </section>
  );
}
export function SnapshotWorkspace({
  report,
  state,
  markdown,
  resolve,
  reportJSON,
}: {
  report: Overview;
  state: SnapshotState;
  markdown: string;
  resolve: Resolve;
  reportJSON: () => string;
}) {
  const names = modelNames(report),
    task = report.metadata?.task,
    isRegression = task === "regression",
    isMulticlass = task === "multiclass",
    classLabels = report.metadata?.class_labels ?? [],
    taskLenses = isRegression
      ? regressionLenses
      : isMulticlass
        ? multiclassLenses
        : binaryLenses,
    savedPair = state.pair ?? report.config?.default_pair;
  const [view, setView] = useState<View | "explorer">(
    state.active_view && Object.hasOwn(titles, state.active_view)
      ? state.active_view
      : "overview",
  );
  const [model, setModel] = useState(
    state.active_model && names.includes(state.active_model)
      ? state.active_model
      : (report.config?.active_model ?? names[0]),
  );
  const [pair, setPair] = useState<[string, string]>(
    savedPair &&
      savedPair.every((n) => names.includes(n)) &&
      savedPair[0] !== savedPair[1]
      ? savedPair
      : [names[0], names[1]],
  );
  const [lens, setLens] = useState<SliceLens>(
    state.lens ?? report.config?.slice_lens ?? "overall_error",
  );
  const [targetClass, setTargetClass] = useState<ScalarLabel | null>(
    state.target_class ?? report.config?.target_class ?? classLabels[0] ?? null,
  );
  const [strategy, setStrategy] = useState<"uniform" | "quantile">(
    state.calibration_strategy ?? "uniform",
  );
  const [epoch, setEpoch] = useState(0);
  const [chips, setChips] = useState<SavedChip[]>(() =>
      savedFilters(state).map(toChip),
    ),
    [sort, setSort] = useState<string | null>(state.sort_by ?? null),
    [desc, setDesc] = useState(state.descending ?? false),
    [msg, setMsg] = useState("");
  const update = (id: string, chip?: SavedChip) =>
    setChips((cs) => [
      ...cs.filter((c) => c.id !== id),
      ...(chip ? [chip] : []),
    ]);
  const active = useMemo(
    () => ({
      ...report,
      operating_points: {
        ...report.operating_points,
        ...state.operating_points,
      },
    }),
    [report, state],
  );
  const conf = Object.fromEntries(
    chips.flatMap((c) =>
      c.filter.kind === "confusion" ? [[c.filter.model, c.filter.cell]] : [],
    ),
  );
  const mcConf: Record<string, MulticlassCell> = Object.fromEntries(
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
  const chosen = chips.find((c) => c.filter.kind === "disagreement")?.filter;
  const selectConf = (m: string, cell: Quadrant | null) => {
    const id = `confusion:${m}`;
    update(
      id,
      cell
        ? { ...toChip({ kind: "confusion", model: m, cell }, 0), id }
        : undefined,
    );
  };
  const selectMcConf = (m: string, cell: MulticlassCell | null) => {
    const id = `multiclass_confusion:${m}`;
    update(
      id,
      cell
        ? {
            ...toChip(
              {
                kind: "multiclass_confusion",
                model: m,
                true_class: cell.trueClass,
                predicted_class: cell.predictedClass,
              },
              0,
            ),
            id,
          }
        : undefined,
    );
  };
  const choosePair = (a: string, b: string) => {
    setPair([a, b]);
    setChips((cs) =>
      cs.filter(
        (c) => c.filter.kind !== "disagreement" && c.filter.kind !== "slice",
      ),
    );
  };
  const inspect = (s: SliceInspection | null) => {
    setChips((cs) => [
      ...cs.filter((c) => c.filter.kind !== "slice"),
      ...(s
        ? [
            {
              id: "slice",
              label: `${s.scope === "verification" ? "Verification" : "All matching rows"}: ${s.label}`,
              filter: {
                kind: "slice" as const,
                lens: s.lens,
                predicate: s.predicate,
                population: s.scope,
                seed: s.seed,
                ...(s.target_class != null
                  ? { target_class: s.target_class }
                  : {}),
              },
            },
          ]
        : []),
    ]);
  };
  const runs = (report.slice_runs ?? []).filter((r) => r.model === model),
    run = runs.find(
      (r) =>
        r.lens === lens &&
        (r.lens !== "model_b_regression" ||
          (r.pair?.[0] === pair[0] && r.pair?.[1] === pair[1])) &&
        (r.lens !== "class_error" ||
          targetClass == null ||
          r.target_class === targetClass),
    );
  const exactState = () => {
    setEpoch((e) => e + 1);
    setView(state.active_view ?? "overview");
    setModel(state.active_model ?? report.config?.active_model ?? names[0]);
    setPair(savedPair ?? [names[0], names[1]]);
    setLens(state.lens ?? report.config?.slice_lens ?? "overall_error");
    setTargetClass(
      state.target_class ??
        report.config?.target_class ??
        classLabels[0] ??
        null,
    );
    setStrategy(state.calibration_strategy ?? "uniform");
    setChips(savedFilters(state).map(toChip));
    setSort(state.sort_by ?? null);
    setDesc(state.descending ?? false);
  };
  return (
    <>
      <h1>{report.metadata?.display_name ?? "Evaluation overview"}</h1>
      <p>
        {fmt(report.metadata?.row_count)} population rows · {names.length}{" "}
        models · Offline snapshot
      </p>
      <p>
        Captured population analysis. New searches, exact threshold solvers,
        full-row downloads and dataset loading require Live studio.
      </p>
      <div className="controls">
        <button onClick={exactState}>Restore captured state</button>
        <button
          onClick={() =>
            download(reportJSON(), "application/json", "evalscope-report.json")
          }
        >
          Download captured JSON
        </button>
        <button
          disabled={!markdown}
          onClick={() =>
            download(
              markdown,
              "text/markdown;charset=utf-8",
              "evalscope-report.md",
            )
          }
        >
          Download captured Markdown
        </button>
        <button
          disabled={!markdown}
          onClick={async () =>
            setMsg(
              (await copyText(markdown))
                ? "Markdown copied."
                : "Clipboard unavailable. Download the captured Markdown instead.",
            )
          }
        >
          Copy Markdown
        </button>
      </div>
      {msg && <p role="status">{msg}</p>}
      <ChipBar
        chips={chips}
        remove={(id) => update(id)}
        clear={() => setChips([])}
      />
      <nav className="view-nav" aria-label="Evaluation views">
        {(Object.entries(titles) as [View | "explorer", string][]).map(
          ([k, title]) => (
            <button
              key={k}
              aria-pressed={view === k}
              onClick={() => setView(k)}
            >
              {k === "calibration" && isRegression ? "Residual trends" : title}
            </button>
          ),
        )}
      </nav>
      <div className="controls">
        <label>
          Active model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {names.map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        {(view === "comparison" ||
          (view === "slices" && lens === "model_b_regression")) &&
          names.length >= 2 && (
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
        <OverviewView
          key={epoch}
          report={active}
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
          onCell={selectConf}
          onMulticlassCell={selectMcConf}
          selected={conf}
          selectedMulticlass={mcConf}
        />
      )}
      {view === "calibration" && (
        <>
          <div className="controls">
            <label>
              Bin strategy
              <select
                aria-label="Bin strategy"
                value={strategy}
                onChange={(e) => setStrategy(e.target.value as typeof strategy)}
              >
                <option value="uniform">Uniform width</option>
                <option value="quantile">Quantiles</option>
              </select>
            </label>
            <p>
              Captured bin setting:{" "}
              {fmt(state.calibration_bins ?? report.config?.calibration_bins)} ·
              Requested time period: {state.period ?? "auto"}
            </p>
          </div>
          <CalibrationTrends report={active} controlled={{ model, strategy }} />
        </>
      )}
      {view === "comparison" && (
        <ComparisonView
          report={active}
          controlledPair={pair}
          controlledCell={
            chosen?.kind === "disagreement" &&
            chosen.a === pair[0] &&
            chosen.b === pair[1]
              ? chosen.quadrant
              : null
          }
          onSliceInspect={inspect}
          onCohortChange={(c) => {
            setChips((cs) => [
              ...cs.filter((v) => v.filter.kind !== "disagreement"),
              ...(c
                ? [
                    toChip(
                      {
                        kind: "disagreement",
                        a: c.model_a,
                        b: c.model_b,
                        quadrant: c.quadrant,
                      },
                      0,
                    ),
                  ]
                : []),
            ]);
            if (c?.quadrant === "only_a_right") {
              setModel(c.model_b);
              setLens("model_b_regression");
            }
          }}
        />
      )}
      {view === "slices" && (
        <section className="view-stack">
          <div>
            <h2>Weak-slice discovery</h2>
            <div className="controls">
              <label>
                Captured lens
                <select
                  aria-label="Captured lens"
                  value={lens}
                  onChange={(e) => setLens(e.target.value as SliceLens)}
                >
                  {taskLenses.map((k) => (
                    <option
                      key={k}
                      value={k}
                      disabled={!runs.some((r) => r.lens === k)}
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
                      const chosenCls = classLabels.find(
                        (lbl) => String(lbl) === e.target.value,
                      );
                      setTargetClass(chosenCls ?? classLabels[0]);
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
            </div>
            {run ? (
              <SliceCards
                key={JSON.stringify([model, lens, pair])}
                run={run}
                onInspect={inspect}
              />
            ) : (
              <p>
                No search was captured for this model, lens and orientation. New
                searches require Live studio.
              </p>
            )}
          </div>
        </section>
      )}
      <EmbeddedExplorer
        report={report}
        resolve={resolve}
        chips={chips}
        add={(c) => update(c.id, c)}
        sort={sort}
        desc={desc}
        onSort={(n) => {
          setDesc(n === sort ? !desc : false);
          setSort(n);
        }}
      />
    </>
  );
}
