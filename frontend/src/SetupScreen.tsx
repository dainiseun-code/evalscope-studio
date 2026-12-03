import { useRef, useState } from "react";
import { parseDisplayJSON } from "./api/displayJson";

type Role = "truth" | "prediction" | "id" | "time";
type Json = null | boolean | string | number | Json[] | { [key: string]: Json };
interface Inspection {
  display_name: string;
  columns: string[];
  dtypes: Record<string, string>;
  sample_rows: number;
  preview: Record<string, Json>[];
  suggestions: { column: string; role: Role; reason: string }[];
  warnings: string[];
  upload_handle: string | null;
}
interface Model {
  name: string;
  column: string;
  columns: string;
  kind: string;
  path: string;
}
const blankModel = (): Model => ({
  name: "",
  column: "",
  columns: "",
  kind: "",
  path: "",
});

function detail(text: string) {
  try {
    const { detail } = JSON.parse(text);
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((item) => item.msg).join("; ");
  } catch {
    /* Plain-text server response. */
  }
  return text;
}

function positiveLabel(value: string) {
  if (!value.trim()) return undefined;
  try {
    const parsed: unknown = JSON.parse(value);
    if (["boolean", "number", "string"].includes(typeof parsed)) return parsed;
  } catch {
    /* Unquoted text is a string label. */
  }
  return value;
}

function parseClassLabels(raw: string) {
  return raw
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => positiveLabel(part) ?? part);
}

export function SetupScreen({
  onLoaded,
  token,
}: {
  onLoaded: () => void;
  token: string;
}) {
  const [path, setPath] = useState("");
  const [info, setInfo] = useState<Inspection | null>(null);
  const [source, setSource] = useState<
    { path: string } | { upload_handle: string } | null
  >(null);
  const [truth, setTruth] = useState("");
  const [task, setTask] = useState<"binary" | "regression" | "multiclass">(
    "binary",
  );
  const [id, setId] = useState("");
  const [group, setGroup] = useState("");
  const [time, setTime] = useState("");
  const [weight, setWeight] = useState("");
  const [exclude, setExclude] = useState<string[]>([]);
  const [pos, setPos] = useState("");
  const [classLabelsText, setClassLabelsText] = useState("");
  const [joined, setJoined] = useState(false);
  const [models, setModels] = useState<Model[]>([blankModel()]);
  const [busy, setBusy] = useState("");
  const lock = useRef(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  async function run(message: string, action: () => Promise<void>) {
    if (lock.current) return;
    lock.current = true;
    setError("");
    setBusy(message);
    try {
      await action();
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "The request failed. Please retry.",
      );
    } finally {
      lock.current = false;
      setBusy("");
    }
  }
  async function post(
    endpoint: "inspect" | "load",
    body: FormData | Record<string, unknown>,
  ) {
    const headers = new Headers({ "X-EvalScope-Token": token });
    if (!(body instanceof FormData))
      headers.set("Content-Type", "application/json");
    const response = await fetch(`/api/dataset/${endpoint}`, {
      method: "POST",
      headers,
      credentials: "same-origin",
      redirect: "error",
      body: body instanceof FormData ? body : JSON.stringify(body),
    });
    if (!response.ok) {
      throw new Error(
        detail(await response.text()) || `Request failed (${response.status}).`,
      );
    }
    return response;
  }
  function inspect(file?: File) {
    void run("Inspecting the first 100 rows…", async () => {
      const body = file ? new FormData() : { path: path.trim() };
      if (file && body instanceof FormData) body.append("file", file);
      const result = parseDisplayJSON<Inspection>(
        await (await post("inspect", body)).text(),
      );
      if (file && !result.upload_handle)
        throw new Error(
          "The upload has no inspection handle. Choose the file again.",
        );
      const hints = (role: Role) =>
        result.suggestions.filter((s) => s.role === role).map((s) => s.column);
      const truths = hints("truth");
      const y =
        truths.find((c) => /truth|label|target|outcome|^y$/i.test(c)) ??
        truths[0] ??
        "";
      const predictions = hints("prediction").filter((c) => c !== y);
      setInfo(result);
      setSource(
        file ? { upload_handle: result.upload_handle! } : { path: path.trim() },
      );
      setTruth(y);
      setId(hints("id")[0] ?? "");
      setTime(hints("time")[0] ?? "");
      setGroup("");
      setWeight("");
      setExclude([]);
      setPos("");
      setClassLabelsText("");
      setJoined(false);
      setModels(
        predictions.length
          ? predictions.map((column) => ({
              ...blankModel(),
              column,
              name: column,
            }))
          : [blankModel()],
      );
    });
  }
  function update(index: number, key: keyof Model, value: string) {
    setModels((rows) =>
      rows.map((row, i) => (i === index ? { ...row, [key]: value } : row)),
    );
  }
  function openDemo(preset: string, name: string) {
    void run(`Loading ${name}…`, async () => {
      await post("load", { preset });
      onLoaded();
    });
  }
  function load() {
    void run("Validating the full dataset…", async () => {
      if (!source || !truth) throw new Error("Select a ground truth column.");
      if (joined && !id)
        throw new Error(
          "Select the shared ID column to join prediction files.",
        );
      const names = models.map((m) => m.name.trim());
      if (names.some((n) => !n))
        throw new Error("Complete every model name before loading.");
      if (new Set(names).size !== names.length)
        throw new Error("Give each model a distinct name.");

      if (task === "multiclass") {
        const parsedLabels = parseClassLabels(classLabelsText);
        if (parsedLabels.length < 2)
          throw new Error(
            "Enter at least 2 ordered class labels separated by commas.",
          );
        const mcEntries = models.map((m, i) => {
          const isProb =
            m.kind === "multiclass_prob" ||
            (!m.kind && m.columns.trim().includes(","));
          if (joined && !m.path.trim())
            throw new Error("Provide a prediction file path for every model.");
          if (isProb) {
            const cols = m.columns
              .split(",")
              .map((c) => c.trim())
              .filter(Boolean);
            if (cols.length !== parsedLabels.length)
              throw new Error(
                `Model ${names[i]}: enter ${parsedLabels.length} probability columns matching class_labels order.`,
              );
            return [
              names[i],
              joined ? [m.path.trim(), cols] : cols,
            ] as const;
          }
          if (!m.column.trim())
            throw new Error(
              `Model ${names[i]}: select a predicted class column.`,
            );
          const colSpec = `${m.column.trim()}:hard`;
          return [
            names[i],
            joined ? [m.path.trim(), colSpec] : colSpec,
          ] as const;
        });
        const specs = Object.fromEntries(mcEntries);
        await post("load", {
          ...(joined && "path" in source
            ? { base: source.path, model_files: specs }
            : { ...source, models: specs }),
          task: "multiclass",
          class_labels: parsedLabels,
          y_true: truth,
          id_col: id || undefined,
          group_col: group || undefined,
          time_col: time || undefined,
          weight_col: weight || undefined,
          exclude_cols: exclude,
        });
        onLoaded();
        return;
      }

      if (
        models.some((m) => !m.column.trim() || (joined && !m.path.trim()))
      )
        throw new Error("Complete every model mapping before loading.");
      const specs = Object.fromEntries(
        models.map((m, i) => [
          names[i],
          `${joined ? m.path.trim() + ":" : ""}${m.column}${task === "binary" && m.kind ? ":" + m.kind : ""}`,
        ]),
      );
      await post("load", {
        ...(joined && "path" in source
          ? { base: source.path, model_files: specs }
          : { ...source, models: specs }),
        task: task === "binary" ? undefined : task,
        y_true: truth,
        id_col: id || undefined,
        group_col: group || undefined,
        time_col: time || undefined,
        weight_col: weight || undefined,
        exclude_cols: exclude,
        pos_label: task === "binary" ? positiveLabel(pos) : undefined,
      });
      onLoaded();
    });
  }
  function column(
    label: string,
    value: string,
    change: (s: string) => void,
    role?: Role,
    optional = false,
  ) {
    const reason = info?.suggestions.find(
      (s) => s.column === value && s.role === role,
    )?.reason;
    return (
      <div>
        <label>
          {label}
          <select value={value} onChange={(e) => change(e.target.value)}>
            <option value="">{optional ? "None" : "Choose a column"}</option>
            {info?.columns.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        {reason && <p className="detail">{reason}</p>}
      </div>
    );
  }
  return (
    <>
      <style>{`
      .setup fieldset {min-width:0;padding:0;border:0;margin:0}
      .setup fieldset:disabled {opacity:.65}
      .setup input:not([type=checkbox]) {display:block;box-sizing:border-box;max-width:100%;font:inherit;color:var(--ink);padding:.45rem .6rem;margin:.25rem 0;border:1px solid var(--line);border-radius:.2rem;background:white}
      .setup .drop {padding:1rem;border:1px dashed var(--line);background:var(--wash);margin:.8rem 0}
      .setup .drop.active {outline:2px solid var(--action)}
      .setup .mapping {border-block-start:1px solid var(--line);padding:.9rem 0}
      .setup .primary {background:var(--action);color:white;font-weight:600}
      .setup .primary:hover {filter:brightness(.9)}
      .setup :disabled {cursor:not-allowed}
      .setup [role=alert]:not(:empty) {padding:.75rem;border:1px solid currentColor;margin:1rem 0}
      .setup .choices {display:flex;flex-wrap:wrap;gap:.5rem 1rem}
      .demo-stories {list-style:none;margin:.75rem 0;padding:0}
      .demo-stories li {border-top:1px solid var(--line);display:grid;grid-template-columns:minmax(9rem,11rem) minmax(0,1fr);align-items:baseline;gap:1rem;padding:.65rem 0}
      .demo-stories button,.demo-small {width:fit-content;color:var(--action);padding:.35rem 0;text-decoration:underline;text-underline-offset:.22em;text-align:left}
      .demo-stories button {font-weight:650}
      @media(max-width:35rem){.demo-stories li{display:block}.demo-stories p{margin:.2rem 0 .3rem}}
    `}</style>
      <header>
        <div className="mast">
          <strong>EvalScope</strong>
          <span>Model evaluation studio</span>
          <b>Live · Local session</b>
        </div>
      </header>
      <main className="setup">
        <h1>Open a dataset</h1>
        <p>
          Bring your held-out predictions or explore a demo. Files stay on the
          machine running EvalScope.
        </p>
        <fieldset disabled={!!busy} className="view-stack mt-6">
          <section aria-label="Demo datasets">
            <h2>Try a demo</h2>
            <p>
              Explore synthetic held-out predictions with the columns already
              mapped.
            </p>
            <ul className="demo-stories">
              <li>
                <button
                  onClick={() => openDemo("credit-showdown", "Credit showdown")}
                >
                  Credit showdown
                </button>
                <p>
                  Compare three credit models. Follow “Only A right” to see
                  which customers the newer model misses.
                </p>
              </li>
              <li>
                <button
                  onClick={() =>
                    openDemo("imbalanced-fraud", "Imbalanced fraud")
                  }
                >
                  Imbalanced fraud
                </button>
                <p>
                  Set a 2% review capacity and inspect the flagged transactions,
                  including how ties at the cutoff are handled.
                </p>
              </li>
            </ul>
            <button
              className="demo-small"
              onClick={() => openDemo("six-row", "Six-row example")}
            >
              Six-row example
            </button>
          </section>
          <section aria-label="Dataset source">
            <h2>Inspect a file</h2>
            <p>
              Start with a CSV or Parquet table. You’ll review the columns
              before the full dataset is loaded.
            </p>
            <div
              className={"drop" + (dragging ? " active" : "")}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                if (e.dataTransfer.files.length === 1)
                  inspect(e.dataTransfer.files[0]);
                else setError("Drop one CSV or Parquet file at a time.");
              }}
            >
              <label>
                <strong>Drop a file here or browse</strong>
                <input
                  type="file"
                  accept=".csv,.parquet"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) inspect(file);
                    e.target.value = "";
                  }}
                />
              </label>
            </div>
            <form
              className="pair-controls"
              onSubmit={(e) => {
                e.preventDefault();
                inspect();
              }}
            >
              <label>
                Local file path
                <input
                  value={path}
                  placeholder="/path/to/predictions.csv"
                  onChange={(e) => setPath(e.target.value)}
                  required
                />
              </label>
              <div className="finding-actions">
                <button disabled={!path.trim()}>Inspect path</button>
              </div>
            </form>
          </section>
          {info && (
            <section aria-label="Column mapping">
              <h2>Map columns · {info.display_name}</h2>
              {info.warnings.map((w, i) => (
                <p key={i}>{w}</p>
              ))}
              <details>
                <summary>
                  Sample preview · {info.sample_rows} rows inspected
                </summary>
                <div
                  className="table-scroll"
                  tabIndex={0}
                  role="region"
                  aria-label="Sample preview table"
                >
                  <table>
                    <caption className="sr">
                      First {info.preview.length} inspected rows, not the full
                      population
                    </caption>
                    <thead>
                      <tr>
                        {info.columns.map((c) => (
                          <th scope="col" key={c}>
                            {c}
                            <br />
                            <small>{info.dtypes[c]}</small>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {info.preview.map((row, i) => (
                        <tr key={i}>
                          {info.columns.map((c) => (
                            <td key={c}>
                              {row[c] == null
                                ? "—"
                                : typeof row[c] === "object"
                                  ? JSON.stringify(row[c])
                                  : String(row[c])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
              {info.suggestions.length > 0 && (
                <details>
                  <summary>
                    Column suggestions ({info.suggestions.length})
                  </summary>
                  <ul>
                    {info.suggestions.map((s) => (
                      <li key={`${s.role}:${s.column}`}>
                        <strong>{s.column}</strong> · {s.role}: {s.reason}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              <div className="pair-controls">
                <label>
                  Task
                  <select
                    aria-label="Task"
                    value={task}
                    onChange={(e) =>
                      setTask(
                        e.target.value as "binary" | "regression" | "multiclass",
                      )
                    }
                  >
                    <option value="binary">Binary classification</option>
                    <option value="regression">Regression</option>
                    <option value="multiclass">Multiclass classification</option>
                  </select>
                </label>
                {column("Ground truth", truth, setTruth, "truth")}
                {column("ID", id, setId, "id", !joined)}
                {column("Group", group, setGroup, undefined, true)}
                {column("Time", time, setTime, "time", true)}
                {column("Sample weight", weight, setWeight, undefined, true)}
              </div>
              {task === "binary" && (
                <>
                  <label>
                    Positive label (optional)
                    <input
                      value={pos}
                      onChange={(e) => setPos(e.target.value)}
                      placeholder="Automatic for 0/1 or boolean"
                    />
                  </label>
                  <p className="detail">
                    Enter the positive class for other labels. Use quotes for
                    numeric-looking text, such as "01".
                  </p>
                </>
              )}
              {task === "multiclass" && (
                <>
                  <label>
                    Ordered class labels (comma-separated)
                    <input
                      aria-label="Ordered class labels"
                      value={classLabelsText}
                      onChange={(e) => setClassLabelsText(e.target.value)}
                      placeholder="e.g. low, medium, high"
                    />
                  </label>
                  <p className="detail">
                    Declared order determines tie-breaking and probability column
                    alignment. Use quotes for numeric-looking strings.
                  </p>
                </>
              )}
              <details>
                <summary>Exclude feature columns ({exclude.length})</summary>
                <div className="choices">
                  {info.columns.map((c) => (
                    <label key={c}>
                      <input
                        type="checkbox"
                        checked={exclude.includes(c)}
                        onChange={(e) =>
                          setExclude(
                            e.target.checked
                              ? [...exclude, c]
                              : exclude.filter((x) => x !== c),
                          )
                        }
                      />{" "}
                      {c}
                    </label>
                  ))}
                </div>
              </details>
              <h3>Model predictions</h3>
              {source && "path" in source && (
                <label>
                  <input
                    type="checkbox"
                    checked={joined}
                    onChange={(e) => setJoined(e.target.checked)}
                  />{" "}
                  Join separate local prediction files by ID
                </label>
              )}
              {models.map((m, i) => (
                <div className="mapping pair-controls" key={i}>
                  <label>
                    Model {i + 1} name
                    <input
                      value={m.name}
                      onChange={(e) => update(i, "name", e.target.value)}
                    />
                  </label>
                  {task === "multiclass" ? (
                    <>
                      <label>
                        Prediction kind {i + 1}
                        <select
                          value={m.kind || "multiclass_prob"}
                          onChange={(e) => update(i, "kind", e.target.value)}
                        >
                          <option value="multiclass_prob">
                            Per-class probabilities (in class order)
                          </option>
                          <option value="multiclass_hard">
                            Hard class label column
                          </option>
                        </select>
                      </label>
                      {joined && (
                        <label>
                          Prediction file {i + 1}
                          <input
                            value={m.path}
                            onChange={(e) => update(i, "path", e.target.value)}
                          />
                        </label>
                      )}
                      {(m.kind || "multiclass_prob") === "multiclass_prob" ? (
                        <label>
                          Score columns {i + 1} (comma-separated)
                          <input
                            value={m.columns}
                            onChange={(e) =>
                              update(i, "columns", e.target.value)
                            }
                            placeholder="p_a, p_b, p_c"
                          />
                        </label>
                      ) : joined ? (
                        <label>
                          Prediction column {i + 1}
                          <input
                            value={m.column}
                            onChange={(e) =>
                              update(i, "column", e.target.value)
                            }
                          />
                        </label>
                      ) : (
                        column(
                          `Prediction column ${i + 1}`,
                          m.column,
                          (v) => update(i, "column", v),
                          "prediction",
                        )
                      )}
                    </>
                  ) : (
                    <>
                      {joined ? (
                        <>
                          <label>
                            Prediction file {i + 1}
                            <input
                              value={m.path}
                              onChange={(e) =>
                                update(i, "path", e.target.value)
                              }
                            />
                          </label>
                          <label>
                            Prediction column {i + 1}
                            <input
                              value={m.column}
                              onChange={(e) =>
                                update(i, "column", e.target.value)
                              }
                            />
                          </label>
                        </>
                      ) : (
                        column(
                          `Prediction column ${i + 1}`,
                          m.column,
                          (v) => update(i, "column", v),
                          "prediction",
                        )
                      )}
                      <label>
                        Prediction kind {i + 1}
                        <select
                          value={m.kind}
                          onChange={(e) => update(i, "kind", e.target.value)}
                        >
                          <option value="">Infer from full data</option>
                          <option value="prob">Probability</option>
                          <option value="hard">Hard label</option>
                        </select>
                      </label>
                    </>
                  )}
                  {models.length > 1 && (
                    <div className="finding-actions">
                      <button
                        onClick={() =>
                          setModels(models.filter((_, j) => j !== i))
                        }
                      >
                        Remove model {i + 1}
                      </button>
                    </div>
                  )}
                </div>
              ))}
              <div className="finding-actions">
                <button onClick={() => setModels([...models, blankModel()])}>
                  Add model
                </button>
                <button className="primary" onClick={load}>
                  Load dataset
                </button>
              </div>
            </section>
          )}
        </fieldset>
        <p role="status">{busy}</p>
        <p role="alert">{error}</p>
      </main>
    </>
  );
}
