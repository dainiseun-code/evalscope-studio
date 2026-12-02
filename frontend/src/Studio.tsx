import { useEffect, useState, type ReactNode } from "react";
import type { Overview, StudioDataSource } from "./api/contracts";
import { OverviewView } from "./OverviewView";
import { modelNames } from "./api/contracts";
import { CalibrationTrends } from "./CalibrationTrends";
import { ComparisonView } from "./ComparisonView";
import { WeakSliceDiscovery } from "./SliceCards";
import { ProvenanceContext } from "./ProvenanceContext";
import "./style.css";

export function Studio({
  source,
  renderSetup,
  renderWorkspace,
}: {
  source: StudioDataSource;
  renderSetup?: (reload: () => void) => ReactNode;
  renderWorkspace?: (
    report: Overview,
    reload: () => void,
    openSetup: () => void,
  ) => ReactNode;
}) {
  const [replacing, setReplacing] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const reload = () => {
    setReplacing(false);
    setData(undefined);
    setError("");
    setEpoch((v) => v + 1);
  };
  const [data, setData] = useState<Overview | null>();
  const [error, setError] = useState("");
  const [view, setView] = useState<
    "overview" | "calibration" | "comparison" | "slices"
  >("overview");
  useEffect(() => {
    let active = true;
    source
      .load()
      .then((r) => active && setData(r))
      .catch((e) => active && setError(String(e.message ?? e)));
    return () => {
      active = false;
    };
  }, [source, epoch]);
  const models = data ? modelNames(data) : [];
  if (!error && renderSetup && data === null)
    return (
      <>
        <ProvenanceContext />
        {renderSetup(reload)}
      </>
    );
  return (
    <>
      <header hidden={replacing}>
        <div className="mast">
          <strong>EvalScope</strong>
          <span>Model evaluation</span>
          <b>{source.mode === "Live" ? "Live studio" : "Offline snapshot"}</b>
        </div>
        <ProvenanceContext metadata={data?.metadata} />
      </header>
      {replacing && renderSetup && (
        <>
          <ProvenanceContext metadata={data?.metadata} />
          <div className="mast controls">
            <button onClick={() => setReplacing(false)}>
              Return to current evaluation
            </button>
          </div>
          {renderSetup(reload)}
        </>
      )}
      <main hidden={replacing}>
        {error ? (
          <>
            <h1>Report unavailable</h1>
            <p role="alert">{error}</p>
            {source.live && (
              <button onClick={reload}>Reload dataset state</button>
            )}
          </>
        ) : data === undefined ? (
          <p role="status">Reading evaluation…</p>
        ) : data === null ? (
          <>
            <h1>
              {source.mode === "Live"
                ? "Set up your evaluation"
                : "Empty snapshot"}
            </h1>
            <p>
              {source.mode === "Live"
                ? "No dataset is loaded. Open a table of held-out predictions with its observed labels to compare model decisions."
                : "No evaluation is embedded in this file. Open a snapshot exported from an evaluated dataset."}
            </p>
          </>
        ) : renderWorkspace ? (
          renderWorkspace(data, reload, () => setReplacing(true))
        ) : (
          <>
            <h1>{data.metadata?.display_name || "Evaluation overview"}</h1>
            <p className="context">
              {data.metadata?.row_count?.toLocaleString() ?? "Unknown"}{" "}
              population rows <i>·</i> {models.length}{" "}
              {models.length === 1 ? "model" : "models"}
            </p>
            <nav className="view-nav" aria-label="Evaluation views">
              <button
                aria-pressed={view === "overview"}
                onClick={() => setView("overview")}
              >
                Overview &amp; operating point
              </button>
              <button
                aria-pressed={view === "calibration"}
                onClick={() => setView("calibration")}
              >
                Calibration &amp; trends
              </button>
              <button
                aria-pressed={view === "comparison"}
                onClick={() => setView("comparison")}
              >
                Model comparison
              </button>
              <button
                aria-pressed={view === "slices"}
                onClick={() => setView("slices")}
              >
                Weak-slice discovery
              </button>
            </nav>
            {view === "overview" ? (
              <OverviewView report={data} />
            ) : view === "comparison" ? (
              <ComparisonView report={data} />
            ) : view === "slices" ? (
              <WeakSliceDiscovery report={data} mode={source.mode} />
            ) : (
              <CalibrationTrends report={data} />
            )}
          </>
        )}
      </main>
    </>
  );
}
