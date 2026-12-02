import { useEffect, useState } from "react";
import type { Overview, StudioDataSource } from "./api/contracts";
import { ConfusionMatrix } from "./ConfusionMatrix";
import { ProvenanceContext } from "./ProvenanceContext";
import "./style.css";

export function Studio({ source }: { source: StudioDataSource }) {
  const [data, setData] = useState<Overview | null>();
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    source.load().then(r => active && setData(r)).catch(e => active && setError(String(e.message ?? e)));
    return () => { active = false; };
  }, [source]);
  const models = Object.entries(data?.confusions ?? {});
  return <>
    <header>
      <div className="mast"><strong>EvalScope</strong><span>Model evaluation</span><b>{source.mode === "Live" ? "Live studio" : "Offline snapshot"}</b></div>
      <ProvenanceContext metadata={data?.metadata} />
    </header>
    <main>
      {error ? <><h1>Report unavailable</h1><p role="alert">{error}</p></> :
       data === undefined ? <p role="status">Reading evaluation…</p> :
       data === null ? <><h1>{source.mode === "Live" ? "Set up your evaluation" : "Empty snapshot"}</h1>
         <p>{source.mode === "Live" ? "No dataset is loaded. Open a table of held-out predictions with its observed labels to compare model decisions." : "No evaluation is embedded in this file. Open a snapshot exported from an evaluated dataset."}</p></> :
       <><h1>{data.metadata?.display_name || "Evaluation overview"}</h1>
       <p className="context">{data.metadata?.row_count?.toLocaleString() ?? "Unknown"} population rows <i>·</i> {models.length} {models.length === 1 ? "model" : "models"}</p>
       <div className="section-title"><h2>Confusion matrix</h2><p>Observed labels by model prediction</p></div>
       <div className="models">{models.length ? models.map(([model, counts]) =>
         <ConfusionMatrix key={model} model={model} counts={counts ?? {}} />) : <p>No confusion counts are available in this report.</p>}</div></>}
    </main>
  </>;
}
