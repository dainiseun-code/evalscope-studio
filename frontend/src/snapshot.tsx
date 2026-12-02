import { createRoot } from "react-dom/client";
import { SnapshotClient } from "./api/SnapshotClient";
import { Studio } from "./Studio";
import { SnapshotWorkspace } from "./SnapshotWorkspace";

const source = new SnapshotClient();
createRoot(document.getElementById("root")!).render(
  <Studio
    source={source}
    renderWorkspace={(report) => (
      <SnapshotWorkspace
        report={report}
        state={source.state}
        markdown={source.markdown}
        resolve={source.cohort}
        reportJSON={source.reportJSON}
      />
    )}
  />,
);
