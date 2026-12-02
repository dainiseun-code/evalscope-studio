import { createRoot } from "react-dom/client";
import { SnapshotClient } from "./api/SnapshotClient";
import { Studio } from "./Studio";

createRoot(document.getElementById("root")!).render(<Studio source={new SnapshotClient()} />);
