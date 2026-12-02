import { createRoot } from "react-dom/client";
import { LiveClient } from "./api/LiveClient";
import { Studio } from "./Studio";

createRoot(document.getElementById("root")!).render(<Studio source={new LiveClient()} />);
