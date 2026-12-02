import { createRoot } from "react-dom/client";
import { LiveClient } from "./api/LiveClient";
import { Studio } from "./Studio";
import { SetupScreen } from "./SetupScreen";
import { LiveWorkspace } from "./LiveWorkspace";

const source = new LiveClient();
const setup = (onLoaded: () => void) => (
  <SetupScreen token={source.token} onLoaded={onLoaded} />
);
createRoot(document.getElementById("root")!).render(
  <Studio
    source={source}
    renderSetup={setup}
    renderWorkspace={(initial, reload, openSetup) => (
      <LiveWorkspace
        key={source.version}
        initial={initial}
        api={source}
        reload={reload}
        openSetup={openSetup}
      />
    )}
  />,
);
