// @vitest-environment jsdom
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { LiveWorkspace } from "./LiveWorkspace";
import { SnapshotWorkspace } from "./SnapshotWorkspace";
import { SetupScreen } from "./SetupScreen";
import { SnapshotClient } from "./api/SnapshotClient";
import { LiveClient } from "./api/LiveClient";
import type { LiveActions } from "./api/liveTypes";
import type { Overview } from "./api/contracts";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});
const point = {
  model: "Risk",
  method: "capacity",
  capacity_rows: 2,
  cutoff: 0.75,
  tie_rule: "base_order",
  tie_ordinal: 17,
  decision_rule: "top_k",
  provenance: "full_data_solved",
};
const filter = { kind: "decision" as const, model: "Risk", positive: true };
const report: Overview = {
  metadata: { model_names: ["Risk"], row_count: 8 },
  operating_points: { Risk: point },
  confusions: { Risk: { TP: 1, FP: 1, FN: 1, TN: 5 } },
  sample_rows: [{ id: "in" }, { id: "out" }],
  cohorts: [{ filters: [filter], total: 2, sample_indices: [0] }],
};
test.each([
  ["Credit showdown", "credit-showdown"],
  ["Imbalanced fraud", "imbalanced-fraud"],
])("setup launches %s by its real preset name", async (label, preset) => {
  const fetch = vi.fn().mockResolvedValue(Response.json({}));
  vi.stubGlobal("fetch", fetch);
  const loaded = vi.fn();
  render(<SetupScreen token="session" onLoaded={loaded} />);
  fireEvent.click(screen.getByRole("button", { name: label }));
  await waitFor(() => expect(loaded).toHaveBeenCalledOnce());
  expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ preset });
  expect(fetch.mock.calls[0][1].headers.get("X-EvalScope-Token")).toBe(
    "session",
  );
});
test("inspect alerts queries the exact decision mask and reuses it for row export", async () => {
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  const post = vi.fn(async () => ({
      total: 2,
      rows: [{ id: "alert" }],
      page: 1,
      page_size: 20,
      distributions: [],
    })),
    download = vi.fn(async () => ({
      blob: new Blob(["id"]),
      filename: "test.csv",
    }));
  render(
    <LiveWorkspace
      initial={report}
      api={
        { version: "v1", token: "t", post, download } as unknown as LiveActions
      }
      reload={() => {}}
      openSetup={() => {}}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Inspect alerts" }));
  await screen.findByText("alert");
  expect(post).toHaveBeenCalledWith(
    "rows",
    expect.objectContaining({ points: { Risk: point }, filters: [filter] }),
    expect.anything(),
  );
  fireEvent.click(
    screen.getByRole("button", { name: "Download all matches (CSV)" }),
  );
  await waitFor(() =>
    expect(download).toHaveBeenCalledWith(
      "export/rows",
      expect.objectContaining({
        format: "csv",
        points: { Risk: point },
        filters: [filter],
      }),
    ),
  );
});
test("offline alert inspection reads captured indices and total, not threshold-tied sample guesses", async () => {
  const api = new SnapshotClient(() =>
    JSON.stringify({ schema_version: "1.0", report }),
  );
  render(
    <SnapshotWorkspace
      report={(await api.load())!}
      resolve={api.cohort}
      reportJSON={api.reportJSON}
      markdown=""
      state={{}}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Inspect alerts" }));
  expect(screen.getByText("2 matching population rows")).toBeTruthy();
  expect(
    screen.getByRole("table", { name: "Embedded sample matches" }).textContent,
  ).toContain("in");
  expect(screen.queryByText("out", { exact: true })).toBeNull();
});
test("live row cells preserve neighboring Int64 IDs", async () => {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValue(
        new Response(
          '{"rows":[{"id":9007199254740992},{"id":9007199254740993}],"total":2}',
        ),
      ),
  );
  const rows = await new LiveClient().post("rows", { dataset_version: "v1" });
  expect(rows.rows.map((r) => r.id)).toEqual([
    "9007199254740992",
    "9007199254740993",
  ]);
  expect(rows.total).toBe(2);
});
