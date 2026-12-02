// @vitest-environment jsdom
import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { LiveWorkspace } from "./LiveWorkspace";
import { LiveClient } from "./api/LiveClient";
import { useQuery } from "./store/live";
import type { LiveActions, RequestBody } from "./api/liveTypes";
import type { Overview } from "./api/contracts";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});
const initial: Overview = {
  metadata: {
    display_name: "Test evaluation",
    row_count: 6,
    model_names: ["A", "B"],
  },
  confusions: {
    A: { TP: 1, FN: 2, TN: 2, FP: 1 },
    B: { TP: 2, FN: 1, TN: 2, FP: 1 },
  },
  operating_points: {
    A: { model: "A", method: "threshold", threshold: 0.5 },
    B: { model: "B", method: "threshold", threshold: 0.5 },
  },
};
function client(post: unknown) {
  return { post, token: "t", version: "v1" } as LiveActions;
}
test("stale fetches cannot replace current query results during debounce or after completion", async () => {
  vi.useFakeTimers();
  const pending: ((value: unknown) => void)[] = [];
  const api = client(() => new Promise((res) => pending.push(res)));
  const { result, rerender } = renderHook(
    ({ m }) => useQuery(api, "overview", { model: m }, 25),
    { initialProps: { m: "A" } },
  );
  await act(() => vi.advanceTimersByTimeAsync(25));
  rerender({ m: "B" });
  expect(result.current.data).toBeUndefined();
  await act(async () => pending[0]({ metadata: { display_name: "A" } }));
  expect(result.current.data).toBeUndefined();
  await act(() => vi.advanceTimersByTimeAsync(25));
  await act(async () => pending[1]({ metadata: { display_name: "B" } }));
  expect(result.current.data?.metadata?.display_name).toBe("B");
});
test("confusion chips select population rows and survive navigation until removed", async () => {
  const post = vi.fn(async (route: string, body: RequestBody) =>
    route === "rows"
      ? {
          rows: [{ id: (body.filters as unknown[]).length ? "r3" : "r1" }],
          total: (body.filters as unknown[]).length ? 2 : 6,
          page: 1,
          page_size: 20,
          distributions: [],
          polars_code: "",
          pandas_code: "",
        }
      : { comparison: { model_a: "A", model_b: "B" }, regression: null },
  );
  render(
    <LiveWorkspace
      api={client(post)}
      initial={initial}
      reload={() => {}}
      openSetup={() => {}}
    />,
  );
  fireEvent.click(
    screen.getByRole("button", { name: "A: False negatives, 2 rows" }),
  );
  await screen.findByText("r3");
  expect(post).toHaveBeenCalledWith(
    "rows",
    expect.objectContaining({
      filters: [{ kind: "confusion", model: "A", cell: "FN" }],
      dataset_version: "v1",
    }),
    expect.anything(),
  );
  fireEvent.click(screen.getByRole("button", { name: "Model comparison" }));
  expect(screen.getByText("r3")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Remove A: FN" }));
  await screen.findByText("r1");
});
test("lock applies scalar thresholds to both models and server gets only the latest edit", async () => {
  const post = vi.fn(async (route: string) =>
    route === "overview"
      ? initial
      : { rows: [], total: 0, page: 1, page_size: 20, distributions: [] },
  );
  render(
    <LiveWorkspace
      api={client(post)}
      initial={initial}
      reload={() => {}}
      openSetup={() => {}}
    />,
  );
  fireEvent.click(screen.getByRole("checkbox", { name: /Lock scalar/ }));
  const t = screen.getByRole("slider", { name: "A live threshold" });
  fireEvent.change(t, { target: { value: ".61" } });
  fireEvent.change(t, { target: { value: ".62" } });
  await waitFor(() =>
    expect(post).toHaveBeenCalledWith(
      "overview",
      expect.objectContaining({
        points: {
          A: expect.objectContaining({ threshold: 0.62 }),
          B: expect.objectContaining({ threshold: 0.62 }),
        },
      }),
      expect.anything(),
    ),
  );
  expect(post.mock.calls.filter(([r]) => r === "overview")).toHaveLength(1);
});
test("protected exports send token without putting it in a URL", async () => {
  const fetch = vi
    .fn()
    .mockResolvedValue(
      new Response("id\\nr5", {
        headers: { "Content-Disposition": 'attachment; filename="errors.csv"' },
      }),
    );
  vi.stubGlobal("fetch", fetch);
  const api = new LiveClient("launch-secret");
  expect(
    (
      await api.download("export/rows", {
        dataset_version: "v1",
        format: "csv",
      })
    ).filename,
  ).toBe("errors.csv");
  expect(fetch).toHaveBeenCalledWith(
    "/api/export/rows",
    expect.objectContaining({
      headers: expect.objectContaining({
        "X-EvalScope-Token": "launch-secret",
      }),
    }),
  );
});
