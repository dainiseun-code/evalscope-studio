// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { SnapshotClient } from "./api/SnapshotClient";
import { SnapshotWorkspace } from "./SnapshotWorkspace";
import { resolveCohort, sortedRows, sampleCsv } from "./api/snapshotCohorts";
import type { Overview } from "./api/contracts";
import type { SavedFilter, SnapshotState } from "./api/snapshotTypes";
import { SliceCards } from "./SliceCards";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
const a: SavedFilter = { kind: "confusion", model: "A", cell: "FN" },
  b: SavedFilter = {
    kind: "disagreement",
    a: "A",
    b: "B",
    quadrant: "only_b_right",
  };
const hidden: SavedFilter = { kind: "redacted", label: "Filter redacted" };
const state: SnapshotState = {
  active_view: "explorer",
  filters: [a],
  matched: 13,
  sort_by: "score",
  descending: true,
};
const report: Overview = {
  metadata: { model_names: ["A", "B"], row_count: 100 },
  sample_rows: [
    { id: "r1", score: 0.12 },
    { id: "r2", score: 0.2 },
    { id: "r5", score: null },
  ],
  cohorts: [
    { filters: [], total: 100, sample_indices: [0, 1, 2] },
    { filters: [a], total: 13, sample_indices: [1, 0] },
    { filters: [b], total: 9, sample_indices: [2, 0] },
  ],
  captured_state: state,
};
test("intersection, reverse pair and text search never substitute sample counts for population estimates", () => {
  expect(resolveCohort(report, state, [a, b])).toMatchObject({
    total: null,
    indices: [0],
  });
  expect(
    resolveCohort(report, state, [
      { kind: "disagreement", a: "B", b: "A", quadrant: "only_a_right" },
    ]),
  ).toMatchObject({ total: 9, indices: [2, 0] });
  expect(
    resolveCohort(report, state, [a, { kind: "search", text: "r2" }]),
  ).toMatchObject({ total: null, indices: [1] });
  expect(
    resolveCohort(report, state, [
      {
        kind: "feature",
        predicate: { column: "score", operator: "le", value: 0.15 },
      },
    ]),
  ).toMatchObject({ total: null, indices: [0] });
  expect(
    resolveCohort(report, state, [
      {
        kind: "slice",
        predicate: { operator: "is_null", column: "score" },
        population: "verification",
        lens: "overall_error",
      },
    ]),
  ).toMatchObject({ total: null, membershipKnown: false });
});
test("redacted original is exact; removing remains exact only with separately captured evidence", () => {
  const s = { filters: [hidden, a], matched: 2 };
  const redacted = {
    ...report,
    sample_rows: [],
    privacy: { redacted: true },
    cohorts: [{ filters: [hidden, a], total: 2, sample_indices: [] }],
  };
  expect(resolveCohort(redacted, s, [a, hidden]).total).toBe(2);
  expect(resolveCohort(redacted, s, [a]).total).toBeNull();
  expect(
    resolveCohort(
      {
        ...redacted,
        cohorts: [
          ...redacted.cohorts,
          { filters: [a], total: 13, sample_indices: [] },
        ],
      },
      s,
      [a],
    ).total,
  ).toBe(13);
});
test("restores active view, filter, sample order, and exact total without fetch", async () => {
  const fetch = vi.fn();
  vi.stubGlobal("fetch", fetch);
  const client = new SnapshotClient(() =>
    JSON.stringify({
      schema_version: "1.0",
      state: { active_view: "overview" },
      report,
      markdown: "## Saved",
    }),
  );
  const r = (await client.load())!;
  render(
    <SnapshotWorkspace
      report={r}
      state={client.state}
      resolve={client.cohort}
      reportJSON={client.reportJSON}
      markdown={client.markdown}
    />,
  );
  expect(
    screen
      .getByRole("button", { name: "Error explorer" })
      .getAttribute("aria-pressed"),
  ).toBe("true");
  expect(screen.getByText("13 matching population rows")).toBeTruthy();
  expect(screen.getByRole("table").querySelector("tbody td")?.textContent).toBe(
    "r2",
  );
  fireEvent.change(screen.getByLabelText("Search embedded text"), {
    target: { value: "r1" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Apply sample search" }));
  expect(screen.getByText("Population total unavailable")).toBeTruthy();
  fireEvent.click(
    screen.getByRole("button", { name: "Restore captured state" }),
  );
  expect(screen.getByText("13 matching population rows")).toBeTruthy();
  expect(fetch).not.toHaveBeenCalled();
});

test("adjacent unsafe integer IDs remain distinct on screen and unquoted in the captured JSON download", async () => {
  // Literal wire data: using JSON.stringify with number literals would already round these.
  const client = new SnapshotClient(
    () =>
      `{"schema_version":"1.0","report":{"metadata":{"row_count":3,"model_names":["A"]},"sample_rows":[{"id":9007199254740992},{"id":9007199254740993},{"id":"9007199254740993"}],"captured_state":{"active_view":"explorer"}}}`,
  );
  const report = (await client.load())!;
  render(
    <SnapshotWorkspace
      report={report}
      state={client.state}
      markdown=""
      resolve={client.cohort}
      reportJSON={client.reportJSON}
    />,
  );
  const table = screen.getByRole("table", { name: "Embedded sample matches" });
  expect(
    Array.from(table.querySelectorAll("tbody td"), (t) => t.textContent),
  ).toEqual(["9007199254740992", "9007199254740993", "9007199254740993"]);
  const wire = client.reportJSON();
  expect(wire.match(/"id":\s*(?:"[^"]+"|\d+)/g)).toEqual([
    '"id": 9007199254740992',
    '"id": 9007199254740993',
    '"id": "9007199254740993"',
  ]);
});
test("redacted slice predicates have no inspect action and mixed null values sort last", () => {
  render(
    <SliceCards
      run={{
        lens: "fnr",
        model: "A",
        seed: 1,
        partition_id: "p",
        discovery_rows: 10,
        verification_rows: 10,
        discovery_eligible: 5,
        verification_eligible: 5,
        family_size: 1,
        results: [
          {
            label: "Rule redacted",
            predicate: null,
            predicate_redacted: true,
            status: "verified",
            verification_support: 4,
            discovery_support: 3,
          },
        ],
      }}
    />,
  );
  expect(
    screen
      .getByRole("button", { name: "Inspect verification members" })
      .hasAttribute("disabled"),
  ).toBe(true);
  expect(
    sortedRows(report.sample_rows!, "score", true).map((r) => r.id),
  ).toEqual(["r2", "r1", "r5"]);
  expect(sampleCsv([{ title: "=A1", score: -1 }], ["title", "score"])).toBe(
    `"title","score"\r\n"'=A1","-1"\r\n`,
  );
});
