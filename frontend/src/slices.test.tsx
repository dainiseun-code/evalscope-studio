// @vitest-environment jsdom
import {
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import type { SliceRun, SliceResult } from "./api/slices";
import {
  CalibrationBiasRanking,
  RegressionSlices,
  WeakSliceDiscovery,
} from "./SliceCards";
afterEach(cleanup);
const finding: SliceResult = {
  label: "Channel = mobile",
  sources: ["scan", "tree"],
  predicate: { column: "channel", operator: "eq", value: "mobile" },
  status: "verified",
  discovery_support: 20,
  verification_support: 12,
  verification_fraction: 0.3,
  discovery_lift: 0.21,
  lift: { value: 0.12, interval: { lower: 0.02, upper: 0.2, level: 0.95 } },
  calibration_bias: -0.04,
};
const run: SliceRun = {
  model: "B",
  lens: "fnr",
  seed: 42,
  partition_id: "part/1",
  discovery_rows: 70,
  verification_rows: 70,
  verification_eligible: 40,
  discovery_eligible: 50,
  family_size: 2,
  settings: { min_slice_support: 10 },
  results: [
    finding,
    {
      ...finding,
      label: "Other candidate",
      status: "exploratory",
      calibration_bias: 1,
      reasons: ["failed_fdr"],
    },
  ],
};
test("captured findings distinguish verified evidence and preserve exact filter scopes", () => {
  const cb = vi.fn();
  render(
    <WeakSliceDiscovery
      report={{
        metadata: { model_names: ["B"] },
        slice_runs: [run, { ...run, lens: "fpr", results: [] }],
      }}
      mode="Snapshot"
      onInspect={cb}
    />,
  );
  expect(
    screen.getByText(/Verification: 12 of 40 eligible rows \(30%\)/),
  ).toBeTruthy();
  expect(screen.getByText(/only captured searches/)).toBeTruthy();
  expect(
    screen.getByText("Exploratory / unconfirmed (1)").closest("details")?.open,
  ).toBe(false);
  fireEvent.click(
    screen.getAllByRole("button", { name: "Inspect verification members" })[0],
  );
  expect(cb).toHaveBeenLastCalledWith(
    expect.objectContaining({
      scope: "verification",
      predicate: finding.predicate,
      partition_id: "part/1",
      model: "B",
      lens: "fnr",
    }),
  );
  fireEvent.click(
    screen.getAllByRole("button", { name: "Inspect all matching rows" })[0],
  );
  expect(screen.getByRole("status").textContent).toContain("All matching rows");
  fireEvent.change(screen.getByLabelText("Captured lens"), {
    target: { value: "1" },
  });
  expect(cb).toHaveBeenLastCalledWith(null);
  expect(screen.queryByRole("status")).toBeNull();
  expect(screen.getByText(/observed negatives/)).toBeTruthy();
});
test("reverse comparisons cannot relabel an oriented regression finding", () => {
  const report = {
    slice_runs: [
      {
        ...run,
        lens: "model_b_regression" as const,
        pair: ["A", "B"] as [string, string],
      },
    ],
  };
  const view = render(<RegressionSlices report={report} a="A" b="B" />);
  expect(screen.getByText(finding.label)).toBeTruthy();
  view.rerender(<RegressionSlices report={report} a="B" b="A" />);
  expect(screen.getByText(/No regression slice run/)).toBeTruthy();
  expect(screen.queryByText(finding.label)).toBeNull();
});
test("bias ranking uses signed captured verification estimates sorted by absolute value", () => {
  render(
    <CalibrationBiasRanking
      model="B"
      report={{
        slice_runs: [
          {
            ...run,
            results: [
              ...run.results,
              { ...finding, calibration_bias: 0.3, label: "Higher bias" },
            ],
          },
        ],
      }}
    />,
  );
  const rows = within(screen.getByRole("table")).getAllByRole("row");
  expect(rows).toHaveLength(3);
  expect(rows[1].textContent).toContain("+0.3");
  expect(rows[2].textContent).toContain("-0.04");
});
