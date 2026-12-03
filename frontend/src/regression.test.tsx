// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";

vi.mock("./PopulationChart", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./PopulationChart")>();
  return {
    ...actual,
    PopulationChart: ({ title }: { title: string }) => <div data-testid="chart">{title}</div>,
  };
});

import { OverviewView } from "./OverviewView";
import { SnapshotWorkspace } from "./SnapshotWorkspace";
import { resolveCohort } from "./api/snapshotCohorts";
import type { Overview } from "./api/contracts";

afterEach(cleanup);

const regressionReport: Overview = {
  schema_version: "1.1",
  metadata: {
    display_name: "Housing residuals",
    row_count: 4,
    task: "regression",
    weight_col: "w",
    model_names: ["linreg", "gbdt"],
    models: [
      { name: "linreg", kind: "continuous" },
      { name: "gbdt", kind: "continuous" },
    ],
  },
  config: { task: "regression", active_model: "linreg", default_pair: ["linreg", "gbdt"] },
  operating_points: {
    linreg: { model: "linreg", method: "continuous", decision_rule: "identity" },
    gbdt: { model: "gbdt", method: "continuous", decision_rule: "identity" },
  },
  leaderboard: {
    linreg: {
      mae: { value: 1.75, unit: "unitless", support: 4, denominator: 4, weighted_support: 8 },
      rmse: { value: 1.80277, unit: "unitless", support: 4, denominator: 4, weighted_support: 8 },
    },
    gbdt: {
      mae: { value: 1.25, unit: "unitless", support: 4, denominator: 4, weighted_support: 8 },
      rmse: { value: 1.5, unit: "unitless", support: 4, denominator: 4, weighted_support: 8 },
    },
  },
  parity: {
    linreg: {
      points: [[10, 9], [20, 22]],
      bins: [[1, 0], [0, 1]],
      x_edges: [10, 15, 22],
      y_edges: [10, 15, 22],
      min_val: 9,
      max_val: 22,
    },
  },
  residual_qq: {
    linreg: { theoretical: [-0.67, 0.67], observed: [-1.0, 1.0] },
  },
  trends: {
    linreg: {
      period: "day",
      periods: [{ start: "2025-01-01T00:00:00Z", count: 4, mae: 1.75, rmse: 1.8, bias: 1.25 }],
    },
  },
  comparisons: [
    {
      model_a: "linreg",
      model_b: "gbdt",
      deltas: {
        mae: { value: -0.5, direction: "lower", support: 4, p_value: 0.25 },
      },
      scatter: [[9, 9.5, 0], [22, 21, 0]],
      delta_histogram: { edges: [-2, 0, 2], counts: [1, 1] },
    },
  ],
  sample_rows: [{ id: "1", y: 10, linreg: 9, gbdt: 9.5, w: 1 }],
  privacy: { redacted: false, sample_cap: 200 },
};

describe("E10 regression and weighted views", () => {
  it("renders parity and residual Q-Q without confusion matrix in regression overview", () => {
    render(<OverviewView report={regressionReport} activeModel="linreg" />);
    expect(screen.getByText(/Parity & residual diagnostics/)).toBeTruthy();
    expect(screen.getByText("Parity plot (prediction vs truth)")).toBeTruthy();
    expect(screen.getByText("Residual Q–Q plot")).toBeTruthy();
    expect(screen.queryByText("Confusion matrix")).toBeNull();
    expect(screen.getAllByText(/w = 8/).length).toBeGreaterThan(0);
  });

  it("renders offline snapshot workspace for regression without binary threshold controls", () => {
    const state = {
      active_view: "overview" as const,
      active_model: "linreg",
      pair: ["linreg", "gbdt"] as [string, string],
    };
    render(
      <SnapshotWorkspace
        report={regressionReport}
        state={state}
        markdown="# Regression"
        resolve={(filters) => resolveCohort(regressionReport, state, filters)}
        reportJSON={() => "{}"}
      />,
    );
    expect(screen.getByRole("button", { name: "Residual trends" })).toBeTruthy();
    expect(screen.queryByText("Confusion matrix")).toBeNull();
  });
});
