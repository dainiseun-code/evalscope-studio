// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";

vi.mock("./PopulationChart", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./PopulationChart")>();
  return {
    ...actual,
    PopulationChart: ({ title }: { title: string }) => <div data-testid="chart">{title}</div>,
  };
});

import { CalibrationTrends } from "./CalibrationTrends";
import { OverviewView } from "./OverviewView";
import { SnapshotWorkspace } from "./SnapshotWorkspace";
import { SnapshotClient } from "./api/SnapshotClient";
import { resolveCohort } from "./api/snapshotCohorts";
import type { Overview } from "./api/contracts";

afterEach(cleanup);

const multiclassReport: Overview = {
  schema_version: "2.0",
  metadata: {
    display_name: "Triage severity",
    row_count: 6,
    task: "multiclass",
    class_labels: ["low", "med", "high"],
    model_names: ["tree", "rules"],
    models: [
      { name: "tree", kind: "multiclass_prob", columns: ["p_low", "p_med", "p_high"] },
      { name: "rules", kind: "multiclass_hard" },
    ],
  },
  config: {
    task: "multiclass",
    active_model: "tree",
    default_pair: ["tree", "rules"],
    slice_lens: "overall_error",
  },
  operating_points: {
    tree: { model: "tree", method: "multiclass_argmax", decision_rule: "identity" },
    rules: { model: "rules", method: "multiclass_hard", decision_rule: "identity" },
  },
  leaderboard: {
    tree: {
      accuracy: { value: 0.6667, unit: "fraction", support: 6, denominator: 6 },
      macro_f1: { value: 0.65, unit: "fraction", support: 6, denominator: 6 },
      top_2_class_accuracy: { value: 0.8333, unit: "fraction", support: 6, denominator: 6 },
    },
    rules: {
      accuracy: { value: 0.5, unit: "fraction", support: 6, denominator: 6 },
      macro_f1: { value: 0.45, unit: "fraction", support: 6, denominator: 6 },
      top_2_class_accuracy: {
        value: null,
        unit: "fraction",
        support: 6,
        reason: "Hard predictions only — per-class probabilities required.",
      },
    },
  },
  multiclass_confusions: {
    tree: {
      labels: ["low", "med", "high"],
      counts: [
        [2, 1, 0],
        [0, 1, 1],
        [0, 0, 1],
      ],
    },
    rules: {
      labels: ["low", "med", "high"],
      counts: [
        [1, 1, 1],
        [0, 1, 1],
        [0, 0, 1],
      ],
    },
  },
  per_class: {
    tree: [
      {
        label: "low",
        support: 3,
        metrics: {
          precision: { value: 1.0, unit: "fraction", support: 3, denominator: 2 },
          recall: { value: 0.6667, unit: "fraction", support: 3, denominator: 3 },
          f1: { value: 0.8, unit: "fraction", support: 3, denominator: 5 },
          roc_auc: { value: 0.9, unit: "fraction", support: 3, denominator: 9 },
          average_precision: { value: 0.92, unit: "fraction", support: 3, denominator: 3 },
        },
      },
      {
        label: "med",
        support: 2,
        metrics: {
          precision: { value: 0.5, unit: "fraction", support: 2, denominator: 2 },
          recall: { value: 0.5, unit: "fraction", support: 2, denominator: 2 },
          f1: { value: 0.5, unit: "fraction", support: 2, denominator: 4 },
          roc_auc: { value: 0.75, unit: "fraction", support: 2, denominator: 8 },
          average_precision: { value: 0.7, unit: "fraction", support: 2, denominator: 2 },
        },
      },
      {
        label: "high",
        support: 1,
        metrics: {
          precision: { value: 0.5, unit: "fraction", support: 1, denominator: 2 },
          recall: { value: 1.0, unit: "fraction", support: 1, denominator: 1 },
          f1: { value: 0.6667, unit: "fraction", support: 1, denominator: 3 },
          roc_auc: { value: 0.85, unit: "fraction", support: 1, denominator: 5 },
          average_precision: { value: 0.8, unit: "fraction", support: 1, denominator: 1 },
        },
      },
    ],
  },
  multiclass_calibration: {
    tree: {
      confidence: {
        ece: 0.12,
        mce: 0.25,
        bins: [{ left: 0.5, right: 1.0, count: 6, mean_score: 0.78, observed_rate: 0.66 }],
      },
      ovr: {
        low: {
          ece: 0.05,
          mce: 0.1,
          bins: [{ left: 0.0, right: 1.0, count: 6, mean_score: 0.5, observed_rate: 0.5 }],
        },
      },
    },
  },
  trends: {
    tree: {
      period: "day",
      periods: [{ start: "2025-02-01T00:00:00Z", count: 6, accuracy: 0.6667, macro_f1: 0.65 }],
    },
  },
  sample_rows: [
    { id: "r1", truth: "low", p_low: 0.4, p_med: 0.5, p_high: 0.1, pred_h: "med" },
    { id: "r2", truth: "low", p_low: 0.8, p_med: 0.1, p_high: 0.1, pred_h: "low" },
  ],
  cohorts: [
    {
      filters: [{ kind: "multiclass_confusion", model: "tree", true_class: "low", predicted_class: "med" }],
      total: 1,
      sample_indices: [0],
    },
  ],
  privacy: { redacted: false, sample_cap: 200 },
};

describe("E11 multiclass views", () => {
  it("accepts schema version 2.0 snapshots in SnapshotClient", async () => {
    const client = new SnapshotClient(() =>
      JSON.stringify({ schema_version: "2.0", report: multiclassReport, markdown: "# Test" }),
    );
    const loaded = await client.load();
    expect(loaded?.metadata?.task).toBe("multiclass");
    const cohort = client.cohort([
      { kind: "multiclass_confusion", model: "tree", true_class: "low", predicted_class: "med" },
    ]);
    expect(cohort.total).toBe(1);
    expect(cohort.indices).toEqual([0]);
  });

  it("renders KxK confusion matrix and OvR metrics and emits cell drilldown", () => {
    const onMulticlassCell = vi.fn();
    render(
      <OverviewView
        report={multiclassReport}
        activeModel="tree"
        onMulticlassCell={onMulticlassCell}
      />,
    );
    expect(screen.getByText(/Confusion matrices/)).toBeTruthy();
    expect(screen.getByText(/Per-class OvR metrics · tree/)).toBeTruthy();
    const cellBtn = screen.getByRole("button", {
      name: "tree: true low, predicted med, 1 rows",
    });
    fireEvent.click(cellBtn);
    expect(onMulticlassCell).toHaveBeenCalledWith("tree", {
      trueClass: "low",
      predictedClass: "med",
    });
  });

  it("switches between confidence and OvR targets in CalibrationTrends", () => {
    render(<CalibrationTrends report={multiclassReport} />);
    expect(screen.getByText("0.12")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Reliability target"), {
      target: { value: "low" },
    });
    expect(screen.getByText("0.05")).toBeTruthy();
  });

  it("filters snapshot explorer cohort when clicking a multiclass confusion cell", () => {
    render(
      <SnapshotWorkspace
        report={multiclassReport}
        state={{ active_view: "overview", active_model: "tree", pair: ["tree", "rules"] }}
        markdown="# Report"
        reportJSON={() => JSON.stringify(multiclassReport)}
        resolve={(filters) => resolveCohort(multiclassReport, {}, filters)}
      />,
    );
    const btn = screen.getByRole("button", { name: "tree: true low, predicted med, 1 rows" });
    fireEvent.click(btn);
    expect(screen.getByText("tree: true low → pred med")).toBeTruthy();
    expect(screen.getByText("1 matching population rows")).toBeTruthy();
  });
});
