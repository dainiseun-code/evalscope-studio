// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test } from "vitest";
import { ModelPoint, pointLabel } from "./OverviewView";
import { Leaderboard } from "./Leaderboard";
import { CalibrationTrends } from "./CalibrationTrends";

afterEach(cleanup);
test("population grid previews do not replace off-grid captured decisions", () => {
  const counts = { TP: 2, TN: 2, FP: 1, FN: 1 };
  render(
    <ModelPoint
      model="A"
      counts={counts}
      point={{
        method: "threshold",
        threshold: 0.501,
        provenance: "user_selected",
      }}
      grid={[
        { threshold: 0, TP: 3, FP: 3, FN: 0, TN: 0 },
        { threshold: 1, TP: 0, FP: 0, FN: 3, TN: 3, recall: 0.1234 },
      ]}
    />,
  );
  const select = screen.getByRole("combobox");
  expect(screen.getByText(/Captured: Score ≥ 0.501/)).toBeTruthy();
  fireEvent.change(select, { target: { value: "1" } });
  expect(screen.getByRole("status").textContent).toContain(
    "precision not captured · recall 0.1234",
  );
  expect(
    screen.getByRole("button", { name: "A: False negatives, 3 rows" }),
  ).toBeTruthy();
  fireEvent.change(select, { target: { value: "" } });
  expect(screen.queryByRole("status")).toBeNull();
  expect(
    screen.getByRole("button", { name: "A: False negatives, 1 rows" }),
  ).toBeTruthy();
});
test("capacity rule is not described as a scalar threshold", () => {
  expect(
    pointLabel({
      method: "capacity",
      cutoff: 0.5,
      capacity_rows: 3,
      tie_rule: "base_order",
      provenance: "full_data_solved",
    }),
  ).toBe("Top 3 rows · cutoff 0.5 · ties by base order · full data solved");
});
test("leaderboard sorts numbers and preserves estimate intervals", () => {
  const interval = { lower: 0.5, upper: 0.88, level: 0.95 };
  render(
    <Leaderboard
      report={{
        metadata: { model_names: ["10", "2"] },
        leaderboard: {
          "10": { accuracy: { value: 0.7, interval } },
          "2": { accuracy: { value: 0.8 } },
        },
      }}
    />,
  );
  expect(screen.getAllByRole("rowheader").map((el) => el.textContent)).toEqual([
    "10",
    "2",
  ]);
  fireEvent.click(screen.getByRole("button", { name: "accuracy" }));
  expect(screen.getAllByRole("rowheader").map((el) => el.textContent)).toEqual([
    "2",
    "10",
  ]);
  expect(screen.getByText("95% CI [0.5, 0.88]")).toBeTruthy();
});
test("hard-only calibration and unmapped time have separate unavailable reasons", () => {
  render(
    <CalibrationTrends
      report={{
        confusions: { Hard: {} },
        calibration: {
          Hard: {
            uniform: {
              reason: "Hard predictions only — probability required.",
            },
          },
        },
        trends: { Hard: { period: "auto", reason: "No time column mapped." } },
      }}
    />,
  );
  expect(
    screen.getByText("Hard predictions only — probability required."),
  ).toBeTruthy();
  expect(screen.getByText("No time column mapped.")).toBeTruthy();
  expect(document.querySelector("canvas")).toBeNull();
});
