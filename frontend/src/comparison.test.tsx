// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { ComparisonView } from "./ComparisonView";
import { orderedPair } from "./api/orderedPair";
import type { PairedComparison } from "./api/contracts";

afterEach(cleanup);
const captured: PairedComparison = {
  model_a: "11",
  model_b: "2",
  deltas: {
    loss: {
      value: -0.2,
      direction: "lower",
      p_value: 0.013,
      interval: { lower: -0.3, upper: -0.05, level: 0.95 },
    },
  },
  quadrants: { both_right: 2, both_wrong: 1, only_a_right: 2, only_b_right: 1 },
  mcnemar: {
    method: "exact",
    discordant: 3,
    p_value: 1,
    note: "Row-level test.",
  },
  scatter: [[0.15, 0.8, 1]],
  score_bins: {
    edges: [0, 0.5, 1],
    counts: [
      [2, 1],
      [0, 3],
    ],
  },
  delta_histogram: { edges: [-1, -0.25, 1], counts: [4, 2] },
};
test("swapping reorients every signed or axis-dependent summary without mutating the captured pair", () => {
  const reverse = orderedPair([captured], "2", "11", false)!.comparison;
  expect(reverse.deltas?.loss).toEqual({
    ...captured.deltas!.loss,
    value: 0.2,
    interval: { lower: 0.05, upper: 0.3, level: 0.95 },
  });
  expect(reverse.quadrants).toEqual({
    both_right: 2,
    both_wrong: 1,
    only_a_right: 1,
    only_b_right: 2,
  });
  expect(reverse.mcnemar).toEqual(captured.mcnemar);
  expect(reverse.scatter).toEqual([[0.8, 0.15, 1]]);
  expect(reverse.score_bins?.counts).toEqual([
    [2, 0],
    [1, 3],
  ]);
  expect(reverse.delta_histogram).toEqual({
    edges: [-1, 0.25, 1],
    counts: [2, 4],
  });
  expect(orderedPair([reverse], "11", "2", false)!.comparison).toMatchObject(
    captured,
  );
});
test("redaction suppresses scatter for both orientations", () => {
  expect(orderedPair([captured], "11", "2", true)?.comparison.scatter).toEqual(
    [],
  );
  expect(orderedPair([captured], "2", "11", true)?.comparison.scatter).toEqual(
    [],
  );
  render(
    <ComparisonView
      report={{
        metadata: { model_names: ["11", "2"] },
        privacy: { redacted: true },
        comparisons: [{ ...captured, delta_histogram: null }],
      }}
    />,
  );
  expect(screen.getByText("Population score density")).toBeTruthy();
  expect(screen.queryByText("Sampled scores by observed label")).toBeNull();
  expect(document.querySelector("canvas")).toBeNull();
});
test("numeric model names preserve declared order; selecting and swapping clears a directional cohort", () => {
  const notify = vi.fn();
  render(
    <ComparisonView
      onCohortChange={notify}
      report={{
        metadata: { model_names: ["11", "2"] },
        comparisons: [{ ...captured, score_reason: "Probability required." }],
      }}
    />,
  );
  fireEvent.click(
    screen.getByRole("button", { name: "Only A right: 2 of 6 rows" }),
  );
  expect(notify).toHaveBeenLastCalledWith({
    model_a: "11",
    model_b: "2",
    quadrant: "only_a_right",
  });
  expect(screen.getByRole("status").textContent).toContain(
    "regressions for 2 relative to 11",
  );
  fireEvent.click(screen.getByRole("button", { name: "Swap A and B" }));
  expect(notify).toHaveBeenLastCalledWith(null);
  expect(screen.getByText("95% [0.05, 0.3]")).toBeTruthy();
  expect(screen.getByText("Probability required.")).toBeTruthy();
  expect(
    screen
      .getByRole("button", { name: "Only A right: 1 of 6 rows" })
      .getAttribute("aria-pressed"),
  ).toBe("false");
});
test("single-model report does not offer a nonsensical pair", () => {
  render(<ComparisonView report={{ metadata: { model_names: ["only"] } }} />);
  expect(screen.getByText(/Comparison needs two models/)).toBeTruthy();
  expect(screen.queryByRole("combobox")).toBeNull();
});
