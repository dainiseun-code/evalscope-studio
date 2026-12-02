import { renderToStaticMarkup } from "react-dom/server";
import { expect, test, vi } from "vitest";
import type { Series } from "./PopulationChart";
import { ModelPoint } from "./OverviewView";

vi.mock("./PopulationChart", async (importOriginal) => {
  const original = await importOriginal<typeof import("./PopulationChart")>();
  return {
    ...original,
    PopulationChart: ({
      series,
      title,
    }: {
      series: Series[];
      title: string;
    }) => (
      <div>
        {title}:{JSON.stringify(series[0].points)}
      </div>
    ),
  };
});

test("payoff curve consumes the saved mean value and never fills a missing point", () => {
  const counts = { TP: 1, FP: 1, FN: 1, TN: 1 };
  const html = renderToStaticMarkup(
    <ModelPoint
      model="A"
      counts={counts}
      point={{ method: "threshold", threshold: 0.5, objective: "payoff" }}
      grid={[
        { ...counts, threshold: 0, mean_value: -12.25 },
        { ...counts, threshold: 0.5 },
        { ...counts, threshold: 1, mean_value: 0 },
      ]}
    />,
  );
  expect(html).toContain(
    "Payoff across thresholds:[[0,-12.25],[0.5,null],[1,0]]",
  );
});
