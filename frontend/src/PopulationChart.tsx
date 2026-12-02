import { useEffect, useRef, useState } from "react";
import { init, use } from "echarts/core";
import { LineChart, BarChart, ScatterChart } from "echarts/charts";
import { GridComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";

use([LineChart, BarChart, ScatterChart, GridComponent, CanvasRenderer]);
export type Series = { name: string; points: [number, number | null][] };
interface Props {
  title: string;
  kind: "line" | "bar" | "scatter";
  series: Series[];
  xLabel: string;
  yLabel: string;
  xLabels?: string[];
  unitAxes?: boolean;
}
const colors = ["#1757a0", "#a34c10", "#27745b", "#875398", "#414753"];
export const fmt = (n: number | null | undefined) =>
  n == null ? "—" : n.toLocaleString(undefined, { maximumFractionDigits: 4 });
export function PopulationChart({
  title,
  kind,
  series,
  xLabel,
  yLabel,
  xLabels,
  unitAxes,
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const [showData, setShowData] = useState(false);
  const hasData = series.some((s) => s.points.some(([, y]) => y != null));
  useEffect(() => {
    if (!host.current || !hasData) return;
    const chart = init(host.current, undefined, { renderer: "canvas" });
    chart.setOption({
      animation: false,
      color: colors,
      textStyle: { fontFamily: "system-ui, sans-serif" },
      grid: { left: 52, right: 24, top: 14, bottom: 36 },
      xAxis: xLabels
        ? { type: "category", data: xLabels, axisLabel: { hideOverlap: true } }
        : { type: "value", ...(unitAxes && { min: 0, max: 1 }) },
      yAxis: { type: "value", ...(unitAxes && { min: 0, max: 1 }) },
      series: series.map((s, i) => ({
        type: kind,
        name: s.name,
        data: s.points,
        showSymbol: s.points.length <= 15,
        symbol: ["circle", "rect", "triangle", "diamond"][i % 4],
        lineStyle: { type: ["solid", "dashed", "dotted"][i % 3] },
        connectNulls: false,
      })),
    });
    const resize = new ResizeObserver(() => chart.resize());
    resize.observe(host.current);
    return () => {
      resize.disconnect();
      chart.dispose();
    };
  }, [hasData, kind, series, xLabels, unitAxes]);
  return (
    <figure className="population-chart">
      <figcaption>{title}</figcaption>
      <p>
        {yLabel} by {xLabel.toLowerCase()}
      </p>
      {hasData ? (
        <>
          <ul className="series-key">
            {series.map((s, i) => (
              <li key={s.name}>
                <i style={{ background: colors[i % colors.length] }} />
                {s.name}
              </li>
            ))}
          </ul>
          <div aria-hidden="true" ref={host} className="canvas-host" />
          <details onToggle={(e) => setShowData(e.currentTarget.open)}>
            <summary>Chart data: {title}</summary>
            {showData && (
              <div className="table-scroll">
                <table>
                  <caption className="sr">{title}</caption>
                  <thead>
                    <tr>
                      <th>Series</th>
                      <th>{xLabel}</th>
                      <th>{yLabel}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {series.flatMap((s) =>
                      s.points.map(([x, y], i) => (
                        <tr key={`${s.name}-${i}`}>
                          <th scope="row">{s.name}</th>
                          <td>{xLabels?.[x] ?? fmt(x)}</td>
                          <td>{fmt(y)}</td>
                        </tr>
                      )),
                    )}
                  </tbody>
                </table>
              </div>
            )}
          </details>
        </>
      ) : (
        <p>Chart values not captured.</p>
      )}
    </figure>
  );
}
