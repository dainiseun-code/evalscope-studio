import type { Chip } from "./liveTypes";
export const decisionLabel = (model: string, positive: boolean) =>
  `${model}: ${positive ? "predicted positive (alerts)" : "predicted negative"}`;
export function alertsChip(model: string): Chip {
  return {
    id: `decision:${model}`,
    label: decisionLabel(model, true),
    filter: { kind: "decision", model, positive: true },
  };
}
