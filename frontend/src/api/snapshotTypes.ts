import type { Point, ScalarLabel } from "./contracts";
import type { Rows, RowFilter, View } from "./liveTypes";
import type { SliceLens, Predicate } from "./slices";
export type SavedFilter =
  RowFilter | { kind: "redacted"; label: "Filter redacted" };
export interface SnapshotState {
  active_view?: View | "explorer";
  active_model?: string | null;
  pair?: [string, string] | null;
  filters?: SavedFilter[];
  filter?: Predicate | null;
  matched?: number | null;
  operating_points?: Record<string, Point>;
  lens?: SliceLens;
  target_class?: ScalarLabel | null;
  sort_by?: string | null;
  descending?: boolean;
  retuned?: boolean;
  calibration_strategy?: "uniform" | "quantile";
  calibration_bins?: number;
  period?: string;
}
export interface CapturedCohort {
  filters: SavedFilter[];
  total: number;
  sample_indices: number[];
  distributions?: Rows["distributions"];
  polars_code?: string | null;
  pandas_code?: string | null;
}
export interface SavedChip {
  id: string;
  label: string;
  filter: SavedFilter;
}
