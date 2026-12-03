import type {
  Calibration,
  MulticlassCalibration,
  Overview,
  PairedComparison,
  Point,
  Quadrant,
  ScalarLabel,
  VerdictCell,
} from "./contracts";
import type { Predicate, SliceLens, SliceRun } from "./slices";

export type View = "overview" | "calibration" | "comparison" | "slices";
export type Costs = { tp: number; fp: number; fn: number; tn: number };
export type RowFilter =
  | { kind: "decision"; model: string; positive: boolean }
  | { kind: "confusion"; model: string; cell: Quadrant }
  | {
      kind: "multiclass_confusion";
      model: string;
      true_class: ScalarLabel;
      predicted_class: ScalarLabel;
    }
  | { kind: "disagreement"; a: string; b: string; quadrant: VerdictCell }
  | {
      kind: "slice";
      predicate: Predicate;
      population: "verification" | "all";
      lens: SliceLens;
      seed?: number;
      model?: string;
      a?: string;
      b?: string;
      target_class?: ScalarLabel | null;
    }
  | { kind: "feature"; predicate: Predicate }
  | { kind: "search"; text: string; columns?: string[] };
export interface Chip {
  id: string;
  label: string;
  filter: RowFilter;
}
export interface Rows {
  rows: Record<string, unknown>[];
  total: number;
  page: number;
  page_size: number;
  distributions: {
    column: string;
    kind: string;
    bins: { label: string; overall: number; selected: number }[];
  }[];
  polars_code: string;
  pandas_code: string;
}
export type RequestBody = Record<string, unknown>;
export type Routes = {
  overview: Overview;
  "threshold/solve": { point?: Point | null; reason?: string | null };
  calibration: {
    calibration: Calibration;
    multiclass_calibration?: MulticlassCalibration | null;
    trends: NonNullable<Overview["trends"]>[string];
    biases?: (import("./slices").SliceResult & {
      lens: SliceLens;
      model: string;
    })[];
  };
  compare: { comparison: PairedComparison; regression?: SliceRun | null };
  slices: { run: SliceRun };
  rows: Rows;
};
export interface LiveActions {
  token: string;
  version: string | null;
  post<K extends keyof Routes>(
    route: K,
    body: RequestBody,
    signal?: AbortSignal,
  ): Promise<Routes[K]>;
  download(
    route: "export/rows" | "export/snapshot",
    body: RequestBody,
  ): Promise<{ blob: Blob; filename: string }>;
}
