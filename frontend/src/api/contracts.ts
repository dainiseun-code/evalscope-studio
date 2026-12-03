export type ScalarLabel = string | number | boolean;
export type Quadrant = "TP" | "FP" | "TN" | "FN";
export type Confusion = Partial<Record<Quadrant, number>>;
export interface MulticlassConfusion {
  labels: ScalarLabel[];
  counts: number[][];
}
export interface PerClassMetrics {
  label: ScalarLabel;
  support: number;
  weighted_support?: number | null;
  metrics: Record<string, Estimate>;
}
export interface MulticlassCalibration {
  confidence?: Calibration | null;
  ovr?: Record<string, Calibration>;
}
export interface UpstreamSummary {
  schema_version?: string | null;
  tool_version?: string | null;
  status: "pass" | "warn" | "fail" | "unavailable";
  counts: Record<string, number>;
  reason?: string | null;
}
export interface DatasetMetadata {
  columns?: { name: string; dtype: string; roles: string[] }[];
  display_name?: string;
  row_count?: number;
  provenance_note?: string;
  upstream?: UpstreamSummary | null;
  task?: "binary" | "regression" | "multiclass";
  class_labels?: ScalarLabel[];
  weight_col?: string | null;
  models?: {
    name: string;
    kind: "prob" | "hard" | "continuous" | "multiclass_prob" | "multiclass_hard";
    columns?: string[];
  }[];
  model_names?: string[];
}
export interface Estimate {
  uncertainty_reason?: string | null;
  requested_draws?: number | null;
  valid_draws?: number | null;
  value: number | null;
  interval?: {
    lower: number;
    upper: number;
    level: number;
    method?: string;
  } | null;
  unit?: string;
  support?: number;
  denominator?: number | null;
  weighted_support?: number | null;
  weighted_denominator?: number | null;
  reason?: string | null;
}
export interface Point {
  model?: string;
  method: string;
  threshold?: number | null;
  capacity_rows?: number | null;
  provenance?: string;
  decision_rule?: string;
  tie_rule?: string | null;
  cutoff?: number | null;
  solver?: string | null;
  costs?: { tp: number; fp: number; fn: number; tn: number };
  objective?: "cost" | "payoff";
}
export type VerdictCell =
  "both_right" | "both_wrong" | "only_a_right" | "only_b_right";
export interface PairedComparison {
  model_a: string;
  model_b: string;
  deltas?: Record<
    string,
    Estimate & {
      p_value?: number | null;
      direction?: "higher" | "lower" | "neither";
    }
  >;
  quadrants?: Record<VerdictCell, number> | null;
  mcnemar?: {
    method: string;
    p_value: number | null;
    discordant: number;
    note?: string | null;
  } | null;
  scatter?: [number, number, number][];
  score_bins?: { edges: number[]; counts: number[][] } | null;
  delta_histogram?: { edges: number[]; counts: number[] } | null;
  score_reason?: string | null;
  reason?: string | null;
}
export type XY = [number, number];
export interface SweepPoint extends Confusion {
  threshold: number;
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  mean_value?: number | null;
}
export interface CalibrationBin {
  left: number;
  right: number;
  count: number;
  mean_score: number | null;
  observed_rate: number | null;
}
export interface Calibration {
  bins?: CalibrationBin[];
  ece?: number | null;
  mce?: number | null;
  exact?: Record<string, number | null> | null;
  binned?: Record<string, number | null> | null;
  histogram?: {
    edges: number[];
    positive: number[];
    negative: number[];
  } | null;
  reason?: string | null;
}
export interface TrendPeriod {
  start: string;
  count: number;
  f1?: number | null;
  prevalence?: number | null;
  mean_score?: number | null;
  roc_auc?: number | null;
  average_precision?: number | null;
  mae?: number | null;
  rmse?: number | null;
  bias?: number | null;
  accuracy?: number | null;
  macro_f1?: number | null;
  weight_sum?: number | null;
}
export interface ParitySummary {
  points?: XY[];
  bins?: number[][];
  x_edges?: number[];
  y_edges?: number[];
  min_val?: number | null;
  max_val?: number | null;
}
export interface ResidualQQ {
  theoretical?: number[];
  observed?: number[];
}
export interface Overview {
  schema_version?: string;
  captured_state?: import("./snapshotTypes").SnapshotState | null;
  cohorts?: import("./snapshotTypes").CapturedCohort[];
  sample_rows?: Record<string, unknown>[];
  slice_runs?: import("./slices").SliceRun[];
  comparisons?: PairedComparison[];
  parity?: Record<string, ParitySummary>;
  residual_qq?: Record<string, ResidualQQ>;
  privacy?: { redacted: boolean; sample_cap?: number };
  config?: {
    task?: "binary" | "regression" | "multiclass";
    target_class?: ScalarLabel | null;
    min_verification_groups?: number;
    inference_rounds?: number;
    interval_level?: number;
    fdr?: number;
    seed?: number;
    active_model?: string | null;
    min_slice_support?: number;
    max_slice_depth?: number;
    slice_lens?: import("./slices").SliceLens;
    costs?: import("./liveTypes").Costs;
    calibration_bins?: number;
    default_pair?: [string, string] | null;
    no_samples?: boolean;
    max_sample_rows?: number;
  };
  metadata?: DatasetMetadata | null;
  confusions?: Record<string, Confusion>;
  multiclass_confusions?: Record<string, MulticlassConfusion>;
  per_class?: Record<string, PerClassMetrics[]>;
  multiclass_calibration?: Record<string, MulticlassCalibration>;
  operating_points?: Record<string, Point>;
  leaderboard?: Record<string, Record<string, Estimate>>;
  sweeps?: Record<string, SweepPoint[]>;
  curves?: Record<string, { roc?: XY[]; pr?: XY[]; reason?: string | null }>;
  calibration?: Record<
    string,
    Partial<Record<"uniform" | "quantile", Calibration>>
  >;
  trends?: Record<
    string,
    {
      period: string;
      periods?: TrendPeriod[];
      invalid_times?: number;
      reason?: string | null;
    }
  >;
}
export interface StudioDataSource {
  readonly live?: import("./liveTypes").LiveActions;
  readonly mode: "Live" | "Snapshot";
  load(): Promise<Overview | null>;
}

export function modelNames(report: Overview) {
  return (
    report.metadata?.model_names ??
    Array.from(
      new Set([
        ...Object.keys(report.confusions ?? {}),
        ...Object.keys(report.leaderboard ?? {}),
        ...Object.keys(report.calibration ?? {}),
        ...Object.keys(report.trends ?? {}),
      ]),
    )
  );
}
