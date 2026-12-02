export type Quadrant = "TP" | "FP" | "TN" | "FN";
export type Confusion = Partial<Record<Quadrant, number>>;
export interface UpstreamSummary {
  schema_version?: string | null;
  tool_version?: string | null;
  status: "pass" | "warn" | "fail" | "unavailable";
  counts: Record<string, number>;
  reason?: string | null;
}
export interface DatasetMetadata {
  display_name?: string;
  row_count?: number;
  provenance_note?: string;
  upstream?: UpstreamSummary | null;
  models?: { name: string; kind: "prob" | "hard" }[];
  model_names?: string[];
}
export interface Estimate {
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
  reason?: string | null;
}
export interface Point {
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
  f1: number | null;
  prevalence: number | null;
  mean_score: number | null;
  roc_auc: number | null;
  average_precision: number | null;
}
export interface Overview {
  metadata?: DatasetMetadata | null;
  confusions?: Record<string, Confusion>;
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
