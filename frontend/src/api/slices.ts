import type { Estimate, Point, ScalarLabel } from "./contracts";

export type SliceLens =
  | "overall_error"
  | "fnr"
  | "fpr"
  | "brier"
  | "log_loss"
  | "model_b_regression"
  | "abs_error"
  | "sq_error"
  | "signed_residual"
  | "class_error";
export const lensNames: Record<SliceLens, string> = {
  overall_error: "Overall error",
  fnr: "False negative rate",
  fpr: "False positive rate",
  brier: "Brier loss",
  log_loss: "Log loss",
  model_b_regression: "Model B regressions",
  abs_error: "Absolute error",
  sq_error: "Squared error",
  signed_residual: "Signed residual",
  class_error: "Class error",
};
export const binaryLenses: SliceLens[] = [
  "overall_error",
  "fnr",
  "fpr",
  "brier",
  "log_loss",
  "model_b_regression",
];
export const regressionLenses: SliceLens[] = [
  "abs_error",
  "sq_error",
  "signed_residual",
  "model_b_regression",
];
export const multiclassLenses: SliceLens[] = [
  "overall_error",
  "class_error",
  "brier",
  "log_loss",
  "model_b_regression",
];
type Literal = string | number | boolean | null;
export type Predicate = {
  operator: string;
  column?: string;
  value?: Literal;
  values?: Literal[];
  children?: Predicate[];
  numeric?: boolean;
  impute?: number | null;
};
export interface SliceResult {
  predicate_redacted?: boolean;
  label: string;
  sources?: string[];
  predicate: Predicate | null;
  status: "verified" | "exploratory" | "unavailable";
  reasons?: string[];
  discovery_support: number;
  verification_support: number;
  weighted_discovery_support?: number | null;
  weighted_support?: number | null;
  weighted_complement_support?: number | null;
  discovery_mean?: number | null;
  discovery_lift?: number | null;
  verification_fraction?: number | null;
  complement_support?: number | null;
  effective_slice_groups?: number | null;
  effective_complement_groups?: number | null;
  valid_draws?: number | null;
  method?: string | null;
  calibration_bias?: number | null;
  baseline?: Estimate | null;
  slice_estimate?: Estimate | null;
  lift?: Estimate | null;
  p_value?: number | null;
  q_value?: number | null;
}
export interface SliceRun {
  model: string;
  lens: SliceLens;
  pair?: [string, string] | null;
  target_class?: ScalarLabel | null;
  partition_id: string;
  seed: number;
  discovery_rows: number;
  verification_rows: number;
  discovery_groups?: number | null;
  verification_groups?: number | null;
  discovery_prevalence?: number | null;
  verification_prevalence?: number | null;
  discovery_eligible: number;
  verification_eligible: number;
  family_size: number;
  results: SliceResult[];
  notes?: string[];
  reason?: string | null;
  operating_points?: Record<string, Point>;
  settings?: Record<string, unknown>;
}
export interface SliceInspection {
  seed: number;
  partition_id: string;
  model: string;
  lens: SliceLens;
  pair?: [string, string] | null;
  target_class?: ScalarLabel | null;
  scope: "verification" | "all";
  predicate: Predicate;
  label: string;
}
export type InspectCallback = (selection: SliceInspection | null) => void;
