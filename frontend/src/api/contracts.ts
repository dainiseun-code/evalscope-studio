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
}
export interface Overview {
  metadata?: DatasetMetadata | null;
  confusions?: Record<string, Confusion>;
}
export interface StudioDataSource {
  readonly mode: "Live" | "Snapshot";
  load(): Promise<Overview | null>;
}
