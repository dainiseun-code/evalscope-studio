export type Quadrant = "TP" | "FP" | "TN" | "FN";
export type Confusion = Partial<Record<Quadrant, number>>;
export interface Overview {
  metadata?: { display_name?: string; row_count?: number } | null;
  confusions?: Record<string, Confusion>;
}
export interface StudioDataSource {
  readonly mode: "Live" | "Snapshot";
  load(): Promise<Overview | null>;
}
