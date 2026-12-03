import type { Overview, StudioDataSource } from "./contracts";
import type { SavedFilter, SnapshotState } from "./snapshotTypes";
import { isRedacted, resolveCohort } from "./snapshotCohorts";
import { parse, stringify } from "lossless-json";
import { parseDisplayJSON } from "./displayJson";

const SUPPORTED_VERSIONS = new Set(["1.0", "1.1", "2.0"]);
type Envelope = {
  schema_version?: string;
  report?: Overview | null;
  state?: SnapshotState;
  markdown?: string;
};
export class SnapshotClient implements StudioDataSource {
  readonly mode = "Snapshot";
  state: SnapshotState = {};
  markdown = "";
  private report: Overview | null = null;
  private raw = "";
  // Parse the original script lazily with lossless number tokens on download.
  // No shadow payload is appended to the HTML or embedded report.
  reportJSON = (): string => {
    const envelope = parse(this.raw) as { report: unknown };
    return stringify(envelope.report, null, 2) ?? "null";
  };
  cohort = (filters: SavedFilter[]) =>
    resolveCohort(this.report ?? {}, this.state, filters);
  constructor(
    private readonly read = () =>
      document.getElementById("evalscope-snapshot")?.textContent,
  ) {}
  async load(): Promise<Overview | null> {
    let envelope: Envelope;
    const raw = this.read() ?? "";
    try {
      envelope = parseDisplayJSON<Envelope>(raw);
    } catch {
      throw Error("The embedded snapshot is missing or unreadable.");
    }
    if (!envelope || typeof envelope !== "object" || Array.isArray(envelope))
      throw Error("The embedded snapshot is not a report.");
    if (
      (!envelope.schema_version ||
        !SUPPORTED_VERSIONS.has(envelope.schema_version)) &&
      Object.keys(envelope).length
    )
      throw Error("Unsupported snapshot version.");
    const report: Overview | null = envelope.report ?? null;
    if (
      report !== null &&
      (typeof report !== "object" || Array.isArray(report))
    )
      throw Error("The embedded report is unreadable.");
    if (
      report &&
      Object.hasOwn(report, "schema_version") &&
      (!report.schema_version || !SUPPORTED_VERSIONS.has(report.schema_version))
    )
      throw Error("Unsupported embedded report schema version.");
    const rows = report?.sample_rows ?? [],
      cohorts = report?.cohorts ?? [];
    if (!Array.isArray(rows) || !Array.isArray(cohorts))
      throw Error("The snapshot sample pool or cohort list is invalid.");
    for (const cohort of cohorts) {
      if (
        !cohort ||
        !Array.isArray(cohort.filters) ||
        !Array.isArray(cohort.sample_indices) ||
        cohort.sample_indices.some(
          (i) => !Number.isSafeInteger(i) || i < 0 || i >= rows.length,
        ) ||
        new Set(cohort.sample_indices).size !== cohort.sample_indices.length
      )
        throw Error(
          "Invalid snapshot cohort membership: sample indices must be distinct integers within the embedded row pool.",
        );
    }
    if (
      report &&
      isRedacted(report) &&
      (report.sample_rows?.length ||
        report.comparisons?.some((c) => c.scatter?.length) ||
        Object.values(report.parity ?? {}).some((p) => p.points?.length))
    )
      throw Error(
        "This file contains sample records despite its redacted flag. Export it again.",
      );
    this.report = report;
    this.raw = raw;
    this.state = report?.captured_state ?? envelope.state ?? {};
    this.markdown =
      typeof envelope.markdown === "string" ? envelope.markdown : "";
    return report;
  }
}
