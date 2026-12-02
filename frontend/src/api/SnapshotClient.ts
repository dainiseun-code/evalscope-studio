import type { Overview, StudioDataSource } from "./contracts";
import type { SavedFilter, SnapshotState } from "./snapshotTypes";
import { isRedacted, resolveCohort } from "./snapshotCohorts";
import { parse, stringify } from "lossless-json";

type Envelope = {
  schema_version?: string;
  report?: Overview | null;
  state?: SnapshotState;
  markdown?: string;
};
/** Display unsafe integer tokens as decimal strings, never rounded doubles.
 * Other numeric chart quantities remain JS numbers. */
function displayNumber(token: string) {
  const number = Number(token);
  return !Number.isSafeInteger(number) && /^-?\d+$/.test(token)
    ? token
    : number;
}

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
      envelope = parse(raw, null, displayNumber) as Envelope;
    } catch {
      throw Error("The embedded snapshot is missing or unreadable.");
    }
    if (!envelope || typeof envelope !== "object" || Array.isArray(envelope))
      throw Error("The embedded snapshot is not a report.");
    if (envelope.schema_version !== "1.0" && Object.keys(envelope).length)
      throw Error("Unsupported snapshot version. Open a schema 1.0 report.");
    const report: Overview | null = envelope.report ?? null;
    if (
      report !== null &&
      (typeof report !== "object" || Array.isArray(report))
    )
      throw Error("The embedded report is unreadable.");
    if (
      report &&
      isRedacted(report) &&
      (report.sample_rows?.length ||
        report.comparisons?.some((c) => c.scatter?.length))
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
