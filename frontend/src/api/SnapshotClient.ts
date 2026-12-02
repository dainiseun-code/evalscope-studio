import type { Overview, StudioDataSource } from "./contracts";

export class SnapshotClient implements StudioDataSource {
  readonly mode = "Snapshot";
  constructor(private readonly read = () => document.getElementById("evalscope-snapshot")?.textContent) {}
  async load(): Promise<Overview | null> {
    let envelope;
    try { envelope = JSON.parse(this.read() ?? ""); }
    catch { throw Error("The embedded snapshot is missing or unreadable."); }
    if (!envelope || typeof envelope !== "object" || Array.isArray(envelope))
      throw Error("The embedded snapshot is not a report.");
    if (envelope.schema_version !== "1.0" && Object.keys(envelope).length)
      throw Error("Unsupported snapshot version. Open a schema 1.0 report.");
    return envelope.report ?? null;
  }
}
