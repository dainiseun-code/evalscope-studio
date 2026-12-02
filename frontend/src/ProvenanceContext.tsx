import type { DatasetMetadata, UpstreamSummary } from "./api/contracts";

const reminder = "Use held-out or out-of-fold predictions for evaluation.";
const verdict = { pass: "Pass", warn: "Warn", fail: "Fail", unavailable: "Upstream report unavailable" };
function UpstreamBadge({ audit }: { audit: UpstreamSummary }) {
  const counts = Object.entries(audit.counts ?? {});
  const findings = counts.map(([key, value]) => `${key.replaceAll("_", " ")}: ${value.toLocaleString()}`).join(" · ");
  const detail = [
    `Split audit${audit.tool_version ? ` (splitlint ${audit.tool_version})` : ""}${audit.schema_version ? ` · Schema ${audit.schema_version}` : ""}`,
    findings || "No check counts supplied.",
    audit.reason
  ].filter(Boolean).join(". ");
  return <details className="audit">
    <summary title={detail}>splitlint: {verdict[audit.status] ?? verdict.unavailable}</summary>
    <p>{detail}</p>
  </details>;
}

export function ProvenanceContext({ metadata }: { metadata?: DatasetMetadata | null }) {
  const note = metadata?.provenance_note?.trim();
  return <aside className="provenance" aria-label="Prediction provenance">
    <p>{reminder}{note && note !== reminder && <> {note}</>}</p>
    {metadata?.upstream && <UpstreamBadge audit={metadata.upstream} />}
  </aside>;
}
