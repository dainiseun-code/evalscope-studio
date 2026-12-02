import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { ProvenanceContext } from "./ProvenanceContext";

const reminder = "Use held-out or out-of-fold predictions for evaluation.";
test("setup and reports without an audit show the reminder, never a verdict", () => {
  for (const metadata of [null, { upstream: null, provenance_note: reminder }]) {
    const html = renderToStaticMarkup(<ProvenanceContext metadata={metadata} />);
    expect(html.split(reminder)).toHaveLength(2);
    expect(html).not.toContain("<details");
    expect(html).not.toContain("Pass");
  }
});
test.each(["pass", "warn", "fail", "unavailable"] as const)("shows %s without replacing provenance", status => {
  const html = renderToStaticMarkup(<ProvenanceContext metadata={{
    provenance_note: "Validation fold 3.",
    upstream: { status, schema_version: "1.0", tool_version: "1.2", counts: { potential_risk: 1, not_run: 0 },
      reason: status === "unavailable" ? "Unreadable <file>" : null }
  }} />);
  expect(html).toContain(reminder);
  expect(html).toContain("Validation fold 3.");
  expect(html).toContain(`splitlint: ${status === "unavailable" ? "Upstream report unavailable" : status[0].toUpperCase() + status.slice(1)}`);
  expect(html).toContain('<summary title="Split audit (splitlint 1.2) · Schema 1.0.');
  expect(html).toContain("<p>Split audit (splitlint 1.2) · Schema 1.0. potential risk: 1 · not run: 0");
  if (status === "unavailable") expect(html).toContain("Unreadable &lt;file&gt;</p>");
});
