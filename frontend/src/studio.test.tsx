import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, test, vi } from "vitest";
import { LiveClient } from "./api/LiveClient";
import { SnapshotClient } from "./api/SnapshotClient";
import { ConfusionMatrix } from "./ConfusionMatrix";

const counts = { TP: 2, FN: 1, FP: 1, TN: 2 };
const report = { metadata: { row_count: 6 }, confusions: { A: counts } };
afterEach(() => vi.unstubAllGlobals());

test("adapters agree on counts and bind the live request to a dataset version", async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ dataset_version: "demo" }))
    .mockResolvedValueOnce(Response.json(report));
  vi.stubGlobal("fetch", fetch);
  const captured = new SnapshotClient(() =>
    JSON.stringify({ schema_version: "1.0", report }),
  );
  expect(await captured.load()).toEqual(report);
  expect(fetch).not.toHaveBeenCalled();
  expect(await new LiveClient().load()).toEqual(report);
  expect(fetch.mock.calls[1]).toEqual([
    "/api/overview",
    expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ dataset_version: "demo" }),
    }),
  ]);
});

test("unloaded studio opens setup without requesting an overview", async () => {
  const fetch = vi
    .fn()
    .mockResolvedValue(
      Response.json({ dataset_version: null, metadata: null }),
    );
  vi.stubGlobal("fetch", fetch);
  expect(await new LiveClient().load()).toBeNull();
  expect(fetch).toHaveBeenCalledTimes(1);
});

test("empty, corrupt and unsupported snapshots are distinct", async () => {
  expect(await new SnapshotClient(() => "{}").load()).toBeNull();
  await expect(new SnapshotClient(() => "{").load()).rejects.toThrow(
    "unreadable",
  );
  await expect(
    new SnapshotClient(() => '{"schema_version":"3.0"}').load(),
  ).rejects.toThrow("Unsupported");
});
test("explicit unsupported nested report versions fail even under a supported envelope", async () => {
  const read = (report: unknown) =>
    new SnapshotClient(() =>
      JSON.stringify({ schema_version: "1.0", report }),
    ).load();
  await expect(read({ schema_version: "9.0" })).rejects.toThrow(
    /Unsupported embedded report schema version/,
  );
  await expect(read({})).resolves.toEqual({});
});
test.each([[1], [-1], [0.5], ["0"], [0, 0]])(
  "invalid snapshot membership is rejected rather than silently filtered (%j)",
  async (...indices) => {
    const client = new SnapshotClient(() =>
      JSON.stringify({
        schema_version: "1.0",
        report: {
          sample_rows: [{ id: "r1" }],
          cohorts: [{ total: 1, filters: [], sample_indices: indices }],
        },
      }),
    );
    await expect(client.load()).rejects.toThrow(
      /Invalid snapshot cohort membership/,
    );
  },
);

test("matrix renders named controls, headers and a population denominator", () => {
  const html = renderToStaticMarkup(
    <ConfusionMatrix model="A" counts={counts} />,
  );
  expect(html).toContain("6 evaluated rows");
  expect(html).toContain('aria-label="A: False negatives, 1 rows"');
  expect(html.match(/scope="row"/g)).toHaveLength(2);
  expect(html.match(/<button/g)).toHaveLength(4);
  expect(
    renderToStaticMarkup(<ConfusionMatrix model="A" counts={{}} />),
  ).toContain("Population size unavailable");
});
