import type { Overview, StudioDataSource } from "./contracts";

async function json(path: string, init?: RequestInit) {
  const res = await fetch(path, init);
  if (!res.ok) throw Error(`Studio request failed (${res.status}). Reload to try again.`);
  return res.json();
}
export class LiveClient implements StudioDataSource {
  readonly mode = "Live";
  async load(): Promise<Overview | null> {
    const { dataset_version } = await json("/api/state");
    if (dataset_version == null) return null;
    return json("/api/overview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_version })
    });
  }
}
