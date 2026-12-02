import type { Overview, StudioDataSource } from "./contracts";
import type { LiveActions, RequestBody, Routes } from "./liveTypes";
import { parseDisplayJSON } from "./displayJson";

export class LiveClient implements StudioDataSource, LiveActions {
  readonly mode = "Live";
  readonly live = this;
  version: string | null = null;
  constructor(
    readonly token = typeof document === "undefined"
      ? ""
      : (document.querySelector<HTMLMetaElement>('meta[name="evalscope-token"]')
          ?.content ?? ""),
  ) {}
  private async response(
    route: string,
    body?: RequestBody,
    signal?: AbortSignal,
  ) {
    const res = await fetch(`/api/${route}`, {
      method: body ? "POST" : "GET",
      signal,
      headers: {
        ...(body ? { "Content-Type": "application/json" } : {}),
        "X-EvalScope-Token": this.token,
      },
      ...(body ? { body: JSON.stringify(body) } : {}),
    });
    if (!res.ok) {
      const raw = await res.text();
      let message = raw;
      try {
        const detail = JSON.parse(raw).detail;
        message =
          typeof detail === "string"
            ? detail
            : Array.isArray(detail)
              ? detail
                  .map(
                    (d) =>
                      `${d.loc?.slice(1).join(".") ?? "Request"}: ${d.msg}`,
                  )
                  .join("; ")
              : raw;
      } catch {
        /* plain text */
      }
      throw Error(
        `${res.status}: ${message || res.statusText}${res.status === 409 ? " Reload the dataset state to continue." : ""}`,
      );
    }
    return res;
  }
  async load(): Promise<Overview | null> {
    const state = await (await this.response("state")).json();
    this.version = state.dataset_version;
    if (this.version == null) return null;
    return this.post("overview", { dataset_version: this.version });
  }
  async post<K extends keyof Routes>(
    route: K,
    body: RequestBody,
    signal?: AbortSignal,
  ): Promise<Routes[K]> {
    const res = await this.response(route, body, signal);
    return route === "rows"
      ? parseDisplayJSON<Routes[K]>(await res.text())
      : res.json();
  }
  async download(route: "export/rows" | "export/snapshot", body: RequestBody) {
    const res = await this.response(route, body);
    return {
      blob: await res.blob(),
      filename:
        res.headers
          .get("content-disposition")
          ?.match(/filename="([^"]+)"/i)?.[1] ??
        `evalscope.${body.format === "markdown" ? "md" : body.format}`,
    };
  }
}
