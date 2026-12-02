import { useEffect, useState } from "react";
import { downloadBlob } from "../fileActions";
export { copyText } from "../fileActions";
import type { Chip, LiveActions, RequestBody, Routes } from "../api/liveTypes";
export function replaceChip(chips: Chip[], id: string, chip?: Chip) {
  return [...chips.filter((c) => c.id !== id), ...(chip ? [chip] : [])];
}
/** Never expose results for an earlier key, even during the debounce window. */
export function useQuery<K extends keyof Routes>(
  api: LiveActions,
  route: K,
  body: RequestBody | null,
  delay = 120,
) {
  const key = body ? JSON.stringify(body) : null;
  const [response, setResponse] = useState<{
    key: string;
    data?: Routes[K];
    error?: string;
  }>();
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api
        .post(route, JSON.parse(key), controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) setResponse({ key, data });
        })
        .catch((e) => {
          if (!controller.signal.aborted)
            setResponse({ key, error: String(e.message ?? e) });
        });
    }, delay);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [api, route, key, delay]);
  return response && response.key === key
    ? response
    : { data: undefined, error: undefined };
}
export async function saveFile(
  api: LiveActions,
  route: "export/rows" | "export/snapshot",
  body: RequestBody,
) {
  const { blob, filename } = await api.download(route, body);
  downloadBlob(blob, filename);
}
