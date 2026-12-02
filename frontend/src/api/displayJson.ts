import { parse } from "lossless-json";
/** Unsafe integer tokens stay decimal strings for display, while safe numeric
 * scores, counts and settings stay numbers. Downloads use original typed data. */
export function parseDisplayJSON<T>(text: string): T {
  return parse(text, null, (token) => {
    const n = Number(token);
    return !Number.isSafeInteger(n) && /^-?\d+$/.test(token) ? token : n;
  }) as T;
}
