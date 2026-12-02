import { readFileSync, accessSync } from "node:fs";
import { gzipSync } from "node:zlib";

const output = "../src/evalscope/static";
const live = readFileSync(`${output}/live/index.html`, "utf8");
const manifest = JSON.parse(
  readFileSync(`${output}/live/.vite/manifest.json`, "utf8"),
);
const entry = manifest["index.html"];
for (const asset of [entry.file, ...entry.css]) {
  accessSync(`${output}/live/${asset}`);
  if (!live.includes(`"/${asset}"`))
    throw Error(`Missing live asset reference: ${asset}`);
}
const html = readFileSync(`${output}/snapshot.html`, "utf8");
const marker =
  '<script type="application/json" id="evalscope-snapshot">{}</script>';
if (html.split(marker).length !== 2)
  throw Error("Snapshot must contain exactly one injection marker.");
if (
  /<script\b[^>]*\bsrc=|<link\b[^>]*\bhref=(?!["']data:)|\/api\/(?:state|overview|dataset|threshold|export|\$\{)|X-EvalScope-Token|meta\[name=.evalscope-token/i.test(
    html,
  )
)
  throw Error("Snapshot contains an external asset or live client.");
console.log(
  `Empty snapshot: ${Buffer.byteLength(html)} bytes raw, ${gzipSync(html).length} bytes gzip.`,
);
