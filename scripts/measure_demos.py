"""Measure complete default demo snapshots, including their embedded evidence."""

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from evalscope import evaluate
from evalscope.demos import preset_inputs


def main() -> None:
    print("preset            rows     HTML bytes   gzip bytes (level 6)")
    with TemporaryDirectory(prefix="evalscope-size-") as folder:
        for name in ("credit-showdown", "imbalanced-fraud"):
            frame, mapping = preset_inputs(name)
            destination = Path(folder) / f"{name}.html"
            evaluate(frame, **mapping).to_html(destination)
            html = destination.read_bytes()
            compressed = gzip.compress(html, compresslevel=6, mtime=0)
            print(f"{name:<17} {frame.height:>6,}   {len(html):>10,}   {len(compressed):>10,}")


if __name__ == "__main__":
    main()
