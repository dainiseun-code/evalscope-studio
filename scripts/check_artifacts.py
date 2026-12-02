"""Compare release assets in both archives to the files that passed frontend QA."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import zipfile
from pathlib import Path


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sdist", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "src/evalscope/static"
    expected = {
        p.relative_to(root).as_posix(): digest(p.read_bytes())
        for p in root.rglob("*")
        if p.is_file()
    }
    if not {"live/index.html", "live/.vite/manifest.json", "snapshot.html"} <= set(expected):
        raise SystemExit("Both built entries and Live manifest are required")
    with zipfile.ZipFile(args.wheel) as z:
        wheel = {
            name.removeprefix("evalscope/static/"): digest(z.read(name))
            for name in z.namelist()
            if name.startswith("evalscope/static/") and not name.endswith("/")
        }
    sdist = {}
    with tarfile.open(args.sdist, "r:gz") as archive:
        for member in archive.getmembers():
            prefix = "/src/evalscope/static/"
            if prefix in member.name and member.isfile():
                stream = archive.extractfile(member)
                if stream is not None:
                    sdist[member.name.split(prefix, 1)[1]] = digest(stream.read())
    for kind, entries in (("wheel", wheel), ("sdist", sdist)):
        if entries != expected:
            raise SystemExit(f"{kind} static files differ from the tested build")
        print(f"{kind}: all {len(entries)} static assets match SHA-256")


if __name__ == "__main__":
    main()
