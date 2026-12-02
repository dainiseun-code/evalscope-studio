"""Check the release inputs. Building an sdist must not invoke Node."""

import json
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "editable":
            return
        static = Path(self.root, "src", "evalscope", "static")
        live = static / "live"
        try:
            manifest = json.loads((live / ".vite" / "manifest.json").read_text())
            entries = [entry for entry in manifest.values() if entry.get("isEntry")]
            if not entries or not (live / "index.html").is_file():
                raise ValueError("Live entry missing")
            for entry in entries:
                for name in [entry["file"], *entry.get("css", [])]:
                    if not (live / name).is_file():
                        raise ValueError(f"Missing Live asset: {name}")
            snapshot = (static / "snapshot.html").read_text()
            marker = '<script type="application/json" id="evalscope-snapshot">{}</script>'
            if snapshot.count(marker) != 1:
                raise ValueError("Snapshot slot missing")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "Frontend release assets incomplete. Run `npm --prefix frontend ci` "
                "and `npm --prefix frontend run build` in the source checkout."
            ) from exc
