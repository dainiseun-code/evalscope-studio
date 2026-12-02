"""Owned, bounded temporary files for the Live inspect → load workflow."""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from typing import BinaryIO

MAX_UPLOAD_BYTES = 128 * 1024 * 1024
_COPY_CHUNK = 1024 * 1024


@dataclass
class _Upload:
    path: Path
    size: int
    expires_at: float
    name: str
    readers: int = 0
    discarded: bool = False


class UploadStore:
    """Lease opaque handles within a private temporary directory."""

    def __init__(
        self,
        *,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        max_store_bytes: int = 4 * MAX_UPLOAD_BYTES,
        max_uploads: int = 16,
        ttl_seconds: float = 1800,
    ) -> None:
        if max_upload_bytes < 1 or max_store_bytes < 1 or max_uploads < 1 or ttl_seconds <= 0:
            raise ValueError("Upload limits and expiry must be positive.")
        self.max_upload_bytes = max_upload_bytes
        self._max_store_bytes = max_store_bytes
        self._max_uploads = max_uploads
        self._ttl = ttl_seconds
        self._directory = TemporaryDirectory(prefix="evalscope-uploads-")
        self._uploads: dict[str, _Upload] = {}
        self._pending: dict[str, int] = {}
        self._lock = Lock()
        self._closed = False

    def _purge(self) -> None:
        now = monotonic()
        for handle, entry in list(self._uploads.items()):
            if not entry.readers and (entry.discarded or entry.expires_at <= now):
                entry.path.unlink(missing_ok=True)
                del self._uploads[handle]

    def _maybe_cleanup(self) -> None:
        if self._closed and not self._uploads and not self._pending:
            self._directory.cleanup()

    def store(self, stream: BinaryIO, filename: str, *, size: int | None = None) -> str:
        suffix = Path(filename).suffix.lower()
        if suffix not in (".csv", ".parquet"):
            raise ValueError("Choose a CSV or Parquet file.")
        reserved = self.max_upload_bytes if size is None else size
        if not 0 < reserved <= self.max_upload_bytes:
            raise ValueError("Upload is empty or exceeds the size limit.")
        with self._lock:
            if self._closed:
                raise ValueError("Upload store is closed.")
            self._purge()
            used = sum(e.size for e in self._uploads.values()) + sum(self._pending.values())
            if (
                used + reserved > self._max_store_bytes
                or len(self._uploads) + len(self._pending) >= self._max_uploads
            ):
                raise ValueError("Upload storage limit reached; try an explicit local path.")
            handle = secrets.token_urlsafe(24)
            while handle in self._uploads or handle in self._pending:
                handle = secrets.token_urlsafe(24)
            self._pending[handle] = reserved
        path = Path(self._directory.name, f"{handle}{suffix}")
        committed = False
        created = False
        try:
            total = 0
            stream.seek(0)
            with path.open("xb") as output:
                created = True
                while chunk := stream.read(_COPY_CHUNK):
                    total += len(chunk)
                    if total > reserved:
                        raise ValueError("Upload exceeded its allocated size.")
                    output.write(chunk)
            if total == 0:
                raise ValueError("Uploaded file is empty.")
            with self._lock:
                if self._closed:
                    raise ValueError("Upload store is closed.")
                self._uploads[handle] = _Upload(
                    path, total, monotonic() + self._ttl, Path(filename).name
                )
                committed = True
            return handle
        finally:
            with self._lock:
                if created and not committed:
                    path.unlink(missing_ok=True)
                del self._pending[handle]
                self._maybe_cleanup()

    @contextmanager
    def lease(self, handle: str) -> Iterator[Path]:
        with self._lock:
            self._purge()
            entry = self._uploads.get(handle)
            if self._closed or entry is None or entry.discarded or entry.expires_at <= monotonic():
                raise ValueError("Unknown or expired upload handle; inspect the file again.")
            entry.readers += 1
            entry.expires_at = monotonic() + self._ttl
        try:
            yield entry.path
        finally:
            with self._lock:
                entry.readers -= 1
                self._purge()
                self._maybe_cleanup()

    def discard(self, handle: str) -> None:
        with self._lock:
            entry = self._uploads.get(handle)
            if entry is not None:
                entry.discarded = True
                self._purge()
            self._maybe_cleanup()

    def display_name(self, handle: str) -> str:
        with self._lock:
            return self._uploads[handle].name

    def close(self) -> None:
        """Remove owned uploads; in-use files survive until their lease ends."""
        with self._lock:
            self._closed = True
            for entry in self._uploads.values():
                entry.discarded = True
            self._purge()
            self._maybe_cleanup()
