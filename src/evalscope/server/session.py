"""Atomic, versioned datasets. A reader holds its version object until it returns."""

from __future__ import annotations

import sys
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from concurrent.futures import Future
from typing import TypeVar, cast

import numpy as np
import polars as pl
from pydantic import BaseModel

from ..config import EvalConfig
from ..evaluation import AnalysisContext, prepare_context
from ..loader import AlignedDataset
from ..metrics.thresholds import prepare_scores
from ..models import OperatingPoint, SliceRun

T = TypeVar("T")


class DatasetChanged(ValueError):
    """No dataset, or the caller's pinned version is no longer current."""


def _cost(value: object, seen: set[int]) -> int:
    """Conservative byte accounting for cached public data and private decision masks."""
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, AnalysisContext):
        return sum(mask.nbytes for mask in value.masks.values()) + 4096
    if isinstance(value, np.ndarray):
        return value.nbytes + 96
    if isinstance(value, pl.DataFrame | pl.Series):
        return int(value.estimated_size()) + 128
    extra = 0
    if isinstance(value, BaseModel):
        extra = _cost(value.__dict__, seen)
        ctx = getattr(value, "_context", None)
        if ctx is not None:
            extra += _cost(ctx, seen)
    elif isinstance(value, dict):
        extra = sum(_cost(k, seen) + _cost(v, seen) for k, v in value.items())
    elif isinstance(value, list | tuple):
        extra = sum(_cost(v, seen) for v in value)
    return sys.getsizeof(value) + extra


class LoadedDataset:
    def __init__(
        self, dataset: AlignedDataset, config: EvalConfig, max_entries: int, max_bytes: int
    ) -> None:
        self.version = uuid.uuid4().hex
        self.dataset = dataset
        self.config = config
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._bytes = 0
        self._cache: OrderedDict[tuple[str, Hashable], tuple[object, int]] = OrderedDict()
        self._pending: dict[tuple[str, Hashable], Future[object]] = {}
        self._runs: OrderedDict[tuple[Hashable, Hashable], tuple[SliceRun, int]] = OrderedDict()
        self._run_bytes = 0
        self._lock = threading.Lock()
        self._rankings = {
            m.name: prepare_scores(dataset.y, dataset.scores[m.name], dataset.ordinals)
            for m in dataset.metadata.models
            if m.kind == "prob"
        }

    def cached(self, namespace: str, semantic_key: Hashable, fn: Callable[[], T]) -> T:
        """Single-flight: share identical in-progress work, never retain failures."""
        key = (namespace, semantic_key)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return cast(T, self._cache[key][0])
            pending = self._pending.get(key)
            owner = pending is None
            if pending is None:
                pending = self._pending[key] = Future()
        if not owner:
            return cast(T, pending.result())
        try:
            value = fn()
            size = _cost(value, set())
        except BaseException as exc:
            with self._lock:
                pending.set_exception(exc)
                del self._pending[key]
            raise
        with self._lock:
            if size <= self._max_bytes:
                self._cache[key] = (value, size)
                self._bytes += size
                while len(self._cache) > self._max_entries or self._bytes > self._max_bytes:
                    _, (_, dropped) = self._cache.popitem(last=False)
                    self._bytes -= dropped
            pending.set_result(value)
            del self._pending[key]
        return value

    def context(
        self, config: EvalConfig | None = None, points: Mapping[str, OperatingPoint] | None = None
    ) -> AnalysisContext:
        cfg = config or self.config
        key = (
            cfg.model_dump_json(),
            tuple((k, v.model_dump_json()) for k, v in sorted((points or {}).items())),
        )
        return self.cached(
            "context",
            key,
            lambda: prepare_context(self.dataset, cfg, points, prepared=self._rankings),
        )

    @staticmethod
    def _capture_signature(context: AnalysisContext, retuned: bool) -> Hashable:
        settings = context.config.model_dump_json(
            exclude={
                "default_pair",
                "active_model",
                "slice_lens",
                "target_class",
                "max_sample_rows",
                "no_samples",
            }
        )
        points = tuple((k, p.model_dump_json()) for k, p in sorted(context.points.items()))
        return settings, points, retuned

    def remember_run(self, context: AnalysisContext, run: SliceRun, retuned: bool) -> None:
        key = (
            self._capture_signature(context, retuned),
            (
                run.model,
                run.lens,
                run.pair,
                run.target_class,
            ),
        )
        with self._lock:
            if key in self._runs:
                self._runs.move_to_end(key)
                return
            size = _cost(run, set())
            self._runs[key] = (run, size)
            self._run_bytes += size
            while self._runs and (self._run_bytes > self._max_bytes // 4 or len(self._runs) > 256):
                _, (_, dropped) = self._runs.popitem(last=False)
                self._run_bytes -= dropped

    def saved_runs(self, context: AnalysisContext, retuned: bool) -> tuple[SliceRun, ...]:
        sig = self._capture_signature(context, retuned)
        with self._lock:
            return tuple(run for (k, _), (run, _) in self._runs.items() if k == sig)


class DatasetSession:
    def __init__(
        self,
        dataset: AlignedDataset | None = None,
        config: EvalConfig | None = None,
        *,
        max_entries: int = 24,
        max_bytes: int = 96 * 1024**2,
    ) -> None:
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("Session cache bounds must be positive")
        self._lock = threading.Lock()
        self._current: LoadedDataset | None = None
        self._config = (config or EvalConfig()).model_copy(
            update={"active_model": None, "default_pair": None}
        )
        self._limits = (max_entries, max_bytes)
        if dataset is not None:
            self.replace(dataset, config)

    @property
    def current(self) -> LoadedDataset | None:
        with self._lock:
            return self._current

    @property
    def dataset_version(self) -> str | None:
        view = self.current
        return view.version if view else None

    def pin(self, dataset_version: str | None) -> LoadedDataset:
        view = self.current
        if view is None or view.version != dataset_version:
            raise DatasetChanged("No current dataset at that version. Refresh /api/state.")
        return view

    def replace(self, dataset: AlignedDataset, config: EvalConfig | None = None) -> LoadedDataset:
        replacement = LoadedDataset(dataset, config or self._config, *self._limits)
        replacement.context()  # validate settings before acquiring the write lock
        with self._lock:
            self._current = replacement
        return replacement

    def ensure_current(self, view: LoadedDataset) -> None:
        if self.current is not view:
            raise DatasetChanged("Dataset replaced while computing. Refresh /api/state.")
