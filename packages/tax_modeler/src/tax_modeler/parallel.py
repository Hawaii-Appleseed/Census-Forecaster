"""Run independent pieces of a model step at the same time, in order.

:func:`fork_map` is ``[fn(x) for x in items]`` spread over forked worker
processes. Results come back in the order of ``items`` whatever order the
workers finish in, so a step that collects them gives the same output as the
serial loop. Workers are forked, so ``fn`` may be a closure over large frames
(nothing is pickled on the way in; only results are pickled on the way back).
Where the platform cannot fork, or there is only one item, it runs serially.

The worker count is :func:`worker_limit`: the CPU count, capped by
``CF_MAX_WORKERS`` when set (so a runner that starts several steps at once,
``scripts/rerun_models.py``, can share the cores between them), and by the
memory available now divided by ``CF_WORKER_MEM_GB`` per worker (default 0.7),
so the chain cannot fork more workers than fit in RAM. The count never changes
a result: items are split and recombined in order whatever the worker count.

:func:`process_pool` is the pool for callers that submit picklable top-level
functions and do other work while they run (the scenario workers of
``chain/forecast_sb3125_enhanced.py``, the simulator's population build).

:func:`isolated` runs one call in a process of its own. Use it for a step that starts native threads (the Rust
extension's pool, BLAS) in a program that forks workers later: on macOS a child forked from a multi-threaded process
can die in malloc.
"""
from __future__ import annotations

import gc
import logging
import multiprocessing as mp
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_WORKER_MEM_GB = 0.7
_logged_limit: list[str] = []
_FORK_FN: list[Callable[[Any], Any]] = []


def _call(item: Any) -> Any:
    return _FORK_FN[-1](item)


def available_memory_bytes() -> int | None:
    """Memory a new process could use now without swapping, or None if unknown.

    Linux: ``MemAvailable``. macOS: free + inactive + speculative + purgeable
    pages from ``vm_stat`` (``os.sysconf`` has no ``SC_AVPHYS_PAGES`` there).
    """
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                m = re.search(r"MemAvailable:\s+(\d+) kB", f.read())
            return int(m.group(1)) * 1024 if m else None
        if sys.platform == "darwin":
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5, check=True).stdout
            page = int(re.search(r"page size of (\d+) bytes", out).group(1))
            pages = sum(int(re.search(rf"Pages {name}:\s+(\d+)", out).group(1))
                        for name in ("free", "inactive", "speculative", "purgeable"))
            return pages * page
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    return None


def _env_number(name: str, cast: Callable[[str], Any]) -> Any:
    """The positive number in environment variable ``name``, or None when unset or not one."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = cast(raw)
    except ValueError:
        return None
    return value if value > 0 and value == value and value != float("inf") else None


def worker_limit() -> int:
    """How many worker processes to run: the CPU count, capped by
    ``CF_MAX_WORKERS`` and by available memory / ``CF_WORKER_MEM_GB``
    (default 0.7) per worker. Never below 1."""
    limit = os.cpu_count() or 1
    cap = _env_number("CF_MAX_WORKERS", int)
    if cap is not None:
        limit = min(limit, cap)
    available = available_memory_bytes()
    if available is not None:
        per_worker = (_env_number("CF_WORKER_MEM_GB", float) or DEFAULT_WORKER_MEM_GB) * 2**30
        by_memory = int(available // per_worker)
        if by_memory < limit:
            msg = (f"workers limited to {max(1, by_memory)} by memory "
                   f"({available / 2**30:.1f} GB available, {per_worker / 2**30:.2f} GB per worker; "
                   f"{limit} by cpu/CF_MAX_WORKERS)")
            if msg not in _logged_limit:  # once per run (the figures rarely change)
                _logged_limit.append(msg)
                logger.warning(msg)
            limit = by_memory
    return max(1, limit)


def max_workers(n_items: int) -> int:
    return max(1, min(n_items, worker_limit()))


def _share_fallbacks() -> None:
    """Workers record fallbacks (``common.fallbacks``) to a file the parent reads; name one before they start."""
    from common import fallbacks

    if fallbacks.ENV not in os.environ:
        fallbacks.share_with_workers()


def fork_map(fn: Callable[[Any], Any], items: Iterable[Any]) -> list[Any]:
    items = list(items)
    workers = max_workers(len(items))
    if workers == 1 or "fork" not in mp.get_all_start_methods():
        return [fn(x) for x in items]
    _share_fallbacks()
    _FORK_FN.append(fn)
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            return list(pool.map(_call, items))
    finally:
        _FORK_FN.pop()


def process_pool(max_workers: int) -> ProcessPoolExecutor:
    """A ProcessPoolExecutor whose workers are forked where the platform can
    fork, so they start with this process's imports instead of importing
    pandas, numpy and the model again, and spawned (the default) elsewhere.
    The count is capped by :func:`worker_limit`. Submit to it inside :func:`forking`."""
    context = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None
    _share_fallbacks()
    return ProcessPoolExecutor(max_workers=max(1, min(max_workers, worker_limit())), mp_context=context)


def isolated(fn: Callable[..., Any], *args: Any) -> Any:
    """``fn(*args)`` in a freshly started (spawned, not forked) process, which ends with the call and takes its native
    threads and its memory with it. ``fn`` is a top-level function; it, its arguments and its result are pickled."""
    _share_fallbacks()
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        return pool.submit(fn, *args).result()


@contextmanager
def forking() -> Iterator[None]:
    """Freeze this process's objects while worker processes are forked.

    A forked worker shares the parent's memory until either writes to it, and
    the garbage collector writes to every object it scans: a worker's first
    full collection would copy the pages of every frame it inherited.
    ``gc.freeze`` moves them out of the collector's reach in the workers;
    this process unfreezes them once the workers exist. A fork-context
    ProcessPoolExecutor (Python 3.12+) starts all its workers on the first
    ``submit``, so wrap the submits.
    """
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()
