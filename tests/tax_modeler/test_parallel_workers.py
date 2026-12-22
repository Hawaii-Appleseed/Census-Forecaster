"""tax_modeler.parallel.worker_limit: CPU count, CF_MAX_WORKERS and available memory / CF_WORKER_MEM_GB."""
from __future__ import annotations

import logging
import os

import pytest
from tax_modeler import parallel

GB = 2**30


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("CF_MAX_WORKERS", raising=False)
    monkeypatch.delenv("CF_WORKER_MEM_GB", raising=False)
    monkeypatch.setattr(parallel, "_logged_limit", [])


def _machine(monkeypatch, cpus, mem_gb):
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: None if mem_gb is None else int(mem_gb * GB))


def test_cpu_limited(monkeypatch):
    _machine(monkeypatch, 8, 64)
    assert parallel.worker_limit() == 8
    assert parallel.max_workers(3) == 3


def test_memory_limited_and_logged_once(monkeypatch, caplog):
    _machine(monkeypatch, 8, 2.9)  # 2.9 / 0.7 = 4.1
    with caplog.at_level(logging.WARNING, logger=parallel.logger.name):
        assert parallel.worker_limit() == 4
        assert parallel.worker_limit() == 4
    assert len([r for r in caplog.records if "limited to 4 by memory" in r.getMessage()]) == 1


def test_worker_size_from_env(monkeypatch):
    _machine(monkeypatch, 8, 6)
    monkeypatch.setenv("CF_WORKER_MEM_GB", "2")
    assert parallel.worker_limit() == 3


def test_explicit_cap_wins_as_upper_bound(monkeypatch):
    _machine(monkeypatch, 8, 64)
    monkeypatch.setenv("CF_MAX_WORKERS", "2")
    assert parallel.worker_limit() == 2
    _machine(monkeypatch, 8, 1.5)  # memory allows 2, cap 5: memory still binds
    monkeypatch.setenv("CF_MAX_WORKERS", "5")
    assert parallel.worker_limit() == 2
    monkeypatch.setenv("CF_MAX_WORKERS", "99")  # never above the cpu count
    _machine(monkeypatch, 8, 64)
    assert parallel.worker_limit() == 8


def test_never_below_one(monkeypatch):
    _machine(monkeypatch, 8, 0.1)
    assert parallel.worker_limit() == 1
    assert parallel.max_workers(0) == 1


def test_unknown_memory_is_no_limit(monkeypatch):
    _machine(monkeypatch, 6, None)
    assert parallel.worker_limit() == 6


@pytest.mark.parametrize("bad", ["abc", "0", "-3", "nan", "inf", " "])
def test_bad_env_values_ignored(monkeypatch, bad):
    _machine(monkeypatch, 8, 64)
    monkeypatch.setenv("CF_MAX_WORKERS", bad)
    monkeypatch.setenv("CF_WORKER_MEM_GB", bad)
    assert parallel.worker_limit() == 8


def test_process_pool_is_capped(monkeypatch):
    _machine(monkeypatch, 8, 1.5)
    pool = parallel.process_pool(6)
    try:
        assert pool._max_workers == 2
    finally:
        pool.shutdown()


def test_isolated_runs_in_another_process_and_returns_the_result():
    assert parallel.isolated(divmod, 17, 5) == (3, 2)
    assert parallel.isolated(os.getpid) != os.getpid()
    with pytest.raises(ZeroDivisionError):
        parallel.isolated(divmod, 1, 0)


def test_available_memory_on_this_machine_is_plausible():
    got = parallel.available_memory_bytes()
    assert got is None or 0 < got < 4096 * GB


def test_vm_stat_parsing(monkeypatch):
    out = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:      100.\n"
           "Pages active:    999.\nPages inactive:  200.\nPages speculative: 50.\nPages purgeable:  10.\n")
    monkeypatch.setattr(parallel.sys, "platform", "darwin")
    monkeypatch.setattr(parallel.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": out})())
    assert parallel.available_memory_bytes() == 360 * 16384
