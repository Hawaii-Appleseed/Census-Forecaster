"""The ``CF_UNITS_ENGINE`` switch, its fallbacks and its place in the units-cache key. None of it needs the extension."""
from __future__ import annotations

import logging
import types
from pathlib import Path

import pandas as pd
import pytest
from tax_modeler import rust_ext
from tax_modeler.units import rust_engine
from tax_modeler.units.constructor import TaxUnitConstructor

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _fixture():
    return (pd.read_parquet(FIXTURES / "synthetic_pums_persons.parquet"),
            pd.read_parquet(FIXTURES / "synthetic_pums_households.parquet"))


def _built_from(source_hash):
    return lambda: types.SimpleNamespace(SOURCE_HASH=source_hash)


def test_rust_is_the_default_engine_and_python_the_quiet_fallback(monkeypatch, caplog):
    monkeypatch.delenv("CF_UNITS_ENGINE", raising=False)
    monkeypatch.setattr(rust_engine, "extension", _built_from(rust_ext.source_hash()))
    assert rust_engine.requested_engine() == rust_engine.resolve_engine() == "rust"
    monkeypatch.setattr(rust_engine, "extension", lambda: None)
    monkeypatch.setattr(rust_engine, "_warned", set())
    with caplog.at_level(logging.INFO, logger=rust_engine.logger.name):
        assert rust_engine.resolve_engine() == "python"
    assert [r.levelno for r in caplog.records if "not installed" in r.getMessage()] == [logging.INFO]
    p, h = _fixture()
    ctor = TaxUnitConstructor(p, h, use_soi_calibration=False, progress_bar=False)
    ctor.create_rule_based_units(parallel=False)
    assert ctor.engine_used == "python"


def test_a_build_from_other_sources_is_not_used(monkeypatch, caplog):
    monkeypatch.delenv("CF_UNITS_ENGINE", raising=False)
    monkeypatch.setattr(rust_engine, "_warned", set())
    for ext in (_built_from("another hash"), lambda: types.SimpleNamespace()):      # an old build, one without the stamp
        monkeypatch.setattr(rust_engine, "extension", ext)
        with caplog.at_level(logging.INFO, logger=rust_engine.logger.name):
            assert rust_engine.resolve_engine() == "python"
    assert sum("other sources" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING) == 1


def test_an_unknown_engine_is_an_error(monkeypatch):
    monkeypatch.setenv("CF_UNITS_ENGINE", "fortran")
    with pytest.raises(ValueError, match="CF_UNITS_ENGINE"):
        rust_engine.resolve_engine()


def test_a_missing_extension_falls_back_to_python_with_one_warning(monkeypatch, caplog):
    monkeypatch.setenv("CF_UNITS_ENGINE", "rust")
    monkeypatch.setattr(rust_engine, "extension", lambda: None)
    monkeypatch.setattr(rust_engine, "_warned", set())
    p, h = _fixture()
    with caplog.at_level(logging.WARNING, logger=rust_engine.logger.name):
        for _ in range(2):
            ctor = TaxUnitConstructor(p.copy(), h.copy(), use_soi_calibration=False, progress_bar=False)
            ctor.create_rule_based_units(parallel=False)
            assert ctor.engine_used == "python"
    assert sum("units_rs extension is not installed" in r.getMessage() for r in caplog.records) == 1


def test_inputs_the_port_does_not_read_run_on_python(monkeypatch):
    p, h = _fixture()
    ctor = TaxUnitConstructor(p, h, use_soi_calibration=False, progress_bar=False, claimant_assignment="legacy")
    assert "claimant_assignment" in rust_engine.unsupported_reason(ctor)
    p["AGEP"] = p["AGEP"].astype("float32")
    ctor = TaxUnitConstructor(p, h, use_soi_calibration=False, progress_bar=False)
    assert "AGEP" in rust_engine.unsupported_reason(ctor)


def test_the_engine_is_in_the_units_cache_key(monkeypatch):
    from tax_modeler import artifacts

    monkeypatch.setattr(rust_engine, "extension", _built_from(rust_ext.source_hash()))   # as if installed; only the key is read
    try:
        monkeypatch.delenv("CF_UNITS_ENGINE", raising=False)
        artifacts.construction_code_key.cache_clear()
        default = artifacts.construction_code_key()
        monkeypatch.setenv("CF_UNITS_ENGINE", "python")
        artifacts.construction_code_key.cache_clear()
        assert artifacts.construction_code_key() != default
        monkeypatch.setenv("CF_UNITS_ENGINE", "rust")
        artifacts.construction_code_key.cache_clear()
        assert artifacts.construction_code_key() == default   # rust, spelled out or not
    finally:
        artifacts.construction_code_key.cache_clear()
