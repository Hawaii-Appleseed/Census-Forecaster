"""The Rust engine for the per-household tax-unit rules (``packages/units_rs``).

``CF_UNITS_ENGINE=python|rust`` picks who runs the rules of :class:`~tax_modeler.units.constructor.TaxUnitConstructor`
(default ``rust``). Both produce the same units, down to the dtypes and the object columns; the Python engine is
the reference and the Rust one is checked against it (``tests/tax_modeler/units/test_rust_engine.py``). Rust takes
the households, grouped and sorted exactly as the Python batches are, runs :mod:`units_rs` on a rayon thread pool in
this process (no fork), and returns the units as column arrays in household order. Everything around the rules stays
in Python: input validation, preprocessing, the dtype optimisation, the overcounting fixes and the tenure and rent merges.

The extension is optional. If ``units_rs`` is not installed, or was built from other sources than the checkout's
(:mod:`tax_modeler.rust_ext`), Python runs, and the log says so once. So does a constructor whose inputs the port does not read the way Python does (see :func:`unsupported_reason`).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tax_modeler import rust_ext

logger = logging.getLogger(__name__)

ENGINE_ENV = "CF_UNITS_ENGINE"  # (also spelled out where it is read: tests/test_fingerprint.py greps for it)
ENGINES = ("python", "rust")

_warned: set[str] = set()


def _warn_once(msg: str, *, warn: bool = True) -> None:
    if msg not in _warned:
        _warned.add(msg)
        logger.log(logging.WARNING if warn else logging.INFO, msg)


def requested_engine() -> str:
    """The engine ``CF_UNITS_ENGINE`` names (``rust`` when unset); anything else is an error."""
    value = os.environ.get("CF_UNITS_ENGINE", "").strip().lower() or "rust"
    if value not in ENGINES:
        raise ValueError(f"{ENGINE_ENV} must be one of {ENGINES}, got {value!r}")
    return value


def extension():
    """The compiled ``units_rs`` module, or None if it is not installed."""
    try:
        import units_rs
    except ImportError:
        return None
    return units_rs


def resolve_engine() -> str:
    """The engine that will run: the requested one, or ``python`` when the extension is missing or was built from other
    sources. That is said once: as a warning if ``rust`` was asked for by name or the build is out of date."""
    engine = requested_engine()
    if engine == "rust":
        ext = extension()
        why = rust_ext.problem(ext)
        if why is not None:
            named = bool(os.environ.get("CF_UNITS_ENGINE", "").strip())
            _warn_once(f"{ENGINE_ENV}=rust: {why}; using the python engine", warn=named or ext is not None)
            return "python"
    return engine


def thread_count(explicit: int | None) -> int:
    """Threads for the rayon pool: the constructor's ``num_processes`` if it was given, else one core left free,
    capped by ``CF_MAX_WORKERS`` (the memory cap on forked workers does not apply to threads)."""
    if explicit:
        return max(1, explicit)
    from tax_modeler.parallel import _env_number

    n = max(1, mp.cpu_count() - 1)
    cap = _env_number("CF_MAX_WORKERS", int)
    return max(1, min(n, cap) if cap else n)


# numeric person columns the rules read (names as in ``units_rs`` model.rs ``COL_NAMES``)
NUMERIC_COLUMNS = ("AGEP", "SEX", "MAR", "RELSHIPP", "CIT", "PINCP", "ADJINC", "WAGP", "SEMP", "INTP", "DIV",
                   "RETP", "SSP", "SSIP", "PAP", "OIP", "SCH", "SCHL", "DIS", "SFN", "SFR", "PWGTP")
_OK_DTYPES = (np.dtype("float64"), np.dtype("int64"))


def _ok_array(arr) -> bool:
    return isinstance(arr, np.ndarray) and arr.dtype in _OK_DTYPES


def unsupported_reason(ctor) -> str | None:
    """Why this constructor must run on the Python engine, or None. The port reads columns of int64 or float64 and
    string ids; anything else (nullable or float32 columns, non-string ids) goes through Python so the result is
    still the reference's."""
    if ctor.claimant_assignment != "parent_first":
        return f"claimant_assignment={ctor.claimant_assignment!r} (only parent_first is ported)"
    if ctor.ml_validator is not None:
        return "an ML validator is attached"
    if ctor.MAX_TAX_UNITS_PER_HOUSEHOLD is not None:
        return "MAX_TAX_UNITS_PER_HOUSEHOLD is set"
    pdf, hdf = ctor.person_df, ctor.hh_df
    if "in_tax_unit" in pdf.columns:
        return "the person frame has an in_tax_unit column"
    if not pdf.index.is_unique:
        return "person ids are not unique"
    if not all(isinstance(i, str) for i in pdf.index):
        return "person ids are not all strings"
    if hdf.empty:
        return "the household frame is empty"
    for frame, name in ((pdf, "person"), (hdf, "household")):
        ser = frame["SERIALNO"]
        if not (pd.api.types.is_string_dtype(ser) or ser.dtype == object):
            return f"{name} SERIALNO is not a string column"
        if not all(isinstance(s, str) for s in ser.to_numpy()):
            return f"{name} SERIALNO is not all strings"
    for c in NUMERIC_COLUMNS:
        if c in pdf.columns and not _ok_array(pdf[c].to_numpy()):
            return f"person column {c} has dtype {pdf[c].dtype} (int64 and float64 only)"
    if "WGTP" in hdf.columns and not _ok_array(hdf["WGTP"].to_numpy()):
        return f"household column WGTP has dtype {hdf['WGTP'].dtype} (int64 and float64 only)"
    if ctor._pw_matrix is not None and not _ok_array(ctor._pw_matrix):
        return "the PWGTP replicate columns are not int64 or float64"
    if ctor._hh_matrix is not None and not _ok_array(ctor._hh_matrix):
        return "the WGTP replicate columns are not int64 or float64"
    return None


@dataclass
class RustUnits:
    frame: pd.DataFrame | None
    issues: list
    dropped: int


_COMP_NAMES = ("wagp", "semp", "intp", "div", "retp", "ssp", "ssp_full", "ssip", "pap", "oip")


def build_units(ctor, batches, *, threads: int) -> RustUnits:
    """The tax units of every household in ``batches`` (``TaxUnitConstructor._create_batches``), as one frame in
    the column order and dtypes ``pd.DataFrame(list_of_unit_dicts)`` gives, plus the validation issues the Python
    engine would have raised."""
    from tax_modeler.units.dependencies import _DEFAULT_DEP_TAX_YEAR, _qr_gross_income_limit
    from tax_modeler.units.validation.base_validator import ValidationIssue, ValidationSeverity

    ext = extension()
    ctor._prepare_columns()
    pdf, hdf = ctor.person_df, ctor.hh_df

    hh_keys: list[str] = []
    offsets = [0]
    chunks: list[np.ndarray] = []
    for batch in batches:
        for hh_id, rows in batch:
            hh_keys.append(hh_id)
            chunks.append(rows)
            offsets.append(offsets[-1] + len(rows))
    rows_flat = np.concatenate(chunks).astype(np.int64) if chunks else np.zeros(0, dtype=np.int64)
    hh_rows = ctor._household_rows()
    hh_pos = np.array([hh_rows.get(k, -1) for k in hh_keys], dtype=np.int64)

    cols = {c: np.ascontiguousarray(pdf[c].to_numpy()) for c in NUMERIC_COLUMNS if c in pdf.columns}
    ids = ctor._person_ids
    sporder = [str(x) for x in pdf["SPORDER"].to_numpy()]
    pw_col_pos: list[int | None] = [None] * 81
    for r, pos in ctor._pw_col_pos.items():
        if 0 <= r <= 80:
            pw_col_pos[r] = pos
    hh_wgtp = np.ascontiguousarray(hdf["WGTP"].to_numpy()) if "WGTP" in hdf.columns else None
    n_w = len(ctor._wgtp_replicate_cols)
    factors = _filing_factors()

    out = ext.build_units(
        hh_keys, np.asarray(offsets, dtype=np.int64), rows_flat, hh_pos, ids, sporder, cols,
        ctor._pw_matrix, pw_col_pos, hh_wgtp, ctor._hh_matrix if n_w else None, n_w,
        ctor.parent_link, float(_qr_gross_income_limit(_DEFAULT_DEP_TAX_YEAR)), factors, threads)

    issues: list = []
    errors = out["errors"]
    for k, msg in errors:
        text = f"Error processing household {hh_keys[k]}: {msg}"
        logger.error(text)
        issues.append({"household_id": hh_keys[k], "error": text, "severity": "ERROR"})
    if len(out["hh_idx"]) == 0:
        return RustUnits(None, issues, len(errors))

    hh_idx = out["hh_idx"]
    frame = _frame(ctor, out, hh_keys, hh_pos[hh_idx], pdf)

    # validate_household_coverage: members no unit's filer_id or dependents list names. A filer_id is never a
    # person id, so every household with someone who is not a dependent raises one warning.
    starts = np.searchsorted(hh_idx, np.arange(len(hh_keys) + 1))
    filer_ids, dependents = out["filer_id"], out["dependents"]
    for k in range(len(hh_keys)):
        lo, hi = starts[k], starts[k + 1]
        if lo == hi:
            continue
        assigned: set[str] = set()
        for u in range(lo, hi):
            assigned.add(filer_ids[u])
            assigned.update(d for d in dependents[u] if d)
        members = {ids[r] for r in rows_flat[offsets[k]:offsets[k + 1]]}
        unassigned = members - assigned
        if unassigned:
            issues.append(ValidationIssue(
                f"Found {len(unassigned)} unassigned household members", ValidationSeverity.WARNING,
                details={"unassigned_person_ids": sorted(unassigned)[:10], "total_unassigned": len(unassigned)}))
    return RustUnits(frame, issues, len(errors))


def _filing_factors() -> list[float]:
    from tax_modeler.units.constructor import FILING_STATUS_WEIGHT_FACTORS as F

    return [F.get("single", 1.0), F.get("married_filing_jointly", 1.0), F.get("head_of_household", 1.0),
            F.get("married_filing_separately", 1.0)]


_STATUS_NAMES = np.array(["single", "married_filing_jointly", "head_of_household", "married_filing_separately"],
                         dtype=object)


def _frame(ctor, out: dict, hh_keys: list[str], unit_hh_pos: np.ndarray, pdf: pd.DataFrame) -> pd.DataFrame:
    """The units as ``pd.DataFrame`` of the dicts ``TaxUnitConstructor._create_*`` build: same columns in the same
    order, same dtypes (the key order of the first unit decides where ``secondary_filer_id`` falls)."""
    hdf = ctor.hh_df
    n = len(out["hh_idx"])
    status = out["status"]
    serial = [hh_keys[k] for k in out["hh_idx"]]
    secondary = out["secondary_filer_id"]
    joint = status == 1

    def passthrough(col):
        if col in hdf.columns:
            return list(hdf[col].to_numpy()[unit_hh_pos])
        return [None] * n

    puma = passthrough("PUMA")
    puma10 = passthrough("PUMA10") if "PUMA10" in hdf.columns else puma

    cols: dict[str, object] = {}
    cols["filer_id"] = out["filer_id"]
    cols["SERIALNO"] = serial
    cols["filing_status"] = list(_STATUS_NAMES[status])
    cols["primary_filer_id"] = out["primary_filer_id"]
    first_joint = bool(joint[0])
    any_joint = bool(joint.any())
    sec_col = [s if s is not None else np.nan for s in secondary]
    if first_joint:
        cols["secondary_filer_id"] = sec_col
    cols["income"] = out["income"]
    cols["num_dependents"] = np.fromiter((len(d) for d in out["dependents"]), dtype=np.int64, count=n)
    cols["dependents"] = out["dependents"]
    cols["dependents_details"] = out["dependents_details"]
    cols["hh_id"] = serial
    cols["weight"] = out["weight"]
    cols["hh_weight"] = out["hh_weight"]
    pws = out["person_weight_sum"]
    if "PWGTP" in pdf.columns and pdf["PWGTP"].dtype.kind == "i":
        pws = pws.astype(np.int64)
    cols["person_weight_sum"] = pws
    cols["PUMA"] = puma
    cols["PUMA10"] = puma10
    for side, key in (("primary", "p"), ("secondary", "s")):
        comp = out[f"{key}_comp"]
        for j, name in enumerate(_COMP_NAMES):
            cols[f"{side}_{name}"] = comp[:, j]
        cols[f"{side}_agep"] = out[f"{key}_agep"]
    rep = out["rep"]
    for r in range(rep.shape[1]):
        cols[f"weight_r{r + 1:02d}"] = rep[:, r]
    if any_joint and not first_joint:
        cols["secondary_filer_id"] = sec_col
    return pd.DataFrame(cols)
