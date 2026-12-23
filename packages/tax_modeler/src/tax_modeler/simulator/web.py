"""The simulator population in the form the estimates-site page loads.

Two files:

* ``population.json`` — metadata (years, statuses, scenarios and their
  behavioral parameters, current law and presets, credit tables, provenance)
  and an index of the arrays in the binary: name, dtype, element count and
  byte offset.
* ``population.bin.gz`` — the arrays, little-endian, each starting on an
  8-byte boundary, gzipped. The page decompresses it with the browser's
  ``DecompressionStream`` (GitHub Pages does not compress binary files).

Money and weights stay float64, so the kernel reads exactly the values the
Python reference scorer uses; codes and counts are packed small.

Capital gains ship as the model's share (``cg``, ``tail_*_cg``) plus the
DOTAX anchor (:mod:`.gains`): per year each unit's class code
(``cgcls_<year>``, with LOW/HIGH overrides ``cgcls_<scenario>_<year>_idx`` /
``_val``) and, in the metadata, each scenario-year's scale factors
(``cg_anchor.k``; LOW's and HIGH's equal MID's, which DOTAX anchors). The
kernel's share is ``min(1, cg x k[class])``, as
:func:`.population.unit_arrays` computes it. Format 2 added these.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from tax_modeler.config.tax_system_config import TaxCalculator
from tax_modeler.reform.income_tax_spec import (
    FIRST_YEAR_RANGE,
    MAX_BRACKETS,
    MAX_FLOOR,
    current_law_system,
)

from .gains import ensure_gains_anchor
from .population import Population
from .presets import current_law_vintages, presets
from .scenarios import SCENARIOS
from .systems import food_excise_tables, system_to_json

# 3 dropped hhfw: distribution totals sum each unit's own filer weight.
# 4 added care_exp_<year>: each unit's expected care-credit expenses.
# 5 made care_exp_<year> the expenses of a family that pays; the kernel applies the AGI-class payment probability.
# 6 added rent_ex (the renters credit).
# 7 added filers_65 (one more personal exemption each).
WEB_FORMAT_VERSION = 8  # 8 added care_<low|high>_<year>_idx/_exp: the units whose care-credit expenses differ from MID's

# The code behind the simulator's published data and page, relative to the
# repository root. The run manifest records the commit that holds it
# (artifacts.git_sha_for_code: "<sha>-dirty" while any of it is uncommitted),
# and the page's endnote cites that commit.
CODE_PATHS = ("packages/tax_modeler/src", "site/assets/simulator",
              "scripts/build_simulator_population.py", "scripts/_forecast_common.py",
              "chain/forecast_cg_rate_options.py")

def engine_source(sim_dir) -> bytes:
    """What the page computes with, as bytes for :func:`model_version`: ``kernel.js``, the engine's JS wrapper
    ``taxcalc.js`` and the committed WebAssembly binary (``taxcalc.<hash>.wasm``, built from the Rust of
    ``packages/units_rs`` and ``packages/taxcalc_wasm`` by ``packages/taxcalc_wasm/build.sh``). The tax and
    behavioural-response arithmetic is in the binary, so a change there moves the version like a change to the
    kernel's own code."""
    d = Path(sim_dir)
    wasm = sorted(d.glob("taxcalc.*.wasm"))
    if len(wasm) != 1:
        raise FileNotFoundError(f"expected one taxcalc.<hash>.wasm in {d}, found {[w.name for w in wasm]}")
    return (d / "kernel.js").read_bytes() + (d / "taxcalc.js").read_bytes() + wasm[0].read_bytes()


# AGI classes of generate_quintile_report (right-open), for the kernel's table.
AGI_CLASS_BREAKS = [10_000, 30_000, 60_000, 100_000, 175_000, 350_000, 500_000, 1_000_000]
AGI_CLASS_LABELS = ["Under $10K", "$10K–$30K", "$30K–$60K", "$60K–$100K", "$100K–$175K",
                    "$175K–$350K", "$350K–$500K", "$500K–$1M", "$1M+"]

_DTYPES = {"f8": "<f8", "u4": "<u4", "u1": "u1"}


def _web_arrays(pop: Population) -> dict[str, tuple[str, np.ndarray]]:
    a = pop.arrays
    out: dict[str, tuple[str, np.ndarray]] = {
        "fs": ("u1", a["fs"]), "deps": ("u1", a["deps"]), "hh": ("u4", a["hh"]),
        "weight": ("f8", a["weight"]), "cg": ("f8", a["cg"]), "hh_weight": ("f8", a["hh_weight"]),
        "filers_65": ("u1", a["filers_65"]), "rent_ex": ("u1", a["rent_ex"]),
    }
    # Household fifths: shipped once when every year has the same (they do:
    # fixed base-year breaks on base-year household income), else per year.
    first = a[f"quint_{pop.years[0]}"]
    if all(np.array_equal(first, a[f"quint_{y}"]) for y in pop.years):
        out["quint"] = ("u1", first)
    else:
        for y in pop.years:
            out[f"quint_{y}"] = ("u1", a[f"quint_{y}"])
    for y in pop.years:
        out[f"agi_{y}"] = ("f8", a[f"agi_{y}"])
        out[f"item_{y}"] = ("f8", a[f"item_{y}"])
        out[f"care_exp_{y}"] = ("f8", a[f"care_exp_{y}"])
        out[f"cgcls_{y}"] = ("u1", a[f"cgcls_{y}"])
        for k in SCENARIOS:
            if k == "mid":
                continue
            out[f"ovr_{k}_{y}_idx"] = ("u4", a[f"ovr_{k}_{y}_idx"])
            out[f"ovr_{k}_{y}_agi"] = ("f8", a[f"ovr_{k}_{y}_agi"])
            out[f"ovr_{k}_{y}_item"] = ("f8", a[f"ovr_{k}_{y}_item"])
            out[f"care_{k}_{y}_idx"] = ("u4", a[f"care_{k}_{y}_idx"])
            out[f"care_{k}_{y}_exp"] = ("f8", a[f"care_{k}_{y}_exp"])
            out[f"cgcls_{k}_{y}_idx"] = ("u4", a[f"cgcls_{k}_{y}_idx"])
            out[f"cgcls_{k}_{y}_val"] = ("u1", a[f"cgcls_{k}_{y}_val"])
    for k in SCENARIOS:
        if k == "mid":
            continue
        out[f"tail_{k}_idx"] = ("u4", a[f"tail_{k}_idx"])
        out[f"tail_{k}_weight"] = ("f8", a[f"tail_{k}_weight"])
        out[f"tail_{k}_cg"] = ("f8", a[f"tail_{k}_cg"])
    return out


def pack(arrays: dict[str, tuple[str, np.ndarray]]) -> tuple[bytes, list[dict]]:
    """Concatenate arrays on 8-byte boundaries; return (bytes, index)."""
    chunks, index, offset = [], [], 0
    for name, (dtype, arr) in arrays.items():
        data = np.ascontiguousarray(arr, dtype=_DTYPES[dtype]).tobytes()
        pad = (-offset) % 8
        chunks.append(b"\0" * pad)
        offset += pad
        index.append({"name": name, "dtype": dtype, "length": int(len(arr)), "offset": offset})
        chunks.append(data)
        offset += len(data)
    return b"".join(chunks), index


# When and from which commit a run was made: the metadata's provenance and the
# credit table's source carry these, and no result depends on them.
# content_key (artifacts.save_calibrated_base) is not a stamp, but it is a hash of
# inputs the arrays already cover; counted, adding it moved every share link's version.
_STAMP_KEYS = frozenset({"created_at", "git_sha", "content_key"})


def _without_stamps(x):
    if isinstance(x, dict):
        return {k: _without_stamps(v) for k, v in x.items() if k not in _STAMP_KEYS}
    if isinstance(x, list):
        return [_without_stamps(v) for v in x]
    return x


def model_version(pop: Population, blob: bytes, meta: dict, kernel_source: bytes = b"") -> str:
    """``<calibrated-base date>+<content hash>``. The hash covers everything a
    plan's numbers depend on: the population arrays, the metadata (current
    law, scenario parameters, credit tables) and the kernel's source. It
    leaves out the run stamps (``_STAMP_KEYS``), so an identical rebuild keeps
    the hash, and a rebuild that could change any result changes it. Share
    links carry the version; the page compares the hashes
    (``plan.js``'s ``sameModelRun``) to say a link's numbers have moved. The
    date, the calibrated base's, says which run a link came from."""
    h = hashlib.sha256(blob)
    h.update(json.dumps(_without_stamps({k: v for k, v in meta.items() if k != "model_version"}),
                        sort_keys=True).encode())
    h.update(kernel_source)
    base = pop.meta.get("calibrated_base", {})
    return f"{str(base.get('created_at', ''))[:10]}+{h.hexdigest()[:10]}"


def web_meta(pop: Population, index: list[dict], calc: TaxCalculator | None = None,
             credits: dict | None = None) -> dict:
    """``credits``: the working-family credits' cost table
    (:func:`tax_modeler.simulator.credits.load_credit_table`)."""
    calc = calc or TaxCalculator()
    years = pop.years
    scen = {}
    for k, s in SCENARIOS.items():
        p = s.behavioral_params
        scen[k] = {"label": s.label, "alpha": s.alpha, "top_premium": s.top_premium,
                   "eti": p.eti, "migration_elast": p.migration_elast,
                   "migration_phase_in_years": p.migration_phase_in_years,
                   "pte_capture": p.pte_capture, "cg_beta": p.cg_beta}
    anchor = ensure_gains_anchor(pop)
    agi0, weight = pop.arrays[f"agi_{years[0]}"], pop.arrays["weight"]
    return {
        "web_format_version": WEB_FORMAT_VERSION,
        # Identifies the model run (filled in by write_web_files): share links
        # carry it, so a link made with an earlier run can say its numbers have moved.
        "model_version": None,
        "years": list(years),
        "first_year_range": list(FIRST_YEAR_RANGE),
        "max_brackets": MAX_BRACKETS,
        "max_floor": MAX_FLOOR,
        "filing_statuses": pop.meta["filing_statuses"],
        "n_units": pop.n_units, "n_households": pop.meta["n_households"],
        "quintile_labels": pop.meta["quintile_labels"],
        "agi_class_breaks": AGI_CLASS_BREAKS, "agi_class_labels": AGI_CLASS_LABELS,
        "scenarios": scen,
        # The capital-gains base: scale factors by scenario, year and class
        # code (classes[code]; k[0] = 0, gains below $100K unallocated). LOW
        # and HIGH carry MID's factors, applied to their own classes.
        "cg_anchor": {"top_share": anchor["top_share"], "classes": anchor["classes"],
                      "k": anchor["k"]},
        "current_law": {str(y): system_to_json(current_law_system(y), calc) for y in years},
        "current_law_vintages": current_law_vintages(calc),
        "presets": presets(calc),
        "food_excise": food_excise_tables(years),
        # The EITC and food/excise credit options' cost, from the
        # working-family credits run (simulator/credits.py)
        "credits": credits,
        "provenance": pop.meta.get("calibrated_base", {}),
        # How thin the top is: the page says so next to any top-only change.
        # (Records that carry weight: the survey's own $1M+ records are
        # replaced by synthetic ones and keep a weight of 0.)
        "top_tail": {"tax_year": years[0],
                     "records_1m": int(((agi0 >= 1_000_000) & (weight > 0)).sum()),
                     "returns_1m": float(weight[agi0 >= 1_000_000].sum())},
        "arrays": index,
    }


def write_web_files(pop: Population, directory, *, kernel_source: bytes = b"",
                    credits: dict | None = None) -> list[Path]:
    """``kernel_source``: :func:`engine_source` of ``site/assets/simulator`` (the kernel, its wrapper and the engine's
    binary), folded into the model version. ``credits``: the credits' cost table."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    ensure_gains_anchor(pop)
    blob, index = pack(_web_arrays(pop))
    meta = web_meta(pop, index, credits=credits)
    meta["model_version"] = model_version(pop, blob, meta, kernel_source)
    (d / "population.bin.gz").write_bytes(gzip.compress(blob, compresslevel=9, mtime=0))
    (d / "population.json").write_text(json.dumps(meta, indent=1) + "\n")
    return [d / "population.json", d / "population.bin.gz"]
