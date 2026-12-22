"""Score a spec file with the simulator's own functions and return a plain dict.

The same library calls ``analyses/forecast_custom.py --spec`` makes (``load_spec``,
``Population.load``, ``score_spec``); nothing here duplicates model logic. The dict is
JSON-serialisable and is what :mod:`fiscal_notes.note` and :mod:`fiscal_notes.diff` read.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import subprocess
from pathlib import Path

from fiscal_notes import freshness

REPO = Path(__file__).resolve().parents[1]

SCENARIOS = ("low", "mid", "high")
#: the series every consumer reads, in display order: (key, scenario, revenue field)
SERIES = (("static_mid", "mid", "static_$M"), ("low", "low", "behavioral_$M"),
          ("mid", "mid", "behavioral_$M"), ("high", "high", "behavioral_$M"))


class ScoreError(RuntimeError):
    """The spec cannot be scored here (missing input, bad spec); the message says what to do."""


def runs_dir() -> Path:
    return Path(os.environ.get("CF_RUNS_DIR") or REPO / "runs")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def model_provenance() -> dict:
    """Which code scored the spec: HEAD, and whether tracked files differ from it."""
    sha = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return {"model_git_sha": sha, "model_tree_dirty": bool(dirty) if dirty is not None else None}


def _sum(values: list[float | None]) -> float | None:
    return None if any(v is None for v in values) else float(sum(values))


def build_result(spec, res: dict, years: tuple[int, ...], dist_year: int, provenance: dict) -> dict:
    """Shape ``score_spec``'s answer into the dict the note renders (pure; no model calls)."""
    rows = {(r["scenario"], int(r["tax_year"])): r for r in res["revenue"]}
    income_tax: dict[str, dict[str, float | None]] = {}
    for key, scenario, field in SERIES:
        income_tax[key] = {str(y): (float(rows[(scenario, y)][field]) if (scenario, y) in rows else None)
                           for y in years}

    credits = None
    if res.get("credits") is not None and spec.changes_credits:
        by_year = {int(c["tax_year"]): c for c in res["credits"]}
        credits = {col: {str(y): float(by_year[y][f"{col}_$M"]) for y in years}
                   for col in ("eitc", "food_excise", "total")}

    total = {}
    for key, series in income_tax.items():
        total[key] = {y: (None if v is None else v + (credits["total"][y] if credits else 0.0))
                      for y, v in series.items()}

    def five(block: dict) -> dict[str, float | None]:
        return {k: _sum(list(s.values())) for k, s in block.items()}

    five_year = {"income_tax": five(income_tax), "total": five(total)}
    if credits:
        five_year["credits"] = {k: _sum(list(s.values())) for k, s in credits.items()}

    dist = res["distribution"][dist_year]
    return {
        "name": spec.name,
        "label": spec.label,
        "spec": spec.to_dict(),
        "years": list(years),
        "first_year": spec.first_year,
        "income_tax": income_tax,
        "credits": credits,
        "total": total,
        "five_year": five_year,
        "distribution": {"year": dist_year, "quintile": dist["quintile"],
                         "income_class": dist["income_class"]},
        "revenue_rows": res["revenue"],
        "provenance": provenance,
    }


_FIFTH_COLS = ("eitc_expanded", "eitc_reverted", "food_expanded", "food_reverted")


def _fifth_rows(path: Path, table: dict) -> dict[int, list[dict]] | None:
    """``credit_by_fifth.csv`` by tax year, or None when it is missing, unreadable, or does not add up to the
    credit ``table`` the totals were priced with in every one of its years (that is what shows the file and
    the table come from the same run)."""
    from tax_modeler.simulator.credits import EITC_PERCENT

    try:
        with open(path, newline="", encoding="utf-8") as f:
            found: dict[int, list[dict]] = {}
            for r in csv.DictReader(f):
                row = {"group": r["group"],
                       **{k: float(r[k]) for k in ("households", "income_lo", "income_hi")},
                       **{k: float(r[f"{k}_$M"]) for k in _FIFTH_COLS}}
                found.setdefault(int(r["tax_year"]), []).append(row)
        for y in table["years"]:
            rows, key = found[int(y)], str(y)
            per_point, food = table["eitc_per_point_$M"][key], table["food_excise_$M"]
            want = (per_point * EITC_PERCENT["act163"], per_point * EITC_PERCENT["pre_act163"],
                    food["act163"][key], food["pre_act163"][key])
            if len(rows) != 5 or not all(
                    math.isclose(sum(r[k] for r in rows), w, rel_tol=1e-9, abs_tol=1e-9)
                    for k, w in zip(_FIFTH_COLS, want, strict=True)):
                return None
    except (OSError, KeyError, TypeError, ValueError, csv.Error):
        return None
    return found


def credits_by_fifth(spec, table: dict, run_dir: Path) -> dict | None:
    """Who gains from the spec's credits, by household-income fifth, in the first year the credits' total
    changes. The arithmetic is ``tax_modeler.simulator.credits.credit_changes`` on each fifth's part of the
    table, with the SIGN REVERSED: there a negative figure is revenue the state gives up, here a POSITIVE
    figure means the households gain (``positive_means`` says so in the result). ``average`` is dollars per
    household in the fifth, counting every household. None when no year changes, or when the run directory
    has no split that matches ``table``."""
    from tax_modeler.simulator.credits import EITC_PERCENT, spec_credit_changes

    year = next((c["tax_year"] for c in spec_credit_changes(spec, table) if abs(c["total_$M"]) > 1e-9), None)
    found = None if year is None else _fifth_rows(Path(run_dir) / "credit_by_fifth.csv", table)
    if found is None:
        return None
    key = str(year)
    rows = []
    for r in found[int(year)]:
        part = {"years": [year], "current_law": table["current_law"],
                "eitc_per_point_$M": {key: r["eitc_reverted"] / EITC_PERCENT["pre_act163"]},
                "food_excise_$M": {"act163": {key: r["food_expanded"]}, "pre_act163": {key: r["food_reverted"]}}}
        change = spec_credit_changes(spec, part)[0]
        gain = {k: -change[k] + 0.0 for k in ("eitc_$M", "food_excise_$M", "total_$M")}
        rows.append({"group": r["group"], "households": r["households"], "income_lo": r["income_lo"],
                     "income_hi": r["income_hi"], **gain,
                     "average": gain["total_$M"] * 1e6 / r["households"] if r["households"] else 0.0})
    return {"year": int(year), "positive_means": "households gain", "rows": rows}


def score_spec_file(spec_path: str | Path, population_dir: str | Path | None = None) -> dict:
    """Score the spec file on the simulator population, as ``forecast_custom.py`` does."""
    logging.disable(logging.INFO)  # tax_modeler logs every schedule it loads
    import yaml
    from tax_modeler.errors import ConfigError
    from tax_modeler.reform.income_tax_spec import load_spec
    from tax_modeler.simulator.credits import load_credit_table
    from tax_modeler.simulator.population import Population
    from tax_modeler.simulator.score import score_spec

    spec_path = Path(spec_path)
    try:
        spec = load_spec(spec_path)
    except OSError as e:
        raise ScoreError(f"cannot read {spec_path}: {e.strerror or e}") from e
    except (ConfigError, ValueError, yaml.YAMLError) as e:
        raise ScoreError(f"invalid spec {spec_path}: {e}") from e

    pop_dir = Path(population_dir) if population_dir else runs_dir() / "tax_simulator"
    if not (pop_dir / "population.npz").exists():
        raise ScoreError(f"no simulator population in {pop_dir} (population.npz is missing); "
                         "build it with scripts/build_simulator_population.py")
    credits_json = pop_dir / "credits.json"
    wfc = runs_dir() / "working_family_credits"
    if spec.changes_credits and not credits_json.exists() and not (wfc / "revenue_by_year.csv").exists():
        raise ScoreError(
            f"the spec changes credits, but neither {credits_json} nor the working-family credits "
            f"run {wfc} exists; run chain/forecast_working_family_credits.py and "
            "scripts/build_simulator_population.py")

    pop = Population.load(pop_dir)
    years = tuple(int(y) for y in pop.years)
    if spec.first_year not in years:
        raise ScoreError(f"the spec's first_year {spec.first_year} is outside the population's "
                         f"tax years {list(years)}")

    credit_table = None
    if spec.changes_credits:
        if credits_json.exists():
            credit_table = json.loads(credits_json.read_text())
        else:
            # the table build_simulator_population.py would have written, from the same run
            credit_table = load_credit_table(wfc, years)

    res = score_spec(pop, spec, distribution_years=[spec.first_year], credit_table=credit_table)

    built = pop.meta.get("built") or {}
    provenance = {
        **model_provenance(),
        "population_git_sha": built.get("git_sha"),
        "population_created_at": built.get("created_at"),
        "credits_source": (credit_table or {}).get("source"),
        "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "population_state": freshness.population_state(pop_dir),
    }
    result = build_result(spec, res, years, spec.first_year, provenance)
    if result["credits"] is not None:
        result["credits"]["by_fifth"] = credits_by_fifth(spec, credit_table, wfc)
    return result


def dumps(result: dict) -> str:
    """Stable text form: sorted keys, so two drafts' score files diff line by line."""
    return json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
