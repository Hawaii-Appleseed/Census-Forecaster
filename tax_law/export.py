"""The model's copy of current law, written from the records. The model reads the file, never this package."""
from __future__ import annotations

import json
from pathlib import Path

from tax_law.corpus import FIRST_TAX_YEAR, LATEST_SESSION, load

PATH = (Path(__file__).resolve().parents[1]
        / "packages/tax_modeler/src/tax_modeler/data/policy/current_law.json")
#: What ``tax_modeler`` reads. ``state_revenue`` keeps its own dated schedules, which ``model_check`` compares.
EXPORTED = ("income_tax.", "credits.")


def text() -> str:
    """Each scored provision's values, as runs of tax years; the last run has no end."""
    corpus = load()
    bounds = [y for r in corpus.records if r.id.startswith(EXPORTED) for y in (r.first_year, r.last_year or 0)]
    provisions: dict[str, list[dict]] = {}
    for year in range(FIRST_TAX_YEAR, max(bounds) + 2):        # one year past the last change: the open-ended run
        for rid, r in corpus.at(year).records.items():
            if r.model != "scored" or not rid.startswith(EXPORTED):
                continue
            runs = provisions.setdefault(rid, [])
            if runs and runs[-1]["value"] == r.value:
                continue
            if runs:
                runs[-1]["to"] = year - 1
            runs.append({"from": year, "to": None, "value": r.value})
    lines = [f"  {json.dumps(rid)}: [\n" + ",\n".join(f"   {json.dumps(run)}" for run in runs) + "\n  ]"
             for rid, runs in sorted(provisions.items())]
    head = json.dumps(f"Written by `python -m tax_law export` from tax_law/records.yaml, sessions through "
                      f"{LATEST_SESSION}. Do not edit.")
    return f'{{\n "note": {head},\n "provisions": {{\n' + ",\n".join(lines) + "\n }\n}\n"


def is_current() -> bool:
    return PATH.exists() and PATH.read_text(encoding="utf-8") == text()
