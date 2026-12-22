"""``python -m tax_law``: show the law for a tax year, compare two lookups, check the records."""
from __future__ import annotations

import argparse
import sys
from typing import Any

from tax_law.corpus import LATEST_SESSION, LawError, Record, load


def _fmt(v: Any) -> str:
    if isinstance(v, dict):
        return "; ".join(f"{k.replace('_', ' ')} {x if 'year' in k else _fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(f"{a:,.0f}: {b:g}" if isinstance(b, (int, float)) else str((a, b)) for a, b in v)
    if isinstance(v, (bool, str)):
        return str(v)
    return f"{v:,.0f}" if v == int(v) else f"{v:g}"


def _cite(r: Record) -> str:
    return f"HRS §{r.section}" + (f", {r.act}" if r.act else "") + (f"; ends after TY{r.last_year}" if r.last_year else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tax_law", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show", help="the law for one tax year")
    show.add_argument("year", type=int)
    show.add_argument("only", nargs="?", default="", help="only ids containing this")
    diff = sub.add_parser("diff", help="what changes between two tax years, or two sessions' law for one year")
    diff.add_argument("year", type=int)
    diff.add_argument("other", type=int, nargs="?", help="a second tax year (default: the same year)")
    diff.add_argument("--before-session", type=int, help="compare with the law before this session's acts")
    for p in (show, diff):
        p.add_argument("--as-of", type=int, default=LATEST_SESSION, help="law as it stood after this session")
    sub.add_parser("check", help="records against their texts, and the model against the records")
    a = ap.parse_args(argv)
    corpus = load()
    try:
        if a.cmd == "show":
            for rid, r in corpus.at(a.year, a.as_of).records.items():
                if a.only in rid:
                    print(f"{rid}: {_fmt(r.value)}\n    {_cite(r)} [{r.model}]" + (f"\n    {r.note}" if r.note else ""))
            return 0
        if a.cmd == "diff":
            if (a.other is None) == (a.before_session is None):
                ap.error("diff takes a second year or --before-session, not both")
            x = corpus.at(a.year, a.before_session - 1 if a.before_session else a.as_of)
            y = corpus.at(a.other or a.year, a.as_of)
            for rid, old, new in corpus.changes(x, y):
                print(f"{rid} [{(new or old).model}]")
                print(f"  - {_fmt(old.value) + '  (' + _cite(old) + ')' if old else 'none'}")
                print(f"  + {_fmt(new.value) + '  (' + _cite(new) + ')' if new else 'none'}")
            return 0
    except LawError as exc:
        print(exc, file=sys.stderr)
        return 2
    from tax_law.model_check import compare

    bad, results = corpus.problems(), compare()
    wrong = [str(c) for c in results if not c.ok]
    for line in bad + wrong:
        print(line)
    print(f"{len(corpus.records)} records, {len(bad)} problems with their texts; "
          f"{len(results)} model values compared, {len(wrong)} differ")
    return 1 if bad or wrong else 0
