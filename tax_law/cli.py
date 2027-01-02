"""``python -m tax_law``: look the law up in plain words, show the law for a tax year, compare two lookups, lay a bill over the law, check the records."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

from tax_law import code, export, lookup, overlay, property, review, timeline, words
from tax_law.corpus import LATEST_SESSION, LawError, load
from tax_law.words import cite_until, fmt


def _bill(path: str, before_session: int | None) -> int:
    from tax_modeler.errors import ConfigError
    from tax_modeler.reform.income_tax_spec import load_spec

    try:
        spec = load_spec(path).to_dict()
    except (OSError, ConfigError, ValueError, yaml.YAMLError) as exc:
        print(f"cannot read {path} as a plan: {exc}", file=sys.stderr)
        return 2
    changes = overlay.lay(spec, as_of=before_session - 1 if before_session else LATEST_SESSION)
    for rid, records, lines in overlay.described(changes):
        print(f"{words.LABELS[rid]} ({rid})\n  now {'; '.join(cite_until(r) for r in records)}")
        print("\n".join(f"    {line}" for line in lines))
    if not changes:
        print("no change to the law")
    return 0


def _plan(path: str) -> dict:
    """A bill's plan, checked: an income tax spec, or one on the other state taxes."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))                 # JSON is YAML
    if isinstance(raw, dict) and isinstance(raw.get("spec"), dict):
        raw = raw["spec"]
    if not isinstance(raw, dict):
        raise LawError("not a plan")
    if not raw.get("name"):                                                       # a bare translation: named by its file
        stem = Path(path).name.split(".")[0]
        bill = re.fullmatch(r"(\d{4})_([HS]B)(\d+)(?:_(\w+))?", stem)
        label = f"{bill[2]} {bill[3]}{' ' + bill[4] if bill[4] else ''} ({bill[1]})" if bill else stem
        raw = {**raw, "name": re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")[:64] or "bill", "label": raw.get("label") or label}
    if overlay.is_state(raw):
        from fiscal_notes.state_taxes import validate_spec

        return {**{k: raw[k] for k in ("name", "label") if raw.get(k)}, **validate_spec(raw)}
    from tax_modeler.reform.income_tax_spec import IncomeTaxSpec

    return IncomeTaxSpec.from_dict(raw).to_dict()


def _session(a: argparse.Namespace) -> int:
    from tax_law import session

    s = session.Session.read(a.year)
    if not a.offline:
        try:
            s.update(limit=a.limit)
        except (OSError, session.SessionError) as exc:
            print(f"stopped reading the Capitol: {exc}", file=sys.stderr)
            return 1
    if a.unsettled:
        print("\n".join(f"{b}, Act {s.bills[b]['act']}" for b in session.unsettled(s)))
    else:
        print(session.report(s))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tax_law", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fnd = sub.add_parser("find", help="look the law up in plain words")
    fnd.add_argument("question", nargs="+")
    fnd.add_argument("--year", type=int, required=True, help="the tax year asked about")
    fnd.add_argument("--as-of", type=int, default=LATEST_SESSION, help="law as it stood after this session")
    txt = sub.add_parser("text", help="a section of state or county law, or a guidance document, in full")
    txt.add_argument("section", nargs="+", help="235-51, 8-10.3, 3.48.450, 18-237-13-03, TIR 2026-05, Announcement 2026-06")
    txt.add_argument("--find", metavar="WORD", help="only the paragraphs that hold this word")
    tim = sub.add_parser("timeline", help="a page showing each provision year by year")
    tim.add_argument("-o", "--out", required=True)
    tim.add_argument("--bill", metavar="PLAN", help="lay a bill's plan over it: a .spec.yaml, or the JSON a translation returned")
    tim.add_argument("--before-session", type=int, help="with --bill: over the law before this session's acts")
    quz = sub.add_parser("quiz", help="ask Claude the test questions, with the tax-law skill, and mark the answers")
    quz.add_argument("--only", default="", help="only questions containing this")
    quz.add_argument("--model", default="sonnet")
    quz.add_argument("-o", "--out", help="write the full answers here (JSON)")
    hub = sub.add_parser("export-hub", help="write the staff hub's copy of the records and the code")
    hub.add_argument("hub", help="a checkout of staff-updates-internal")
    gat = sub.add_parser("gather", help="turn saved county ordinances, guidance or rules into the texts kept here")
    gat.add_argument("what", choices=("counties", "guidance", "rules"))
    gat.add_argument("folder")
    gat.add_argument("--saved", required=True, help="the day they were saved, YYYY-MM-DD")
    amd = sub.add_parser("amended", help="after a session: record which tax sections its acts change")
    amd.add_argument("year", type=int)
    amd.add_argument("acts", help="the Legislative Reference Bureau's list of the session's acts, as text (pdftotext -layout)")
    show = sub.add_parser("show", help="the law for one tax year")
    show.add_argument("year", type=int)
    show.add_argument("only", nargs="?", default="", help="only ids containing this")
    diff = sub.add_parser("diff", help="what changes between two tax years, or two sessions' law for one year")
    diff.add_argument("year", type=int)
    diff.add_argument("other", type=int, nargs="?", help="a second tax year (default: the same year)")
    diff.add_argument("--before-session", type=int, help="compare with the law before this session's acts")
    for p in (show, diff):
        p.add_argument("--as-of", type=int, default=LATEST_SESSION, help="law as it stood after this session")
    bill = sub.add_parser("bill", help="what a plan (a .spec.yaml from fiscal_notes) changes, by tax year")
    bill.add_argument("spec")
    bill.add_argument("--before-session", type=int, help="lay it over the law before this session's acts")
    sub.add_parser("export", help="write the model's copy of current law from the records")
    sub.add_parser("check", help="records against their texts, and the model against the records")
    rev = sub.add_parser("review", help="a page for a person to check the records against the statutes")
    rev.add_argument("-o", "--out", required=True)
    ses = sub.add_parser("session", help="bills of a session that amend a section on record, and which became law")
    ses.add_argument("year", type=int)
    ses.add_argument("--offline", action="store_true", help="report from what was read before")
    ses.add_argument("--limit", type=int, default=1500, help="most requests to the Capitol in this run")
    ses.add_argument("--unsettled", action="store_true", help="print only the acts that need a record or a review")
    a = ap.parse_args(argv)
    if a.cmd == "review":
        Path(a.out).write_text(review.page(), encoding="utf-8")
        print(f"wrote {a.out}")
        return 0
    if a.cmd == "timeline":
        try:
            page = timeline.page(_plan(a.bill) if a.bill else None, a.before_session - 1 if a.before_session else LATEST_SESSION)
        except (OSError, ValueError, yaml.YAMLError) as exc:                    # LawError, SpecError and ConfigError are ValueErrors
            print(f"cannot lay {a.bill} over the law: {exc}", file=sys.stderr)
            return 2
        Path(a.out).write_text(page, encoding="utf-8")
        print(f"wrote {a.out}")
        return 0
    if a.cmd == "quiz":
        from tax_law import quiz

        return quiz.run(a.only, a.model, a.out)
    if a.cmd == "export-hub":
        from tax_law import hub as hub_copy

        try:
            print(f"wrote {len(hub_copy.write(Path(a.hub)))} files; now run its dev/run_tests.sh taxlaw")
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 2
        return 0
    if a.cmd == "gather":
        from tax_law import gather

        print({"counties": gather.counties, "guidance": gather.guidance, "rules": gather.all_rules}[a.what](Path(a.folder), a.saved))
        return 0
    if a.cmd == "amended":
        out, missing = code.write_acts(a.year, Path(a.acts))
        print("\n".join([f"wrote {out}", *missing]))
        return 1 if missing else 0
    if a.cmd == "session":
        return _session(a)
    corpus = load()
    if a.cmd == "export":
        export.PATH.write_text(export.text(), encoding="utf-8")
        print(f"wrote {export.PATH}")
        return 0
    try:
        if a.cmd == "find":
            print(lookup.answer(" ".join(a.question), a.year, a.as_of))
            return 0
        if a.cmd == "text":
            print(lookup.text(" ".join(a.section), a.find))
            return 0
        if a.cmd == "bill":
            return _bill(a.spec, a.before_session)
        if a.cmd == "show":
            for rid, r in corpus.at(a.year, a.as_of).records.items():
                if a.only in rid:
                    print(f"{rid}: {fmt(r.value)}\n    {cite_until(r)} [{r.model}]" + (f"\n    {r.note}" if r.note else ""))
            return 0
        if a.cmd == "diff":
            if (a.other is None) == (a.before_session is None):
                ap.error("diff takes a second year or --before-session, not both")
            x = corpus.at(a.year, a.before_session - 1 if a.before_session else a.as_of)
            y = corpus.at(a.other or a.year, a.as_of)
            for rid, old, new in corpus.changes(x, y):
                print(f"{rid} [{(new or old).model}]")
                print(f"  - {fmt(old.value) + '  (' + cite_until(old) + ')' if old else 'none'}")
                print(f"  + {fmt(new.value) + '  (' + cite_until(new) + ')' if new else 'none'}")
            return 0
    except LawError as exc:
        print(exc, file=sys.stderr)
        return 2
    from tax_law.model_check import compare

    bad, results = corpus.problems() + property.problems(), compare()
    wrong = [str(c) for c in results if not c.ok]
    if not export.is_current():
        bad.append(f"{export.PATH.name} is not what the records say: run `python -m tax_law export`")
    for line in bad + wrong:
        print(line)
    print(f"{len(corpus.records)} records and {len(property.facts())} county figures, {len(bad)} problems with their texts; "
          f"{len(results)} model values compared, {len(wrong)} differ")
    return 1 if bad or wrong else 0
