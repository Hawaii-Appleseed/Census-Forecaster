"""``publish``: send current ``ask`` reports to the staff hub, or bring their saved settings back from it.

The hub keeps the reading, the run file, the score, the page and the note. It is never sent a report that
``refresh --check`` calls out of date; a report whose last refresh failed is only marked so. Nothing here
calls a language model, and no other command publishes. ``--restore`` treats all the hub says as untrusted.

The wire format is the hub's "plan estimates" contract, route :data:`ROUTE`.
"""
from __future__ import annotations

import contextlib
import functools
import getpass
import hashlib
import json
import re
import shlex
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

from fiscal_notes import ask, freshness, hub, refresh
from fiscal_notes.cli import _HEADER
from fiscal_notes.score import REPO, runs_dir

ROUTE = "/api/events-sync/estimates"
#: Characters, counted as the hub's JavaScript counts them.
CAPS = {"html": 600_000, "reading": 400_000, "score": 400_000, "run": 50_000, "note": 100_000, "title": 200}
REASON_CAP = 2_000
#: Bytes of one post. D1 holds 2,000,000 in a row, and the hub adds its review state and history.
ROW_CAP = 1_900_000
_ID = re.compile(r"pe_[0-9a-f]{16}")
_SHA = re.compile(r"[0-9a-f]{4,40}(-dirty)?|unknown|")
_REVIEWS = ("unreviewed", "approved", "changed", "out_of_date")
_DATA_URI = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+")
_MACHINE_PATH = re.compile(r"(?<![\w.])(?:/Users/|/home/[^/\s\"'<]+/|/var/folders/|/private/(?:tmp|var)/)"
                           r"|[A-Za-z]:\\\\?Users\\")
_COMMON_USERS = {"", "root", "user", "admin", "runner", "ubuntu"}      # words any page may hold


class NotSent(Exception):
    """One report or record that is left alone; the message is printed."""


# --------------------------------------------------------------------------- the body


def _dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _size(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def estimate_id(run: dict) -> str:
    """One record for one reading and its settings. Numbers are written as JavaScript writes them (0, not
    0.0), so the hub can make the same id."""
    key = ask._js_numbers([run["reading_sha256"], run["raise"], run["set"], run["every_year"]])
    return "pe_" + hashlib.sha256(_dumps(key).encode()).hexdigest()[:16]


def content_hash(body: dict) -> str:
    rest = {k: v for k, v in body.items() if k != "hash"}
    text = json.dumps(rest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _file_name(path: str | None) -> str | None:
    return None if path is None else re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def _bill(text: str) -> dict | None:
    """The bill, when the text was a whole one, in the forms fiscal notes use."""
    lines = text.lstrip().splitlines()
    m = _HEADER.match(lines[0]) if lines else None
    if not m:
        return None
    kind, number, draft, year = m.groups()
    bill, draft = f"{kind.upper()}{number}", "" if draft == "Introduced" else draft
    if not (hub._BILL.match(bill) and hub._DRAFT.match(draft)):
        return None
    return {"bill": bill, "year": int(year), "draft": draft}


def machine_words() -> list[re.Pattern]:
    """This machine's folders and user name, none of which may leave it."""
    folders = {str(p) for p in (Path.home(), REPO, runs_dir(), runs_dir().resolve())}
    out = [_MACHINE_PATH, *(re.compile(re.escape(f) + r"(?![\w-])") for f in sorted(folders) if len(f) > 4)]
    user = ""
    with contextlib.suppress(Exception):
        user = getpass.getuser()
    for name in {user, Path.home().name}:
        if name not in _COMMON_USERS:
            out.append(re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])"))
    return out


def _private(body: dict) -> list[str]:
    """The fields that hold a machine path or a user name."""
    words = machine_words()
    found = []
    for key, value in body.items():
        text = _DATA_URI.sub("", value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
        if any(w.search(text) for w in words):
            found.append(key)
    return found


def build_body(run_path: Path, run: dict) -> dict:
    """The contract's body for one current report. Raises :class:`NotSent`."""
    page, note_path = refresh._page(run_path), refresh._page(run_path, "note.md")
    score_path, spec_path = refresh._page(run_path, "score.json"), refresh._page(run_path, "spec.yaml")
    try:
        reading = refresh._reading(run_path, run).read_bytes().decode("utf-8")
        html = page.read_bytes().decode("utf-8")
        note = note_path.read_bytes().decode("utf-8")
        score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else None
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else None
        link = None if spec is None else ask.simulator_link(spec)
        bill = _bill(json.loads(reading)["text"])
        sent_run = {k: v for k, v in run.items() if k != "last_refresh"}
        sent_run["reading"] = _file_name(sent_run["reading"])
        sent_run["population"] = _file_name(sent_run["population"])
        body = {"id": estimate_id(run), "status": "current", "hash": "", "reading": reading,
                "run": ask._js_numbers(sent_run), "score": score, "html": html, "note": note, "link": link,
                "bill": bill}
        sizes = field_sizes(body)
        body["hash"] = content_hash(body)
        total = len(_dumps(body).encode("utf-8"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError, refresh.Unbuildable) as e:
        what = f"{e.strerror}: {Path(e.filename).name}" if isinstance(e, OSError) and e.filename else e
        raise NotSent(f"the report is not complete ({refresh._plain(str(what))})") from e
    if over := [f"{k} is {n:,} characters (cap {CAPS[k]:,})" for k, n in sizes.items() if n > CAPS[k]]:
        raise NotSent("too large: " + "; ".join(over))
    if total > ROW_CAP:
        raise NotSent(f"too large: the whole post is {total:,} bytes (cap {ROW_CAP:,})")
    if found := _private(body):
        raise NotSent(f"a machine path or user name is in: {', '.join(found)}")
    return body


def field_sizes(body: dict) -> dict[str, int]:
    return {"html": _size(body["html"]), "reading": _size(body["reading"]),
            "score": 0 if body["score"] is None else _size(_dumps(body["score"])),
            "run": _size(_dumps(body["run"])), "note": _size(body["note"]),
            "title": _size(body["run"]["result"]["title"])}


def out_of_date_body(run: dict) -> dict:
    reason = refresh._plain(str(run["last_refresh"].get("reason") or "it could not be rebuilt"))
    for word in machine_words():
        reason = word.sub("", reason)
    if _size(reason) > REASON_CAP:
        reason = reason[:REASON_CAP // 2 - 3] + "..."        # half: each character may count as two
    return {"id": estimate_id(run), "status": "out_of_date", "reason": reason}


# --------------------------------------------------------------------------- sending


def _listing(client: hub.HubClient) -> list[dict]:
    try:
        rows = client.get().get("estimates")
    except hub.HubRejected as e:
        raise hub.HubError(f"the hub would not list its estimates ({_printable(str(e))})") from e
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise hub.HubError("the hub's answer has no `estimates` list")
    return rows


def _printable(text: str) -> str:
    """Words from the hub, safe for a terminal."""
    return "".join(c for c in " ".join(text.split()) if c.isprintable())[:300]


def publish_one(run_path: Path, client: hub.HubClient, have: dict, taken: dict, name: str,
                states: Callable, *, dry_run: bool) -> tuple[str, str]:
    """(sent, unchanged, marked out of date or not sent; the rest of the line)."""
    try:
        run = refresh.load_run(run_path)
        ident = estimate_id(run)
        last = run.get("last_refresh") or {}
        failed = last.get("status") == refresh.OUT_OF_DATE
        why = [] if failed else refresh.reasons(run_path, run, states(refresh._population(run)))
    except (refresh.Unbuildable, KeyError, TypeError, ValueError, AttributeError) as e:
        raise NotSent(refresh._plain(str(e))) from e
    if why:
        raise NotSent(f"out of date, run `refresh` first ({'; '.join(why)})")
    if ident in taken:
        raise NotSent(f"the same reading and settings as {taken[ident]}, which has that record")
    taken[ident] = name
    theirs = have.get(ident)
    if failed:
        if theirs is None:
            raise NotSent("the last refresh could not rebuild it, and the hub never had it")
        if theirs.get("status") == "out_of_date":
            return "unchanged", "already marked out of date"
        body = out_of_date_body(run)
        if not dry_run:
            client.post(body)
        return "marked out of date", body["reason"]
    body = build_body(run_path, run)
    if theirs is not None and theirs.get("hash") == body["hash"] and theirs.get("status") == "current":
        return "unchanged", ident
    words = f"{ident}, {'new' if theirs is None else 'changed'}"
    if dry_run:
        sizes = ", ".join(f"{k} {n:,}" for k, n in field_sizes(body).items() if k != "title")
        total = len(_dumps(body).encode("utf-8"))
        return "sent", f"{words}; {sizes} characters; {total:,} bytes in all"
    answer = client.post(body)
    review = answer.get("review")
    state = review.get("state") if isinstance(review, dict) else review
    return "sent", words + (f"; review: {state}" if state in _REVIEWS else "")


def publish(runs: list, orphans: list, client: hub.HubClient, states: Callable, *, dry_run: bool) -> int:
    have = {r["id"]: r for r in _listing(client) if isinstance(r.get("id"), str)}
    tally = {"sent": 0, "unchanged": 0, "marked out of date": 0, "not sent": 0}
    words = {"sent": "would send", "marked out of date": "would mark out of date"} if dry_run else {}
    taken: dict[str, str] = {}
    for name, path in sorted(runs):
        try:
            did, rest = publish_one(path, client, have, taken, name, states, dry_run=dry_run)
        except NotSent as e:
            did, rest = "not sent", str(e)
        except hub.HubRejected as e:
            if e.status in (401, 403):
                raise hub.TokenRefused(f"the hub refused the service token ({_printable(str(e))})") from e
            did, rest = "not sent", _printable(str(e))
        tally[did] += 1
        print(f"{name}: {words.get(did, did)}: {rest}", flush=True)
    for name, _ in orphans:
        tally["not sent"] += 1
        print(f"{name}: not sent: it has no run file; run `confirm` again")
    shown = ", ".join(f"{n} {words.get(k, k)}" for k, n in tally.items() if n)
    print(f"{len(runs) + len(orphans)} report(s): {shown}." + (" Nothing was posted." if dry_run else ""))
    return 1 if tally["not sent"] else 0


# --------------------------------------------------------------------------- restoring


def _is(value, *types) -> bool:
    """``isinstance`` where a boolean is not a number."""
    return isinstance(value, types) and (bool in types or not isinstance(value, bool))


def _figures_ok(result) -> bool:
    text, number, none = (str,), (int, float), type(None)
    fields = {"title": text, "setting": (*text, none), "average": number, "low": (*number, none),
              "high": (*number, none), "by_year": (dict,), "missed": (list,), "stress": (list, none),
              "model_git_sha": (*text, none), "population_git_sha": (*text, none),
              "population_created_at": (*text, none), "code_dirty": (bool, none)}
    return (isinstance(result, dict) and all(k in result and _is(result[k], *t) for k, t in fields.items())
            and all(re.fullmatch(r"\d{4}", k) and _is(v, *number) for k, v in result["by_year"].items())
            and all(_is(y, str) for y in result["missed"])
            and (result["stress"] is None
                 or (len(result["stress"]) == 2 and all(_is(n, int) for n in result["stress"])))
            and all(_SHA.fullmatch(result[k] or "") for k in ("model_git_sha", "population_git_sha")))


def restorable(record: dict, ident: str) -> tuple[str, bytes, dict, str | None]:
    """(name, the reading's bytes, the run file to write, the custom population it was scored on), from a
    record the hub sent. Raises :class:`NotSent`."""
    reading, run = record.get("reading"), record.get("run")
    if not isinstance(reading, str) or not isinstance(run, dict):
        raise NotSent("the hub's record has no reading or no run file")
    try:
        data = reading.encode("utf-8")
        name = json.loads(reading)["name"]
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise NotSent("the reading is not one `ask` wrote") from e
    if not isinstance(name, str) or not ask._NAME.fullmatch(name):
        raise NotSent("the reading's name is not a report name")
    if hashlib.sha256(data).hexdigest() != run.get("reading_sha256"):
        raise NotSent("the reading does not match its sha256")
    number, none = (int, float), type(None)
    fields = {"raise": (*number, none), "set": (*number, none), "every_year": (bool,), "title": (str, none),
              "no_pdf": (bool,), "no_stress": (bool,), "population": (str, none), "date": (str,)}
    if (run.get("version") != ask.RUN_VERSION or not all(k in run and _is(run[k], *t) for k, t in fields.items())
            or not _figures_ok(run.get("result"))):
        raise NotSent("the run file is not one this version wrote")
    clean = {"version": ask.RUN_VERSION, **{k: run.get(k) for k in refresh._SETTINGS}}
    clean["reading"], clean["population"] = f"{name}.reading.json", None
    try:
        for key in ("raise", "set"):
            clean[key] = None if clean[key] is None else float(clean[key])
        if estimate_id(clean) != ident:
            raise NotSent("the reading and settings do not make this id")
    except (ValueError, OverflowError) as e:
        raise NotSent("the run file holds a figure that is not a number") from e
    return name, data, clean, run["population"]


def _write_pair(home: Path, name: str, reading: bytes, run: dict) -> Path:
    """Both files or neither, and never over a file that is there."""
    text = (json.dumps(run, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    files = [(home / f"{name}.reading.json", reading), (home / f"{name}.run.json", text)]
    try:
        home.mkdir(parents=True, exist_ok=True)
        if there := [p for p, _ in files if p.exists() or p.is_symlink()]:
            raise NotSent(f"{there[0]} is already there; nothing was overwritten")
        for path, data in files:
            with path.open("xb") as f:
                f.write(data)
    except (OSError, UnicodeError) as e:
        raise NotSent(f"cannot write under {home} ({getattr(e, 'strerror', None) or e})") from e
    return files[1][0]


def restore(root: Path, client: hub.HubClient) -> int:
    found, failed = [], 0
    for row in _listing(client):
        ident = row.get("id")
        try:
            if not isinstance(ident, str) or not _ID.fullmatch(ident):
                raise NotSent("the hub listed an id that is not an estimate id")
            try:
                record = client.get(id=ident).get("estimate")
            except hub.HubRejected as e:
                if e.status in (401, 403):
                    raise hub.TokenRefused(f"the hub refused the service token ({_printable(str(e))})") from e
                raise NotSent(_printable(str(e))) from e
            if not isinstance(record, dict):
                raise NotSent("the hub's answer has no `estimate`")
            found.append((ident, *restorable(record, ident)))
        except NotSent as e:
            failed += 1
            shown = ident if isinstance(ident, str) and _ID.fullmatch(ident) else "?"
            print(f"{shown}: not restored: {e}")
    names = [f[1] for f in found]
    done = 0
    for ident, name, reading, run, population in sorted(found, key=lambda f: (f[1], f[0])):
        # settings of one reading share its name, so each then gets a folder of its own
        home = root / name / ident if names.count(name) > 1 else root / name
        try:
            path = _write_pair(home, name, reading, run)
        except NotSent as e:
            failed += 1
            print(f"{ident} ({name}): not restored: {e}")
            continue
        done += 1
        print(f"{ident} ({name}): restored {path}")
        if population:
            print(f"  It was scored on a population of its own ({_printable(population)}); "
                  "`refresh` will use the default one.")
    print(f"{done} restored, {failed} not restored.")
    if done:
        print("The pages are not restored. Rebuild them with:\n  "
              f"{shlex.join(['python', '-m', 'fiscal_notes', 'refresh', str(root)])}")
    return 1 if failed else 0


# --------------------------------------------------------------------------- the command


def cmd_publish(args, client: hub.HubClient | None = None, *, states: Callable | None = None,
                runner: Callable | None = None) -> int:
    public_flag, preview = getattr(args, "public", False), getattr(args, "preview", None)
    if public_flag or preview:
        from fiscal_notes import public

        return public.cmd_public(args, client, states=states, runner=runner)
    if args.restore and (args.paths or args.dry_run):
        print("ERROR: --restore takes a directory and no PATH or --dry-run", file=sys.stderr)
        return ask.EXIT_USAGE
    roots = [Path(p) for p in args.paths] or [runs_dir() / "fiscal_notes" / "ask"]
    for root in roots:
        if args.paths and not (root.is_dir() or (root.is_file() and root.name.endswith(".run.json"))):
            print(f"ERROR: {root} is not a directory or a .run.json file", file=sys.stderr)
            return ask.EXIT_USAGE
    url = args.hub or hub.DEFAULT_HUB
    try:
        client = client or hub.HubClient(url, route=ROUTE)
        if args.restore:
            print(f"Restoring from {url}")
            return restore(Path(args.restore), client)
        runs, orphans = refresh.find(roots)
        if not runs and not orphans:
            print(f"No reports under {', '.join(map(str, roots))}.")
            return 0
        print(f"{'DRY RUN, nothing is posted: ' if args.dry_run else ''}hub {url}")
        return publish(runs, orphans, client, functools.cache(states or freshness.population_state),
                       dry_run=args.dry_run)
    except hub.HubError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
