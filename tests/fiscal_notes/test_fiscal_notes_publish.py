"""``publish`` and ``publish --restore``, offline: real report files from canned answers, a fake hub that holds
each body to the estimates contract, and one run over a local HTTP server."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_fiscal_notes_ask import CG_BLANK, CG_TEXT
from test_fiscal_notes_refresh import BEHIND, CURRENT_STATE, do, make, scorer_of

from fiscal_notes import freshness, hub, publish
from fiscal_notes.cli import main

CREDS = ("client-id-value", "s3cret-token-value")


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROME_BIN", "/nonexistent/chrome")
    monkeypatch.setenv("CF_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(freshness, "changed_since", lambda *a, **k: [])
    monkeypatch.delenv("CF_ACCESS_CLIENT_ID", raising=False)
    monkeypatch.delenv("CF_ACCESS_CLIENT_SECRET", raising=False)
    monkeypatch.setattr(hub, "ENV_FILE", Path("/nonexistent/fiscal-notes/hub.env"))

    def boom(*a, **k):
        raise AssertionError("a test reached for the real token")

    monkeypatch.setattr(hub, "_security", boom)


def js(value):
    """As the hub gives back parsed JSON: 14.0 comes back as 14."""
    return json.loads(json.dumps(value), parse_float=lambda s: int(float(s)) if float(s).is_integer() else float(s))


class FakeHub:
    def __init__(self):
        self.records: dict[str, dict] = {}
        self.posts: list[dict] = []
        self.gets: list[str] = []
        self.answer = {}          # id -> (status, error) instead of accepting the post

    def __call__(self, method, url, headers, body, timeout):
        parts = urllib.parse.urlsplit(url)
        assert parts.path == "/api/events-sync/estimates"
        assert headers["CF-Access-Client-Id"] == CREDS[0]
        if method == "GET":
            self.gets.append(parts.query)
            if not parts.query:
                return self.json(200, {"estimates": [{"id": i, "hash": r["hash"], "status": r["status"],
                                                      "updated_at": "t"} for i, r in self.records.items()]})
            ident = urllib.parse.parse_qs(parts.query)["id"][0]
            r = self.records[ident]
            return self.json(200, {"estimate": {"id": ident, **{k: r[k] for k in ("reading", "run", "score", "hash") if k in r}}})
        sent = json.loads(body)
        self.posts.append(sent)
        if sent["id"] in self.answer:
            status, error = self.answer[sent["id"]]
            return self.json(status, {"error": error})
        assert re.fullmatch(r"pe_[0-9a-f]{16}", sent["id"])
        if sent["status"] == "out_of_date":
            assert set(sent) == {"id", "status", "reason"} and len(sent["reason"]) <= 2000
            self.records[sent["id"]]["status"] = "out_of_date"
        else:
            assert set(sent) == {"id", "status", "hash", "reading", "run", "score", "html", "note", "link", "bill"}
            assert sent["status"] == "current" and re.fullmatch(r"[0-9a-f]{64}", sent["hash"])
            assert hashlib.sha256(sent["reading"].encode()).hexdigest() == sent["run"]["reading_sha256"]
            assert "last_refresh" not in sent["run"]
            assert sent["link"].startswith("https://hawaii-appleseed.github.io/")
            self.records[sent["id"]] = js(sent)
        return self.json(200, {"id": sent["id"], "status": sent["status"], "changed": True, "review": "unreviewed"})

    @staticmethod
    def json(status, value):
        return status, "application/json", json.dumps(value)


def client_for(fake):
    return hub.HubClient("https://hub.example", credentials=CREDS, transport=fake, route=publish.ROUTE)


def send(fake, *paths, dry_run=False, restore=None, state=CURRENT_STATE):
    a = type("A", (), {"paths": [str(p) for p in paths], "hub": "https://hub.example", "dry_run": dry_run,
                       "restore": None if restore is None else str(restore)})()
    return publish.cmd_publish(a, client_for(fake), states=lambda d: state)


def test_send_then_unchanged(tmp_path, capsys):
    make(tmp_path)
    fake, out = FakeHub(), tmp_path / "out"
    capsys.readouterr()
    assert send(fake, out) == 0
    shown = capsys.readouterr().out
    assert "a_plan: sent: pe_" in shown and "new; review: unreviewed" in shown and "1 report(s): 1 sent." in shown
    body = fake.posts[0]
    run = json.loads((out / "a_plan.run.json").read_text())
    key = json.dumps([run["reading_sha256"], None, None, False], separators=(",", ":"))
    assert body["id"] == "pe_" + hashlib.sha256(key.encode()).hexdigest()[:16]
    assert body["reading"].encode() == (out / "a_plan.reading.json").read_bytes()
    assert body["html"] == (out / "a_plan.report.html").read_text() and body["link"] in body["html"]
    assert body["note"] == (out / "a_plan.note.md").read_text()
    assert body["score"] == json.loads((out / "a_plan.score.json").read_text()) and body["bill"] is None
    assert body["run"]["reading"] == "a_plan.reading.json" and body["run"]["population"] is None
    assert body["hash"] == publish.content_hash(body)

    assert send(fake, out) == 0 and len(fake.posts) == 1
    assert "a_plan: unchanged" in capsys.readouterr().out
    make(tmp_path)                       # the same plan made again today
    assert send(fake, out) == 0 and len(fake.posts) == 1


def test_the_id_writes_numbers_as_javascript_does():
    run = {"reading_sha256": "ab", "raise": 0.0, "set": None, "every_year": True}
    assert publish.estimate_id(run) == "pe_" + hashlib.sha256(b'["ab",0,null,true]').hexdigest()[:16]


def test_the_hash_covers_all_but_itself():
    body = {"id": "i", "hash": "x", "html": "h", "run": {"b": 1, "a": 2}}
    assert publish.content_hash(body) == publish.content_hash({"run": {"a": 2, "b": 1}, "html": "h", "id": "i"})
    for key in ("id", "html", "run"):
        assert publish.content_hash({**body, key: "other"}) != publish.content_hash(body)


def test_nothing_of_this_machine_is_sent(tmp_path):
    population = tmp_path / "my_population"
    make(tmp_path, population=str(population))
    fake = FakeHub()
    assert send(fake, tmp_path / "out") == 0
    sent = publish._DATA_URI.sub("", json.dumps(fake.posts, ensure_ascii=False))
    for word in (str(tmp_path), str(Path.home()), str(freshness.REPO), "/Users/", "/var/folders/", "/private/"):
        assert word not in sent, word
    assert not [w.pattern for w in publish.machine_words() if w.search(sent)]
    assert fake.posts[0]["run"]["population"] == "my_population"


@pytest.mark.parametrize("leak", ["/Users/someone/plan.txt", "/home/someone/x", "HOME"])
def test_a_report_that_holds_a_path_is_not_sent(tmp_path, capsys, leak):
    make(tmp_path)
    note = tmp_path / "out" / "a_plan.note.md"
    note.write_text(note.read_text() + (str(Path.home()) if leak == "HOME" else leak))
    fake = FakeHub()
    capsys.readouterr()
    assert send(fake, tmp_path / "out") == 1 and not fake.posts
    assert "not sent: a machine path or user name is in: note" in capsys.readouterr().out


def test_a_whole_bill_is_named():
    assert publish._bill("BILL: HB476 SD1 (2026 session)\nTITLE: x\n") == {"bill": "HB476", "year": 2026,
                                                                           "draft": "SD1"}
    assert publish._bill("BILL: SB12 Introduced (2025 session)")["draft"] == ""
    assert publish._bill("The top rate is 14 per cent.") is None


def test_stale_is_not_sent(tmp_path, capsys):
    make(tmp_path)
    fake = FakeHub()
    capsys.readouterr()
    assert send(fake, tmp_path / "out", state=BEHIND) == 1 and not fake.posts
    shown = capsys.readouterr().out
    assert "not sent: out of date, run `refresh` first" in shown and "f0.py" in shown


def test_a_failed_refresh_marks_only_what_the_hub_has(tmp_path, capsys):
    for name in ("a_plan", "b_plan"):
        make(tmp_path, name=name)
    out, fake = tmp_path / "out", FakeHub()
    assert send(fake, out / "a_plan.run.json") == 0
    assert do(out, scorer=scorer_of(fail=("a_plan", "b_plan"))) == 1
    capsys.readouterr()
    assert send(fake, out) == 1
    shown = capsys.readouterr().out
    assert "a_plan: marked out of date: cannot score a_plan.spec.yaml <today>" in shown
    assert "b_plan: not sent:" in shown and "never had it" in shown
    assert fake.posts[-1]["status"] == "out_of_date" and str(tmp_path) not in fake.posts[-1]["reason"]
    posts = len(fake.posts)
    assert send(fake, out / "a_plan.run.json") == 0 and len(fake.posts) == posts
    assert do(out) == 0                                   # rebuilt: the same figures, sent over the mark
    assert send(fake, out) == 0 and {r["status"] for r in fake.records.values()} <= {"current"}


def test_refresh_names_publish_only_when_a_report_moved(tmp_path, capsys):
    make(tmp_path)
    capsys.readouterr()
    assert do(tmp_path / "out") == 0 and "fiscal_notes publish" not in capsys.readouterr().out
    assert do(tmp_path / "out", scorer=scorer_of(mid=(11.0, 21.0, 31.0, 41.0, 51.0))) == 0
    assert "python -m fiscal_notes publish" in capsys.readouterr().out


def test_dry_run_posts_nothing(tmp_path, capsys):
    make(tmp_path)
    fake = FakeHub()
    capsys.readouterr()
    assert send(fake, tmp_path / "out", dry_run=True) == 0 and not fake.posts
    shown = capsys.readouterr().out
    assert "a_plan: would send: pe_" in shown and "html " in shown and "bytes in all" in shown
    assert "Nothing was posted." in shown


def test_over_a_cap(tmp_path, capsys, monkeypatch):
    make(tmp_path)
    fake = FakeHub()
    size = len((tmp_path / "out" / "a_plan.note.md").read_text())
    monkeypatch.setitem(publish.CAPS, "note", size - 1)
    capsys.readouterr()
    assert send(fake, tmp_path / "out") == 1 and not fake.posts
    assert f"too large: note is {size:,} characters" in capsys.readouterr().out
    monkeypatch.setitem(publish.CAPS, "note", size)
    monkeypatch.setattr(publish, "ROW_CAP", 10)
    assert send(fake, tmp_path / "out") == 1 and "the whole post is" in capsys.readouterr().out


def test_one_rejected_does_not_stop_the_others(tmp_path, capsys):
    make(tmp_path, name="a_plan")
    make(tmp_path, name="b_plan", text=CG_TEXT, reply=CG_BLANK, raise_=50.0)
    out, fake = tmp_path / "out", FakeHub()
    first = publish.estimate_id(json.loads((out / "a_plan.run.json").read_text()))
    fake.answer[first] = (400, "bad body\x1b[2J")
    capsys.readouterr()
    assert send(fake, out) == 1 and len(fake.posts) == 2 and len(fake.records) == 1
    shown = capsys.readouterr().out
    assert "a_plan: not sent: hub answered 400: bad body" in shown and "\x1b" not in shown
    assert "b_plan: sent" in shown


def test_two_copies_of_one_report_are_one_record(tmp_path, capsys):
    make(tmp_path)
    shutil.copytree(tmp_path / "out", tmp_path / "out" / "copy")
    fake = FakeHub()
    capsys.readouterr()
    assert send(fake, tmp_path / "out") == 1 and len(fake.posts) == 1
    assert "the same reading and settings as a_plan" in capsys.readouterr().out


@pytest.mark.parametrize("status, ctype, text", [(200, "text/html", "<html>sign in</html>"),
                                                 (403, "application/json", '{"error": "no"}'),
                                                 (404, "application/json", '{"error": "not switched on"}')])
def test_a_hub_that_cannot_be_used(tmp_path, capsys, status, ctype, text):
    make(tmp_path)
    assert send(lambda *a: (status, ctype, text), tmp_path / "out") == 2
    assert "ERROR:" in capsys.readouterr().err


def test_an_unreachable_hub(tmp_path):
    make(tmp_path)

    def down(*a):
        raise hub.NetworkError("refused", sent=False)

    assert send(down, tmp_path / "out") == 2


def test_the_token_goes_only_to_the_listed_hosts():
    assert hub.HubClient(route=publish.ROUTE).url == "https://staff-updates-internal.pages.dev" + publish.ROUTE
    assert hub.HubClient(route=publish.ROUTE).sends_token
    for url in ("http://staff-updates-internal.pages.dev", "https://staff-updates-internal.pages.dev.evil.example",
                "http://127.0.0.1:1"):
        assert not hub.HubClient(url, route=publish.ROUTE).sends_token


def test_usage(tmp_path):
    assert send(FakeHub(), tmp_path / "nowhere") == 2
    assert send(FakeHub(), tmp_path, restore=tmp_path / "r") == 2


# --------------------------------------------------------------------------- restoring


def published(tmp_path):
    """Two settings of one reading, and another report, on a fake hub."""
    make(tmp_path, name="a_plan", text=CG_TEXT, reply=CG_BLANK, raise_=50.0)
    make(tmp_path, name="b_plan")
    out, fake = tmp_path / "out", FakeHub()
    from test_fiscal_notes_ask import args
    from test_fiscal_notes_refresh import loader

    from fiscal_notes import ask
    assert ask.cmd_confirm(args(reading=str(out / "a_plan.reading.json"), raise_=50.0, every_year=True,
                                out=str(out / "every_year")), scorer_of(), scorer_loader=loader()) == 0
    assert send(fake, out) == 0 and len(fake.records) == 3
    return out, fake


def test_round_trip(tmp_path, capsys):
    out, fake = published(tmp_path)
    before = copy.deepcopy(fake.records)
    readings = (out / "a_plan.reading.json").read_bytes()
    shutil.rmtree(out)
    back = tmp_path / "back"
    capsys.readouterr()
    assert send(fake, restore=back) == 0
    shown = capsys.readouterr().out
    assert "3 restored, 0 not restored." in shown and f"python -m fiscal_notes refresh {back}" in shown
    assert (back / "b_plan" / "b_plan.run.json").is_file()
    pair = sorted((back / "a_plan").iterdir())
    assert [p.name for p in pair] == sorted(i for i, r in before.items() if "a_plan" in r["run"]["reading"])
    assert all((p / "a_plan.reading.json").read_bytes() == readings for p in pair)

    assert do(back) == 0
    posts = len(fake.posts)
    capsys.readouterr()
    assert send(fake, back) == 0 and len(fake.posts) == posts
    assert "3 report(s): 3 unchanged." in capsys.readouterr().out


def test_restore_never_overwrites(tmp_path, capsys):
    out, fake = published(tmp_path)
    back = tmp_path / "back"
    (back / "b_plan").mkdir(parents=True)
    (back / "b_plan" / "b_plan.run.json").write_text("mine")
    capsys.readouterr()
    assert send(fake, restore=back) == 1
    assert "already there" in capsys.readouterr().out
    assert [p.name for p in (back / "b_plan").iterdir()] == ["b_plan.run.json"]
    assert (back / "b_plan" / "b_plan.run.json").read_text() == "mine"


@pytest.mark.parametrize("break_, why", [
    (lambda r: r.update(reading=r["reading"].replace("14", "15")), "does not match its sha256"),
    (lambda r: rename(r, "../../escaped"), "not a report name"),
    (lambda r: rename(r, "a/b"), "not a report name"),
    (lambda r: rename(r, "/tmp/x"), "not a report name"),
    (lambda r: r.update(reading="not json"), "not one `ask` wrote"),
    (lambda r: r["run"].update({"raise": "1"}), "not one this version wrote"),
    (lambda r: r["run"]["result"].update(model_git_sha="--output=/tmp/x"), "not one this version wrote"),
    (lambda r: r["run"].update(every_year=True), "do not make this id"),
    (lambda r: r.pop("run"), "no reading or no run file"),
])
def test_restore_trusts_nothing(tmp_path, capsys, break_, why):
    make(tmp_path)
    fake = FakeHub()
    assert send(fake, tmp_path / "out") == 0
    break_(next(iter(fake.records.values())))
    capsys.readouterr()
    assert send(fake, restore=tmp_path / "deep" / "back") == 1
    assert why in capsys.readouterr().out
    assert not (tmp_path / "deep").exists() and not (tmp_path / "escaped").exists()


def rename(record, name):
    reading = json.dumps({**json.loads(record["reading"]), "name": name})
    record["reading"] = reading
    record["run"]["reading_sha256"] = hashlib.sha256(reading.encode()).hexdigest()


def test_restore_ignores_the_paths_and_extras_the_hub_sends(tmp_path, capsys):
    make(tmp_path)
    fake = FakeHub()
    assert send(fake, tmp_path / "out") == 0
    record = next(iter(fake.records.values()))
    record["run"].update(reading="/etc/passwd", population="../../pop", extra="x")
    fake.records["../../x"] = record
    capsys.readouterr()
    assert send(fake, restore=tmp_path / "back") == 1
    shown = capsys.readouterr().out
    assert "not an estimate id" in shown and "population of its own" in shown
    saved = json.loads((tmp_path / "back" / "a_plan" / "a_plan.run.json").read_text())
    assert saved["reading"] == "a_plan.reading.json" and saved["population"] is None and "extra" not in saved


# --------------------------------------------------------------------------- over HTTP


def test_over_a_local_server(tmp_path, capsys, monkeypatch):
    make(tmp_path)
    fake = FakeHub()
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def answer(self):
            body = self.rfile.read(int(self.headers["content-length"])) if self.command == "POST" else None
            seen.append(self.headers["CF-Access-Client-Secret"])
            headers = {"CF-Access-Client-Id": CREDS[0]}
            status, ctype, text = fake(self.command, self.path, headers, body, 5)
            self.send_response(status)
            self.send_header("content-type", ctype)
            self.end_headers()
            self.wfile.write(text.encode())

        do_GET = do_POST = answer

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(freshness, "population_state", lambda d: CURRENT_STATE)
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        assert main(["publish", str(tmp_path / "out"), "--hub", url]) == 0
        assert main(["publish", "--restore", str(tmp_path / "back"), "--hub", url]) == 0
    finally:
        server.shutdown()
        server.server_close()
    assert len(fake.records) == 1 and set(seen) == {"local-mock"}
