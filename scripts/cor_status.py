"""Does main have what the Council on Revenues has posted? Run by the ``cor-watch`` workflow every weekday.

    python scripts/cor_status.py            # print what is wrong; exit 0 either way
    python scripts/cor_status.py --issue    # and keep one GitHub issue (label ``cor-watch``) saying so

``scripts/cor_watch.py`` on the Mac mini does the updating. This looks from outside, so it also catches the mini being off,
the job failing, and what needs a person: wording nobody has read, an Act 24 total no slides confirm, slides that never
show the split, a letter that is overdue. The issue opens, changes and closes with the list. If someone closes it, it stays
closed until the list is different.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from state_revenue import cor_acts
from state_revenue.scripts.refresh_annual_collections import USER_AGENT
from state_revenue.scripts.refresh_cor_acts import council_pages, file_date, pdf_links

REPO = Path(__file__).resolve().parent.parent
LABEL, OWNER = "cor-watch", "dtomkatsu"
GRACE = 4                                        # days the mini has to land something (a weekend and a failed try)
LONGEST_GAP = 155                                # days between letters; the longest since 2019 is about 130
SPLIT_WAIT = 14
WAITS = (300, 900, 1800)                         # seconds before asking a server that refuses again, for the whole run


def ask(cache: str, waits: list[int], *cmd: str) -> subprocess.CompletedProcess:
    """One step's ``--check``, asked again after each of ``waits`` while it fails. The steps share the list, so a run never
    outlasts the workflow's time limit, which would end it before it could report anything."""
    while True:
        p = subprocess.run([sys.executable, *cmd, "--check", "--cache", cache], cwd=REPO, capture_output=True, text=True)
        print(p.stdout + p.stderr[-1500:], flush=True)
        if p.returncode in (0, 10, 11) or not waits:
            return p
        time.sleep(waits.pop(0))


def posted_days_ago(url: str) -> float:
    """Days since the file was put up; a large number if the server does not say."""
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            when = parsedate_to_datetime(r.headers["Last-Modified"])
        return (datetime.now(timezone.utc) - when).total_seconds() / 86400
    except (OSError, TypeError, ValueError):
        return 999.0


def without_a_letter(page: str, newest: str, today: date) -> list[str]:
    """Meetings after ``newest`` whose forecast attachments are up, with no letter found well after the meeting."""
    days = {file_date(u) for u, _ in pdf_links(page) if "attach" in u.lower() and "tpi" not in u.lower()}
    return [d.isoformat() for d in sorted(d for d in days if d) if d.isoformat() > newest and (today - d).days >= 7 + GRACE]


def problems(letters: subprocess.CompletedProcess, act24: subprocess.CompletedProcess, history: list[dict], page: str,
             today: date, age: Callable[[str], float]) -> list[str]:
    out = []
    if letters.returncode not in (0, 10):
        out.append(f"The Council's page could not be read: {_last(letters)[:300]}")
    for line in letters.stdout.splitlines():
        if line.startswith("CHANGE ") and age(line.split()[-1]) >= GRACE:
            out.append(f"Not on main yet: {line.removeprefix('CHANGE ')}")
        if line.startswith("UNREAD "):
            out.append(f"A letter this cannot read: {line.removeprefix('UNREAD ')}")
    newest = max(r["letter_date"] for r in history)
    waited = (today - date.fromisoformat(newest)).days
    out += [f"The forecast for the {m} meeting is posted, but no letter to the Governor was found" for m in
            without_a_letter(page, max(r["meeting"] for r in history), today)]
    if waited > LONGEST_GAP:
        out.append(f"No letter since the one of {newest}, longer than any gap since 2019")
    out += [f"No number for {r['act']} in the letter of {newest}, because of its wording: {r['review'][:300]}"
            for r in history if r["letter_date"] == newest and r["review"]]
    if act24.returncode == 10 and waited >= GRACE:
        out.append(f"Not on main yet: {_last(act24)}")
    elif act24.returncode not in (0, 10):
        out.append(f"Act 24: {_last(act24)[:400]}")
    elif "do not show the split" in _last(act24) and waited >= SPLIT_WAIT:
        out.append("The state's Act 24 total is entered, but its slides have not shown the split into brackets and credits. "
                   "To enter it by hand, edit dotax_act24_estimate.csv and dotax_act24_source.json.")
    return out


def _last(p: subprocess.CompletedProcess) -> str:
    return (p.stderr.strip() if p.returncode == 1 and p.stderr.strip() else p.stdout.strip() or "no output").splitlines()[-1]


def body_of(found: list[str]) -> str:
    return ("\n".join(f"- [ ] {p}" for p in found) + "\n\nFrom `scripts/cor_status.py`. `scripts/cor_watch.py` on the Mac "
            "mini does the updating (log: `~/Library/Logs/cor-watch.log`). This closes by itself once the list is empty; "
            "close it to dismiss these.")


def _gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True, cwd=REPO).stdout


def keep_issue(found: list[str], gh: Callable[..., str] = _gh) -> str:
    last = json.loads(gh("issue", "list", "--label", LABEL, "--state", "all", "--limit", "1", "--json", "number,state,body"))
    issue = last[0] if last else None
    is_open = bool(issue) and issue["state"].upper() == "OPEN"
    if not found:
        if is_open:
            gh("issue", "close", str(issue["number"]), "--comment", "Main has everything the Council has posted.")
            return "closed"
        return "nothing to report"
    body = body_of(found)
    if issue and issue["body"].replace("[x]", "[ ]").replace("\r", "").strip() == body.strip():
        return "already reported"
    if is_open:
        gh("issue", "edit", str(issue["number"]), "--body", body)
        gh("issue", "comment", str(issue["number"]), "--body", "The list changed:\n\n" + "\n".join(f"- {p}" for p in found))
        return "updated"
    gh("label", "create", LABEL, "--color", "D93F0B", "--description", "Council on Revenues letters need attention", "--force")
    gh("issue", "create", "--title", "Council on Revenues: something needs a look", "--label", LABEL, "--assignee", OWNER,
       "--body", body)
    return "opened"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--issue", action="store_true", help="open, change or close the GitHub issue")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="cor_status_") as cache:
        waits = list(WAITS)
        letters = ask(cache, waits, "-m", "state_revenue.scripts.refresh_cor_acts")
        act24 = ask(cache, waits, "scripts/update_act24_state_estimate.py")
        page = council_pages(Path(cache))[0] if letters.returncode in (0, 10) else ""
    with cor_acts.ESTIMATES.open(encoding="utf-8", newline="") as f:
        history = list(csv.DictReader(f))
    found = problems(letters, act24, history, page, datetime.now(timezone.utc).date(), posted_days_ago)
    print("\n".join(f"PROBLEM {p}" for p in found) or "main has everything the Council has posted")
    if args.issue:
        print("issue:", keep_issue(found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
