"""Fetch DOTAX's monthly collections from its Looker Studio portal.

DOTAX stopped posting the monthly ``collec`` report after December 2025. Its
collections now live only in the "DOTAX Collections Portal" dashboard, linked
from https://tax.hawaii.gov/data-dashboard/ ("Tax Collections Data"). The
dashboard says January to October 2026 are preliminary and cover only the
major state taxes, so this file holds four series: general excise and use,
individual income, transient accommodations and corporate income.

How the data is fetched
-----------------------
The dashboard's charts load through POSTs to ``batchedDataV2``. Replaying the
table chart's request with plain HTTP returns the same answer with no cookies
and no login, so that is the primary path (``fetch_by_http``; the request
body is bundled in ``data/monthly_portal_request.json``). If DOTAX rebuilds
the dashboard (new component or data source ids), the replay fails; the
fallback (``fetch_by_browser``) loads the page in headless Chromium, which
needs the optional ``refresh`` extra (Playwright) and
``playwright install chromium``, picks the chart data off the network by its
shape, and saves its request body so the next run can go back to plain HTTP.

Each response body starts ``)]}'`` and then JSON: ``dataResponse[].dataSubset[]
.dataset.tableDataset`` with ``column[]``, each column holding one of
``dateColumn`` / ``stringColumn`` / ``doubleColumn`` with ``values``, and a
``nullIndex`` listing the row positions that are null. The values are packed
WITHOUT the nulls, so a column with nulls has fewer values than rows.

Guards: the script exits nonzero and keeps the committed file when the tax
names are not the four expected, a month is missing or repeated, a value is not
a number (positive, except net corporate income), the months do not run without a gap, the series would lose
months the committed file has, or any month the monthly bundle also holds
differs from it by more than 0.1 percent.

``--if-new`` rewrites the file only when a month or a value changed (the portal
revises preliminary months), so a quiet month leaves no diff.

Run: ``python -m state_revenue.scripts.refresh_monthly_portal [--if-new]``
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

from state_revenue import tracker

PORTAL_URL = ("https://datastudio.google.com/reporting/1zq4f0MPndhtJcl7lhXXR4NR6jwH4xPQV/page/br2GB"
              "?s=iDbRhECuOm4")
DASHBOARD_PAGE = "https://tax.hawaii.gov/data-dashboard/"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_PATH = DATA_DIR / "monthly_portal.json"
REQUEST_PATH = DATA_DIR / "monthly_portal_request.json"

#: The portal's tax names -> the keys the COR line items and the ledger use.
TAX_NAMES = {
    "General Excise & Use": "general_excise",
    "Individual Income": "individual_income",
    "Transient Accommodation": "transient_accommodations",
    "Corporate Income": "corporate_income",
}
#: A month the bundle and the portal both hold must agree this closely.
BUNDLE_TOLERANCE = 0.001
#: The bundle and the portal overlap Jul-Dec 2025; fewer shared months than
#: this means the portal's window moved and the check proves nothing.
MIN_OVERLAP_MONTHS = 3


COLUMN_KINDS = ("dateColumn", "stringColumn", "doubleColumn")


class PortalError(ValueError):
    """The portal's answer is not the table this script reads (or fails a guard)."""


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

def strip_prefix(text: str) -> str:
    """Drop the anti-XSSI line (``)]}'``) Google puts before the JSON."""
    text = text.lstrip()
    if text.startswith(")]}'"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    return text


def column_values(col: dict, size: int) -> tuple[str, list]:
    """One column as ``(kind, values)``, one value per row, ``None`` where the
    column is null. ``nullIndex`` lists the null row positions and the packed
    ``values`` omit them."""
    kind = next((k for k in COLUMN_KINDS if k in col), None)
    if kind is None:
        raise PortalError(f"column of an unknown kind: {sorted(col)}")
    packed = col[kind].get("values", [])
    nulls = set(col.get("nullIndex", []))
    if len(packed) != size - len(nulls):
        raise PortalError(f"{kind}: {len(packed)} values for {size} rows with {len(nulls)} null")
    it = iter(packed)
    return kind, [None if i in nulls else next(it) for i in range(size)]


def table_datasets(payload: dict):
    """Every ``tableDataset`` in a parsed response, as a list of ``(kind,
    values)`` columns. A dataset whose columns disagree about the row count
    (``len(values) + len(nullIndex)``) is skipped."""
    for resp in payload.get("dataResponse", []):
        for sub in resp.get("dataSubset", []):
            td = sub.get("dataset", {}).get("tableDataset")
            if not td:
                continue
            cols = td.get("column", [])
            sizes = set()
            for c in cols:
                kind = next((k for k in COLUMN_KINDS if k in c), None)
                if kind:
                    sizes.add(len(c[kind].get("values", [])) + len(c.get("nullIndex", [])))
            if len(sizes) == 1:
                size = sizes.pop()
                yield [column_values(c, size) for c in cols]


def find_collections_rows(text: str) -> list[tuple[str, str, float]]:
    """The ``(month, tax name, USD)`` rows of the response's collections table:
    the dataset of one date column, one string column and one number column
    whose names are the four taxes. Raises ``PortalError`` if none is."""
    try:
        payload = json.loads(strip_prefix(text))
    except json.JSONDecodeError as exc:
        raise PortalError(f"the response is not JSON: {exc}") from exc
    found = None
    for cols in table_datasets(payload):
        kinds = [k for k, _ in cols]
        if kinds != ["dateColumn", "stringColumn", "doubleColumn"]:
            continue
        names = {v for v in cols[1][1] if v is not None}
        if not names & set(TAX_NAMES):
            continue
        rows = [(d, n, v) for d, n, v in zip(cols[0][1], cols[1][1], cols[2][1], strict=True)]
        found = rows if found is None or len(rows) > len(found) else found
    if found is None:
        raise PortalError("no table of (date, tax, amount) rows in the response")
    return found


def build_months(rows: list[tuple[str, str, float]]) -> dict[str, dict[str, float]]:
    """``{"YYYY-MM": {tax key: USD}}`` from the table rows, after the guards on
    names, repeats, gaps and values."""
    names = {n for _, n, _ in rows}
    if names != set(TAX_NAMES):
        raise PortalError(f"tax names {sorted(map(str, names))} are not the expected {sorted(TAX_NAMES)}")
    months: dict[str, dict[str, float]] = {}
    for d, name, value in rows:
        if d is None or len(str(d)) < 7 or str(d)[4] != "-":
            raise PortalError(f"a row has the date {d!r}")
        key, tax = str(d)[:7], TAX_NAMES[name]
        if value is None or not isinstance(value, (int, float)) or value != value:
            raise PortalError(f"{name} {d}: {value!r} is not an amount")
        if value <= 0 and tax != "corporate_income":
            # corporate income is net of refunds and has had a negative month
            raise PortalError(f"{name} {d}: {value!r} is not a positive amount")
        if tax in months.setdefault(key, {}):
            raise PortalError(f"{name} {key} appears twice")
        months[key][tax] = float(value)
    short = {m: sorted(set(TAX_NAMES.values()) - set(v)) for m, v in months.items() if len(v) != len(TAX_NAMES)}
    if short:
        raise PortalError(f"months missing a tax: {short}")
    ordered = sorted(months)
    expected = tracker.month_range(ordered[0], ordered[-1])
    if ordered != expected:
        raise PortalError(f"months are not consecutive: missing {sorted(set(expected) - set(ordered))}")
    return {m: months[m] for m in ordered}


def check_against_bundle(months: dict[str, dict[str, float]], bundle: dict[str, dict[str, float]]) -> None:
    """The months the monthly bundle also holds must agree with it."""
    shared = sorted(set(months) & set(bundle))
    if len(shared) < MIN_OVERLAP_MONTHS:
        raise PortalError(f"only {len(shared)} months overlap the bundle; cannot check the portal against it")
    for m in shared:
        for tax, value in months[m].items():
            ref = bundle[m][tax]
            if abs(value / ref - 1) > BUNDLE_TOLERANCE:
                raise PortalError(f"{tax} {m}: portal {value:,.0f} vs bundle {ref:,.0f} "
                                  f"({100 * (value / ref - 1):+.2f}%) is outside {100 * BUNDLE_TOLERANCE}%")


def build_payload(months: dict[str, dict[str, float]], bundle_last: str, fetched: date) -> dict:
    """The committed JSON: each month flagged ``preliminary`` when it comes
    after the bundle's last complete month."""
    return {
        "source": PORTAL_URL,
        "dashboard_page": DASHBOARD_PAGE,
        "fetch_date": fetched.isoformat(),
        "units": "USD, gross cash collections by tax in deposit month",
        "note": ("DOTAX Collections Portal (Looker Studio). Collections are final through the bundle's last "
                 "complete month and preliminary after it; the portal covers only the major state taxes. "
                 "Individual income and corporate income are net of refunds."),
        "bundle_last_complete_month": bundle_last,
        "months": {m: {**{k: round(v, 2) for k, v in vals.items()}, "preliminary": m > bundle_last}
                   for m, vals in months.items()},
    }


def same_data(a: dict | None, b: dict) -> bool:
    return a is not None and a.get("months") == b["months"]


def check_not_shorter(old: dict | None, new_months: dict) -> None:
    if old and (lost := sorted(set(old.get("months", {})) - set(new_months))):
        raise PortalError(f"the new series has lost {len(lost)} months the committed file has ({lost[0]} ...)")


# ---------------------------------------------------------------------------
# fetching
# ---------------------------------------------------------------------------

def fetch_by_http(request: dict, *, retries: int = 3) -> str:
    """Replay the table chart's request. No cookies, no login."""
    data = json.dumps(request["body"]).encode()
    req = urllib.request.Request(request["url"], data=data, headers={
        "content-type": "application/json", "user-agent": "Mozilla/5.0 (state_revenue refresh)"})
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode()
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429:
                break
            time.sleep(2 * (attempt + 1))
    raise PortalError(f"the replayed request failed: {last}")


def fetch_by_browser() -> tuple[str, dict]:
    """Load the dashboard in headless Chromium and return the collections
    response and the request that produced it."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise PortalError("the replay failed and Playwright is not installed "
                          "(uv sync --extra refresh; playwright install chromium)") from exc
    captured: list[tuple[str, str, str]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page()

        def on_response(r):
            if "batchedDataV2" in r.url and r.request.post_data:
                try:
                    captured.append((r.url.split("?")[0], r.request.post_data, r.text()))
                except Exception:   # noqa: BLE001, a response that closed with the page
                    pass

        pg.on("response", on_response)
        # networkidle never comes: the dashboard polls.
        pg.goto(PORTAL_URL, wait_until="domcontentloaded", timeout=90_000)
        for _ in range(12):
            pg.wait_for_timeout(5_000)
            if any(_is_collections(t) for _, _, t in captured):
                break
        browser.close()
    for url, post, text in captured:
        if _is_collections(text):
            return text, {"url": url, "body": json.loads(post)}
    raise PortalError(f"the browser saw {len(captured)} data responses and none was the collections table")


def _is_collections(text: str) -> bool:
    try:
        find_collections_rows(text)
        return True
    except PortalError:
        return False


def fetch() -> tuple[str, dict | None]:
    """The collections response, by replay if it works, else by browser.
    Returns the text and, when the browser had to be used, the new request."""
    if REQUEST_PATH.exists():
        try:
            text = fetch_by_http(json.loads(REQUEST_PATH.read_text()))
            find_collections_rows(text)
            return text, None
        except PortalError as exc:
            print(f"replay failed ({exc}); trying the browser", file=sys.stderr)
    text, request = fetch_by_browser()
    return text, request


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--if-new", action="store_true",
                    help="write only if a month or a value differs from the committed file")
    args = ap.parse_args(argv)

    old = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else None
    try:
        text, new_request = fetch()
        months = build_months(find_collections_rows(text))
        bundle, bundle_last = tracker.bundle_monthly()
        check_against_bundle(months, bundle)
        check_not_shorter(old, months)
    except PortalError as exc:
        print(f"refresh_monthly_portal: refusing to write: {exc}", file=sys.stderr)
        return 1
    payload = build_payload(months, bundle_last, date.today())
    if new_request is not None:
        REQUEST_PATH.write_text(json.dumps(new_request, indent=1) + "\n")
        print(f"saved the dashboard's current request to {REQUEST_PATH.name}")
    if args.if_new and same_data(old, payload):
        print(f"no new months or revisions (latest {max(months)}); {OUT_PATH.name} unchanged")
        return 0
    OUT_PATH.write_text(json.dumps(payload, indent=1) + "\n")
    prelim = [m for m, v in payload["months"].items() if v["preliminary"]]
    print(f"wrote {OUT_PATH.name}: {min(months)} to {max(months)}, {len(prelim)} preliminary months")
    return 0


if __name__ == "__main__":
    sys.exit(main())
