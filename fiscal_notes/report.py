"""The report: one self-contained HTML page of a scored plan, and its PDF.

:func:`render_report` is a function of its arguments alone (it reads only the logo and the ʻokina faces that
ship in ``site/assets``): no model call, no clock, no network. Everything that came from a bill or a language
model is escaped. :func:`write_pdf` prints the page with a local headless Chrome, with its own empty profile.

Figures are inline SVG with ``<title>`` tooltips and no script. A figure with text that would be unreadable
scaled down to a phone is drawn twice, and CSS shows one.
"""
from __future__ import annotations

import base64
import datetime as dt
import functools
import html
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from fiscal_notes import freshness
from fiscal_notes.goal import goal_words, sentence
from fiscal_notes.note import (
    FIFTHS_CAVEAT,
    FIFTHS_UNAVAILABLE,
    fifths_lead,
    fifths_title,
    income_range,
    millions,
    signed,
)

ASSETS = Path(__file__).resolve().parents[1] / "site" / "assets"
FONTS = ("https://fonts.googleapis.com/css2?family=Manrope:wght@500;700;800"
         "&family=Poppins:ital,wght@0,400;0,500;0,700;1,400&display=swap")
PDF_TIMEOUT = 60

CHARCOAL, SLATE, DEEP_TEAL = "#2F3E46", "#354F52", "#52796F"
ABOVE, BELOW = DEEP_TEAL, "#B07A35"
CREDIT = "#BF8A30"                       # second category beside Deep Teal
ASH = "#CAD2C5"
QUOTE_LIMIT = 170

CSS = """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:#F4F7F4;color:#2F3E46;font:13px/1.55 OkinaPoppins,Poppins,Arial,sans-serif;
 -webkit-print-color-adjust:exact;print-color-adjust:exact}
.sheet{max-width:760px;margin:24px auto;background:#FFFFFF;padding:36px 40px;border-radius:8px}
h1,h2,h3,.num,.eyebrow,th,caption{font-family:OkinaManrope,Manrope,Arial,sans-serif}
h1{font-size:30px;line-height:1.12;letter-spacing:-.02em;font-weight:800;margin:4px 0 2px}
h2{font-size:16px;line-height:1.3;font-weight:800;margin:0 0 8px;break-after:avoid}
h3{font-size:12px;font-weight:700;margin:0 0 4px}
p{margin:0 0 8px}
a{color:#52796F}
.logo{width:180px;height:auto;display:block;margin:0 0 18px}
.eyebrow{font-size:11px;font-weight:800;letter-spacing:.18em;text-transform:uppercase;color:#52796F}
.date,.source,.quote,.fine{color:#354F52;font-size:11px}
.lead{font-size:15px;line-height:1.5;margin:12px 0 0}
section{margin-top:22px}
.block{break-inside:avoid}
.tiles{display:flex;flex-wrap:wrap;gap:0 18px;margin-top:16px;border-top:1px solid rgba(53,79,82,.14);
 border-bottom:1px solid rgba(53,79,82,.14);padding:10px 0;break-inside:avoid}
.tile{flex:1 1 140px}
.num{font-size:26px;font-weight:800;color:#52796F;letter-spacing:-.02em;line-height:1.2}
.tile p{margin:0;font-size:11px;color:#354F52;line-height:1.4}
.callout{background:#E5E9E2;border-left:4px solid #52796F;border-radius:4px;padding:10px 14px;margin-top:16px;
 break-inside:avoid}
.callout p{margin:0}
figure{margin:0}
.title{font-family:OkinaManrope,Manrope,Arial,sans-serif;font-size:14px;font-weight:800;line-height:1.35;
 margin:0 0 6px}
.source{margin:6px 0 0;line-height:1.45}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:11px;margin:0 0 4px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
svg{display:block;max-width:100%;height:auto;overflow:visible}
svg text{font-family:OkinaPoppins,Poppins,Arial,sans-serif;font-size:11px;fill:#2F3E46}
svg text.halo{paint-order:stroke;stroke:#FFFFFF;stroke-width:3px}
.narrow{display:none}
.pair{display:flex;flex-wrap:wrap;gap:8px 20px}
.pair>div{flex:1 1 300px;min-width:0}
.triple{display:flex;flex-wrap:wrap;gap:12px 22px}
.triple>div{flex:1 1 190px;min-width:0}
table{width:100%;border-collapse:collapse;font-size:11.5px;line-height:1.4}
th,td{text-align:left;padding:5px 8px 5px 0;border-bottom:1px solid rgba(53,79,82,.14);vertical-align:top}
th{font-size:11px;font-weight:700}
tr{break-inside:avoid}
.r{text-align:right;font-variant-numeric:tabular-nums}
.quote{display:block;margin-top:2px}
.mark{display:inline-block;background:#E5E9E2;color:#3F5F57;border-radius:4px;padding:0 6px;font-size:11px;
 font-weight:700}
.bars td{vertical-align:middle}
.bars .bar{width:34%}
.bar svg{width:100%;height:14px}
.meter td{border-bottom:0;padding:1px 6px 1px 0;font-size:11px;vertical-align:middle;white-space:nowrap}
.meter svg{width:100%;height:8px}
ul{margin:0;padding-left:18px}
li{margin:0 0 5px;break-inside:avoid}
@media screen and (max-width:600px){
 .sheet{margin:0;border-radius:0;padding:20px 16px}
 h1{font-size:25px}
 .lead{font-size:14px}
 .tile{flex-basis:130px}
 .wide{display:none}
 .narrow{display:block}
 table.stack thead{display:none}
 table.stack,table.stack tbody,table.stack tr,table.stack td{display:block;width:auto}
 table.stack tr{border-bottom:1px solid rgba(53,79,82,.14);padding:8px 0}
 table.stack td{border:0;padding:1px 0;text-align:left}
 table.stack td:first-child{font-weight:700}
 table.stack td:first-child .quote{font-weight:400}
 table.stack td[data-label]::before{content:attr(data-label) ": ";font-weight:700}
 table.stack.two tr{display:grid;grid-template-columns:1fr 1fr;gap:0 12px}
 table.stack.two td:first-child{grid-column:1/-1}
 .bars th,.bars td{padding-right:5px;font-size:11px}
 .bars .bar{width:24%}
}
@page{size:letter portrait;margin:.5in .6in}
@media print{
 body{background:#FFFFFF;font-size:11.5px;line-height:1.45}
 .sheet{max-width:none;margin:0;padding:0;border-radius:0}
 .logo{width:150px;margin-bottom:10px}
 h1{font-size:25px}
 .lead{font-size:13px;margin-top:8px}
 section{margin-top:14px}
 .tiles{margin-top:12px;padding:8px 0}
 .callout{margin-top:12px}
 h2{font-size:15px;margin-bottom:6px}
 table{font-size:10.5px}
 .quote{font-size:10px;line-height:1.35}
 .bars th,.bars td{padding-top:1px;padding-bottom:1px}
 .bar svg{height:11px}
 .source{font-size:10px;margin-top:3px}
 .meter td{font-size:10px;line-height:1.35}
 th,td{padding-top:3px;padding-bottom:3px}
 li{margin-bottom:3px}
}
"""


# --------------------------------------------------------------------------- words and numbers


def e(value: object) -> str:
    return html.escape(" ".join(str(value).split()), quote=True)


def _whole(v: float) -> int:
    return round(v) + 0          # never "-0"


def count(v: float) -> str:
    return f"{_whole(v):,}"


def dollars(v: float) -> str:
    r = _whole(v)
    return f"{'-' if r < 0 else ''}${abs(r):,}"


def dollars_signed(v: float) -> str:
    r = _whole(v)
    return f"{'+' if r > 0 else '-' if r < 0 else ''}${abs(r):,}"


def percent(v: float) -> str:
    return f"{_whole(v)}%"


def heading(title: str | None, label: str | None) -> str:
    """A title a person wrote, never a file name."""
    text = " ".join((title or label or "").split())
    return text if text and "_" not in text else "Proposed tax change"


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= QUOTE_LIMIT else text[:QUOTE_LIMIT - 3].rstrip() + "..."


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _quoted(text: str) -> str:
    """A passage for the page's own quotation marks: its opening and closing ones dropped."""
    return _clip(" ".join(text.split()).strip('"“” '))


def _date(iso: str | None) -> str:
    if not iso:
        return ""
    d = dt.date.fromisoformat(iso)
    return f"{d:%B} {d.day}, {d.year}"


# --------------------------------------------------------------------------- drawing


def _column(x: float, width: float, y0: float, y1: float, fill: str, tip: str) -> str:
    """A column from the baseline ``y0`` to ``y1``, rounded at the far end only."""
    h = abs(y1 - y0)
    r = min(4.0, h, width / 2)
    way = -1 if y1 < y0 else 1                    # up or down
    if h < 0.05:
        return ""
    return (f'<path fill="{fill}" d="M{x:.1f} {y0:.1f}V{y1 - way * r:.1f}Q{x:.1f} {y1:.1f} {x + r:.1f} {y1:.1f}'
            f'H{x + width - r:.1f}Q{x + width:.1f} {y1:.1f} {x + width:.1f} {y1 - way * r:.1f}V{y0:.1f}Z">'
            f"<title>{e(tip)}</title></path>")


def _text(x: float, y: float, words: str, anchor: str = "middle", cls: str = "halo") -> str:
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{e(words)}</text>'


def _line(x1: float, x2: float, y: float, color: str, dash: bool = False) -> str:
    extra = ' stroke-width="1.5" stroke-dasharray="6 4"' if dash else ' stroke-width="1"'
    return f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}"{extra}/>'


def _frame(width: int, height: int, body: str, label: str, cls: str = "") -> str:
    attr = f' class="{cls}"' if cls else ""
    return (f'<svg{attr} viewBox="0 0 {width} {height}" width="{width}" role="img" aria-label="{e(label)}">'
            f"{body}</svg>")


def _scale(values: list[float], top: float, bottom: float):
    lo, hi = min(0.0, *values), max(0.0, *values)
    if hi - lo < 1e-9:
        lo, hi = -1.0, 1.0
    return lambda v: bottom - (v - lo) / (hi - lo) * (bottom - top)


def columns(years: list[str], values: list[float], width: int, height: int, label: str,
            ranges: list[tuple[float, float]] | None = None, goal: float | None = None,
            domain: list[float] | None = None, cls: str = "") -> str:
    """Columns about zero with their values written on, an optional low-to-high line, and a goal line."""
    ranges = ranges or [(v, v) for v in values]
    everything = domain or [*values, *(x for r in ranges for x in r), *([goal] if goal is not None else [])]
    y = _scale(everything, 20, height - 40)
    slot = width / len(years)
    bar = min(26.0, slot * 0.5)
    out = [_line(0, width, y(0), SLATE)]
    if goal is not None:
        out.append(_line(0, width, y(goal), CHARCOAL, dash=True))
    for i, (year, v, (lo, hi)) in enumerate(zip(years, values, ranges, strict=True)):
        mid = slot * (i + 0.5)
        lo, hi = min(lo, hi), max(lo, hi)
        spread = hi - lo > 0.05
        tip = f"{year}: {signed(v)} million" + (f" (low to high {signed(lo)} to {signed(hi)})" if spread else "")
        out.append(_column(mid - bar / 2, bar, y(0), y(v), ABOVE if v >= 0 else BELOW, tip))
        if spread:
            out.append(f'<g stroke="{CHARCOAL}" stroke-width="1.5"><title>{e(tip)}</title>'
                       f'<line x1="{mid:.1f}" x2="{mid:.1f}" y1="{y(hi):.1f}" y2="{y(lo):.1f}"/>'
                       f'<line x1="{mid - 5:.1f}" x2="{mid + 5:.1f}" y1="{y(hi):.1f}" y2="{y(hi):.1f}"/>'
                       f'<line x1="{mid - 5:.1f}" x2="{mid + 5:.1f}" y1="{y(lo):.1f}" y2="{y(lo):.1f}"/></g>')
        below = round(v, 1) < 0
        at = y(min(v, lo, 0)) + 14 if below else y(max(v, hi, 0)) - 6
        out.append(_text(mid, at, signed(v)))
        out.append(_text(mid, height - 4, year))
    return _frame(width, height, "".join(out), label, cls)


def stacked(years: list[str], first: list[float], second: list[float], net: list[float], width: int,
            height: int, cls: str = "") -> str:
    """Income tax and credits from zero, each on its side of it, with the net marked and written."""
    ups = [max(a, 0) + max(b, 0) for a, b in zip(first, second, strict=True)]
    downs = [min(a, 0) + min(b, 0) for a, b in zip(first, second, strict=True)]
    y = _scale([*ups, *downs], 20, height - 24)
    slot = width / len(years)
    bar = min(26.0, slot * 0.5)
    out = [_line(0, width, y(0), SLATE)]
    for i, year in enumerate(years):
        mid = slot * (i + 0.5)
        base = {True: 0.0, False: 0.0}
        for name, v, color in (("income tax", first[i], DEEP_TEAL), ("credits", second[i], CREDIT)):
            up = v >= 0
            start, end = base[up], base[up] + v
            gap = 0.0 if start == 0 else (-2.0 if up else 2.0)        # white between stacked parts
            if abs(y(end) - y(start)) > abs(gap):
                out.append(_column(mid - bar / 2, bar, y(start) + gap, y(end), color,
                                   f"{year} {name}: {signed(v)} million"))
            base[up] = end
        out.append(f'<circle cx="{mid:.1f}" cy="{y(net[i]):.1f}" r="5" fill="{CHARCOAL}" stroke="#FFFFFF" '
                   f'stroke-width="2"><title>{e(f"{year} net: {signed(net[i])} million")}</title></circle>')
        out.append(_text(mid, y(ups[i]) - 7, f"net {signed(net[i])}"))
        out.append(_text(mid, height - 4, year))
    return _frame(width, height, "".join(out), "Income tax and credit changes by tax year", cls)


def _share_bar(value: float, lo: float, hi: float, tip: str) -> str:
    """One row's bar on a shared scale from ``lo`` to ``hi`` (percent of the cell; no text inside)."""
    span = (hi - lo) or 1.0
    zero = -lo / span * 100
    size = abs(value) / span * 100
    x = zero if value >= 0 else zero - size
    return (f'<svg viewBox="0 0 100 14" preserveAspectRatio="none" role="img" aria-label="{e(tip)}">'
            f'<rect x="{x:.2f}" y="2" width="{size:.2f}" height="10" fill="{ABOVE if value >= 0 else BELOW}">'
            f"<title>{e(tip)}</title></rect>"
            f'<line x1="{zero:.2f}" x2="{zero:.2f}" y1="0" y2="14" stroke="{SLATE}" stroke-width="1" '
            'vector-effect="non-scaling-stroke"/></svg>')


def _meter(hit: int, of: int) -> str:
    share = hit / of * 100 if of else 0
    return (f'<svg viewBox="0 0 100 8" preserveAspectRatio="none" role="img" aria-label="{hit} of {of}">'
            f'<rect width="100" height="8" fill="{ASH}"/><rect width="{share:.1f}" height="8" fill="{DEEP_TEAL}"/>'
            "</svg>")


def _table(header: list[str], rows: list[list[str]], *, stack: str = "", numeric_from: int = 1) -> str:
    """``rows`` hold HTML already; ``stack`` (classes) turns each row into a card on a phone."""
    def cls(i: int) -> str:
        return ' class="r"' if i >= numeric_from else ""

    head = "".join(f"<th{cls(i)}>{e(h)}</th>" for i, h in enumerate(header))
    body = []
    for row in rows:
        cells = []
        for i, cell in enumerate(row):
            label = f' data-label="{e(header[i])}"' if stack and i else ""
            cells.append(f"<td{cls(i)}{label}>{cell}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    attr = f' class="{stack}"' if stack else ""
    return f"<table{attr}><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _section(title: str, body: str, *, keep: bool = True) -> str:
    cls = ' class="block"' if keep else ""
    return f"<section{cls}><h2>{e(title)}</h2>{body}</section>"


# --------------------------------------------------------------------------- the report


class _Figures:
    def __init__(self, source: str):
        self.n = 0
        self.source = source

    def add(self, title: str, body: str, note: str = "") -> str:
        self.n += 1
        words = f"{note} {self.source}" if note else self.source
        return (f'<section class="block"><figure><p class="title">Figure {self.n}. {e(title)}</p>{body}'
                f'<p class="source">{e(words)}</p></figure></section>')


def _numbers(score: dict) -> dict:
    """The yearly and average figures the page is built from."""
    years = [str(y) for y in score["years"] if y >= score["first_year"]]
    total = score["total"]
    scen = {k: [total[k][y] for y in years] for k in ("low", "mid", "high") if total[k][years[0]] is not None}
    averages = {k: sum(v) / len(v) for k, v in scen.items()}
    return {"years": years, "scen": scen, "average": averages["mid"],
            "range": (min(averages.values()), max(averages.values()))}


def _lead(numbers: dict, goal: dict | None) -> str:
    a = round(numbers["average"], 1)
    span = f"tax years {numbers['years'][0]} to {numbers['years'][-1]}"
    if a > 0:
        out = f"In the middle scenario this plan brings in {millions(a)} more a year on average, {span}."
    elif a < 0:
        out = f"In the middle scenario this plan costs {millions(a)} a year on average, {span}."
    else:
        out = ("In the middle scenario this plan leaves revenue about unchanged on average (less than "
               f"$0.05 million a year either way), {span}.")
    if not goal or goal["setting"] is None:
        return out + " Every figure in the plan comes from the text."
    if goal["amount"] is None:
        return out + f" It uses {goal['plan']}, a figure we chose; the text leaves it blank."
    how = "in every year" if goal["every_year"] else "as a yearly average"
    return out + (f" It uses {goal['plan']}, a figure we solved for, to {goal_words(goal['amount'])} {how}; "
                  "the text leaves it blank.")


def _top_share(score: dict) -> float | None:
    """The share of an increase that filers at $1 million or more pay, when it is worth a tile."""
    rows = score["distribution"]["income_class"]
    whole = sum(r["total_bracket_$M"] for r in rows)
    top = sum(r["total_bracket_$M"] for r in rows if r["group"].startswith("$1M"))
    if round(whole, 1) <= 0 or score["five_year"]["total"]["mid"] <= 0:
        return None
    share = top / whole * 100
    return share if 10 <= share <= 100 else None


def _money(v: float) -> str:
    """``+$12.3M`` / ``-$0.6M``."""
    t = signed(v)
    return f"{t[0]}${t[1:]}M"


def _tiles(score: dict, numbers: dict, goal: dict | None) -> str:
    lo, hi = numbers["range"]
    tiles = [(_money(numbers["average"]), "average change in revenue a year, middle scenario")]
    if goal and goal["setting"] is not None:
        who = "set by us, not the bill"
        tiles.append((goal["figure"], f"{goal['name']}, {who}"))
    if signed(lo) == signed(hi):
        tiles[0] = (tiles[0][0], "average change in revenue a year, the same in the low, middle and high scenarios")
    else:
        tiles.append((f"{_money(lo)} to {_money(hi)}",
                      "range of the yearly average, low to high scenarios"))
    share = _top_share(score)
    if share is not None:
        tiles.append((percent(share), f"of the added income tax in {score['distribution']['year']} is paid by "
                      "filers at $1 million or more, before people respond"))
    body = "".join(f'<div class="tile"><div class="num">{e(v)}</div><p>{e(k)}</p></div>' for v, k in tiles)
    return f'<div class="tiles">{body}</div>'


def change_table(translation: dict, score: dict) -> list[dict]:
    """The rows of "What it changes": ``change``, ``current``, ``plan``, ``filled`` and ``quote``.

    The one place that says where those rows come from (``score``, with its spec, is here for a source
    that reads the plan itself).
    """
    return translation.get("changes", [])


def _changes(translation: dict, score: dict) -> str:
    rows = []
    for c in change_table(translation, score):
        plan = e(c["plan"])
        if c.get("filled"):
            plan += ' <span class="mark">Filled in by us</span>'
        quote = f'<span class="quote">Text: “{e(_quoted(c["quote"]))}”</span>' if c.get("quote") else ""
        rows.append([f"<strong>{e(c['change'])}</strong>{quote}", e(_capital(c["current"])), plan])
    if not rows:
        return ""
    return _section("What it changes", _table(["Change", "Current law", "This plan"], rows, stack="stack",
                                              numeric_from=9), keep=len(rows) <= 6)


def _revenue_figure(fig: _Figures, numbers: dict) -> str:
    years, scen = numbers["years"], numbers["scen"]
    mid = scen["mid"]
    ranges = None
    note = "Columns: the middle scenario."
    if "low" in scen and "high" in scen:
        ranges = list(zip(scen["low"], scen["high"], strict=True))
        if any(abs(lo - hi) > 0.05 for lo, hi in ranges):
            note = "Columns: the middle scenario. Thin lines: the low to high scenarios."
    label = "Change in revenue by tax year"
    body = (columns(years, mid, 680, 180, label, ranges, cls="wide")
            + columns(years, mid, 340, 210, label, ranges, cls="narrow"))
    return fig.add("Change in revenue against current law by tax year, $ millions", body,
                   f"{note} Above zero the state collects more; below zero, less.")


def _credit_figure(fig: _Figures, score: dict, numbers: dict) -> str:
    if not score["credits"]:
        return ""
    years = numbers["years"]
    tax = [score["income_tax"]["mid"][y] for y in years]
    if all(abs(v) < 0.05 for v in tax):          # credits only: Figure 1 already shows it
        return ""
    credits = [score["credits"]["total"][y] for y in years]
    net = [score["total"]["mid"][y] for y in years]
    legend = (f'<div class="legend"><span><i style="background:{DEEP_TEAL}"></i>Income tax</span>'
              f'<span><i style="background:{CREDIT}"></i>Tax credits (EITC and food/excise)</span>'
              f'<span><i style="background:{CHARCOAL};border-radius:5px"></i>Net of the two</span></div>')
    body = (legend + stacked(years, tax, credits, net, 680, 140, cls="wide")
            + stacked(years, tax, credits, net, 340, 200, cls="narrow"))
    return fig.add("Change in revenue from income tax and from credits, $ millions, middle scenario", body,
                   "A credit that grows is revenue the state gives up, shown below zero.")


def _answers_figure(fig: _Figures, goal: dict | None, numbers: dict) -> str:
    if not goal or not goal["missed"] or not goal["alternative"]:
        return ""
    alt = goal["alternative"]
    years = numbers["years"]
    first = [goal["by_year"][y] for y in years]
    second = [alt["by_year"][y] for y in years]
    domain = [*first, *second, goal["amount"]]
    met = "Meets the goal every year" if alt["setting"] is not None else "Closest in every year"
    panels = "".join(
        f"<div><h3>{e(title)}</h3>{columns(years, values, 330, 136, title, goal=goal['amount'], domain=domain)}</div>"
        for title, values in ((f"Meets the goal on average: {goal['figure']}", first),
                              (f"{met}: {alt['figure']}", second)))
    target = "zero" if round(goal["amount"], 1) == 0 else f"{signed(goal['amount'])} million"
    return fig.add(f"Change in revenue by tax year under two settings of the {goal['name'].lower()}, $ millions",
                   f'<div class="pair">{panels}</div>',
                   f"Dashed line: the goal, {target}. Middle scenario.")


def _credit_fifths(fig: _Figures, score: dict) -> str:
    credits = score["credits"]
    if not credits or "by_fifth" not in credits:          # a score made before the split existed
        return ""
    split = credits["by_fifth"]
    if split is None:
        return _section(fifths_title(None), f"<p>Not shown: {FIFTHS_UNAVAILABLE[0].lower()}{FIFTHS_UNAVAILABLE[1:]}</p>")
    values = [r["total_$M"] for r in split["rows"]]
    lo, hi = min(0.0, *values), max(0.0, *values)
    head = ('<tr><th>Household fifth</th><th class="bar">Change by fifth</th><th class="r">EITC, $M</th>'
            '<th class="r">Food/excise, $M</th><th class="r">Total, $M</th><th class="r">Per household</th></tr>')
    rows = "".join(
        f'<tr><td>{e(r["group"])}<span class="quote">{e(income_range(split["rows"], i))}</span></td>'
        f'<td class="bar">{_share_bar(r["total_$M"], lo, hi, r["group"] + ": " + signed(r["total_$M"]) + " million")}</td>'
        f'<td class="r">{e(signed(r["eitc_$M"]))}</td><td class="r">{e(signed(r["food_excise_$M"]))}</td>'
        f'<td class="r">{e(signed(r["total_$M"]))}</td><td class="r">{e(dollars_signed(r["average"]))}</td></tr>'
        for i, r in enumerate(split["rows"]))
    return fig.add(f"{fifths_title(split)}, tax year {split['year']}",
                   f'<p>{e(fifths_lead(split))}</p><table class="bars"><thead>{head}</thead><tbody>{rows}</tbody></table>',
                   FIFTHS_CAVEAT)


def _who_pays(fig: _Figures, score: dict) -> str:
    split = (score["credits"] or {}).get("by_fifth")
    law = score["spec"]["income_tax"]
    if all(v == "current_law" for v in law.values()):
        follows = " The credits by household income are shown below." if split else ""
        return _section("Who pays", "<p>Not shown: this plan changes only tax credits, and the income-class "
                        f"tables cover income tax alone.{follows}</p>")
    d = score["distribution"]
    values = [r["total_bracket_$M"] for r in d["income_class"]]
    lo, hi = min(0.0, *values), max(0.0, *values)
    less = sum(values) < 0
    head = ('<tr><th>Income class</th><th class="bar">Change by class</th><th class="r">$ million</th>'
            '<th class="r">Average per filer</th>'
            f'<th class="r">Paying {"less" if less else "more"}</th></tr>')
    rows = "".join(
        f'<tr><td>{e(r["group"])}</td>'
        f'<td class="bar">{_share_bar(r["total_bracket_$M"], lo, hi, r["group"] + ": " + signed(r["total_bracket_$M"]) + " million")}</td>'
        f'<td class="r">{e(signed(r["total_bracket_$M"]))}</td>'
        f'<td class="r">{e(dollars_signed(r["avg_bracket_change"]))}</td>'
        f'<td class="r">{e(percent(r["pct_pay_less" if less else "pct_pay_more"]))}</td></tr>' for r in d["income_class"])
    return fig.add(f"Change in income tax by income class, tax year {d['year']}",
                   f'<table class="bars"><thead>{head}</thead><tbody>{rows}</tbody></table>',
                   "Income tax only, before people respond to the change; tax credits are "
                   + ("shown by household fifth in the next figure" if split else "left out")
                   + ". A positive figure means the class pays more.")


def _firm(fig: _Figures, goal: dict | None, stress: list[dict] | None) -> str:
    if not stress or not goal or goal["amount"] is None:
        return ""
    amount = goal["amount"]

    def reached(rows: list[dict]) -> int:
        return sum(r["raises_$M"] >= amount for r in rows)

    how = "in every year" if goal["every_year"] else "as a yearly average"
    words = {"low": "Weaker", "mid": "Middle", "high": "Stronger"}
    paths = {"low": "Low", "mid": "Middle", "high": "High"}
    groups = []
    for key, title, name in (("gains_level", "Capital gains at the level of", str),
                             ("response", "How much people respond", lambda k: words.get(k, k)),
                             ("top_incomes", "Path of top incomes", lambda k: paths.get(k, k))):
        rows = []
        for k in dict.fromkeys(r[key] for r in stress):
            part = [r for r in stress if r[key] == k]
            rows.append(f'<tr><td>{e(name(k))}</td><td style="width:100%">{_meter(reached(part), len(part))}</td>'
                        f"<td>{reached(part)} of {len(part)}</td></tr>")
        groups.append(f'<div><h3>{e(title)}</h3><table class="meter"><tbody>{"".join(rows)}</tbody></table></div>')
    values = [r["raises_$M"] for r in stress]
    measure = "worst year" if goal["every_year"] else "yearly average"
    lead = (f"<p>The plan reaches the goal, to {e(goal_words(amount))} {how}, in <strong>{reached(stress)} of "
            f"{len(stress)}</strong> cases. Across them the {measure} runs from {e(signed(min(values)))} to "
            f"{e(signed(max(values)))} million.</p>")
    return fig.add("How firm the goal is: cases that reach it, by assumption",
                   f'{lead}<div class="triple">{"".join(groups)}</div>',
                   "Each case combines a level of capital gains (as a share of the nation's in that year), a "
                   "strength of response and a path for top incomes. These are cases, not a probability: nothing "
                   "says how likely each one is.")


def _lists(translation: dict) -> str:
    out = []
    left = [f"{e(x['summary'])}" + (f'<span class="quote">Text: “{e(_quoted(x["quote"]))}”</span>'
                                    if x.get("quote") else "") for x in translation.get("not_modeled", [])]
    for title, items in (("Not in the estimate", left),
                         ("Assumed", [e(a) for a in translation.get("assumed", [])]),
                         ("Open questions", [e(q) for q in translation.get("questions", [])])):
        if items:
            out.append(_section(title, "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>",
                                keep=len(items) <= 4))
    return "".join(out)


def _full_tables(score: dict, numbers: dict, source: str) -> str:
    years = numbers["years"]
    credits = score["credits"]
    header = ["Tax year", "Low", "Middle", "High"]
    if credits:
        header += ["Middle: income tax", "Middle: credits"]

    def row(label: str, values: list) -> list[str]:
        return [e(label), *(e(signed(v)) for v in values)]

    def cells(y: str) -> list:
        out = [score["total"][k][y] for k in ("low", "mid", "high")]
        if credits:
            out += [score["income_tax"]["mid"][y], credits["total"][y]]
        return out

    rows = [row(y, cells(y)) for y in years]
    columns_ = list(zip(*(cells(y) for y in years), strict=True))
    rows.append(row("All years", [None if None in c else sum(c) for c in columns_]))
    revenue = _section("Revenue by tax year, $ millions", _table(header, rows)
                       + f'<p class="source">Change against current law; positive means more revenue. {e(source)}</p>')

    d = score["distribution"]
    header = ["Income class", "Filers", "Average tax now", "Average tax, plan", "Average change",
              "Total, $ million", "Pay more", "Pay less"]
    rows = [[e(r["group"]), e(count(r["filer_count"])), e(dollars(r["avg_baseline_tax"])),
             e(dollars(r["avg_reform_tax"])), e(dollars_signed(r["avg_bracket_change"])),
             e(signed(r["total_bracket_$M"])), e(percent(r["pct_pay_more"])), e(percent(r["pct_pay_less"]))]
            for r in d["income_class"]]
    classes = _section(f"Income tax by income class, tax year {d['year']}", _table(header, rows, stack="stack two")
                       + f'<p class="source">Income tax only, before people respond. {e(source)}</p>')
    return revenue + classes


def _about(score: dict, translation: dict, link: str) -> str:
    prov = score.get("provenance", {})
    sha = (prov.get("model_git_sha") or "unknown")[:10]
    population = ""
    if prov.get("population_git_sha"):
        built = prov.get("population_created_at")
        population = f". Population commit {freshness.short(prov['population_git_sha'])}" + (
            f", built {_date(built[:10])}" if built else "")
    changed = " with local changes" if prov.get("model_tree_dirty") else ""
    items = [
        "Compared with current law, Act 24 (2026). A positive figure means the state collects more.",
        "Hawaiʻi residents only.",
        "The sample is thin at the top: a few dozen records stand for the roughly 2,300 returns above $1 million, "
        "so read the low to high range, not one figure, where a change touches only the top.",
        "Rate cuts are given no behavioral response, so a plan that cuts rates can have a middle figure outside "
        "the low to high range.",
        *(["Credits are priced separately and are the same in every scenario."] if score["credits"] else []),
        "A language model read the text. Code checked that its quotes and figures appear in it, not that the list "
        "of changes is complete.",
    ]
    made = f"Model commit {sha}{changed}{population}" + (f". Prepared {_date(translation.get('date'))}."
                                             if translation.get("date") else ".")
    body = ("<ul>" + "".join(f"<li>{e(i)}</li>" for i in items) + "</ul>"
            f'<p><a href="{e(link)}">Open this plan in the tax simulator</a></p><p class="fine">{e(made)}</p>')
    return _section("About these numbers", body)


@functools.cache
def _logo() -> str:
    data = base64.b64encode((ASSETS / "appleseed-logo-cropped.png").read_bytes()).decode()
    return f"data:image/png;base64,{data}"


@functools.cache
def _okina_faces() -> str:
    """Neither brand font has U+02BB; these one-glyph faces supply it."""
    return re.sub(r"/\*.*?\*/", "", (ASSETS / "okina.css").read_text(), flags=re.DOTALL)


def _source(prov: dict) -> str:
    """The line under each figure."""
    out = f"Source: Hawaiʻi Appleseed tax simulator; model {(prov.get('model_git_sha') or 'unknown')[:7]}"
    if prov.get("population_git_sha"):
        built = prov.get("population_created_at")
        when = f" ({dt.date.fromisoformat(built[:10]):%b %-d, %Y})" if built else ""
        out += f", population {freshness.short(prov['population_git_sha'])}{when}"
    return out + "; resident filers."


def _stale(score: dict) -> str:
    words = freshness.sentence(score.get("provenance", {}).get("population_state"))
    if not words:
        return ""
    return (f'<div class="callout"><p><strong>The simulator population may be out of date.</strong> {e(words)} '
            "Rebuild it and refresh this report before quoting.</p></div>")


def render_report(translation: dict, score: dict, *, goal: dict | None, stress: list[dict] | None,
                  link: str) -> str:
    """The whole report. ``translation``: the note's, plus ``changes``, ``not_modeled``, ``questions``,
    ``title`` and ``date``. ``goal``: :mod:`fiscal_notes.goal`'s dict. ``stress``: ``search.stress`` rows."""
    title = heading(translation.get("title"), translation.get("label"))
    numbers = _numbers(score)
    source = _source(score.get("provenance", {}))
    fig = _Figures(source)
    warning = sentence(goal)
    if warning and goal["missed"] and goal["alternative"]:
        warning += " The two answers are compared in a figure below."
    body = [
        f'<img class="logo" src="{_logo()}" alt="Hawaiʻi Appleseed">',
        '<div class="eyebrow">Draft estimate, not reviewed</div>',
        f"<h1>{e(title)}</h1>",
        f'<div class="date">{e(_date(translation.get("date")))}</div>',
        f'<p class="lead">{e(_lead(numbers, goal))}</p>',
        _stale(score),
        _tiles(score, numbers, goal),
        f'<div class="callout"><p><strong>Read this before quoting the figure.</strong> {e(warning)}</p></div>'
        if warning else "",
        _changes(translation, score),
        _revenue_figure(fig, numbers),
        _credit_figure(fig, score, numbers),
        _answers_figure(fig, goal, numbers),
        _who_pays(fig, score),
        _credit_fifths(fig, score),
        _firm(fig, goal, stress),
        _lists(translation),
        _full_tables(score, numbers, source),
        _about(score, translation, link),
    ]
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{e(title)}: draft estimate</title>\n"
            f'<link rel="stylesheet" href="{e(FONTS)}">\n<style>{_okina_faces()}{CSS}</style>\n</head>\n'
            f'<body>\n<main class="sheet">\n{chr(10).join(x for x in body if x)}\n</main>\n</body>\n</html>\n')


# --------------------------------------------------------------------------- the PDF


def find_chrome() -> str | None:
    """``CHROME_BIN``, Google Chrome, Playwright's newest headless shell, then whatever is on PATH."""
    named = os.environ.get("CHROME_BIN")
    if named:
        return named
    app = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if app.exists():
        return str(app)
    cache = Path.home() / "Library" / "Caches" / "ms-playwright"
    shells = sorted(cache.glob("chromium_headless_shell-*"), reverse=True,
                    key=lambda p: int(p.name.rsplit("-", 1)[1]) if p.name.rsplit("-", 1)[1].isdigit() else 0)
    for shell in shells:
        for name in ("headless_shell", "chrome-headless-shell"):
            found = next((p for p in shell.glob(f"*/{name}") if p.is_file()), None)
            if found:
                return str(found)
    return shutil.which("chromium") or shutil.which("google-chrome")


def _finished(pdf: Path) -> bool:
    return pdf.exists() and pdf.read_bytes().rstrip().endswith(b"%%EOF")


def write_pdf(page: Path, pdf: Path, timeout: float = PDF_TIMEOUT) -> str | None:
    """Print ``page`` to ``pdf``. None on success, else one line saying why not."""
    chrome = find_chrome()
    if chrome is None:
        return "no Chrome or Chromium found (set CHROME_BIN); the HTML report is written."
    pdf.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="fiscal-report-", ignore_cleanup_errors=True) as profile:
        command = [chrome, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-first-run",
                   "--no-default-browser-check", "--no-pdf-header-footer", "--virtual-time-budget=10000",
                   f"--print-to-pdf={pdf.resolve()}", page.resolve().as_uri()]
        try:
            # its own process group, so that stopping it can touch no other Chrome
            proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True)
        except OSError as err:
            return f"could not run {chrome} ({err.strerror or err})."
        deadline = time.monotonic() + timeout
        size = -1
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.25)
            if _finished(pdf):
                if pdf.stat().st_size == size:       # written and settled; Chrome can linger after that
                    break
                size = pdf.stat().st_size
        if proc.poll() is None:
            _stop(proc)
    if _finished(pdf):
        return None
    pdf.unlink(missing_ok=True)
    return f"{Path(chrome).name} did not produce one; the HTML report is written."


def _stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, AttributeError, PermissionError):
        proc.kill()
    proc.wait()
