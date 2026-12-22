"""The page of one plan published from the staff hub (``python -m fiscal_notes publish --public``).

``build(site, slug)`` renders ``site/data/<slug>/plan.json`` with :mod:`build_site`'s helpers, passed in as
``site`` so this file works however that one was loaded. No plan has code of its own. Everything from the
JSON is escaped.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

#: under this, $ millions, a figure counts as no change
NONE = 0.05
_CITE = re.compile(r"\s*\((HRS [^()]*(?:\([^()]*\)[^()]*)*)\)")


def money(v: float) -> str:
    """'$84 million', with one decimal under $10 million. The sign is left to the words."""
    a = abs(v)
    return f"${a:.1f} million" if round(a, 1) < 10 else f"${a:,.0f} million"


def _short(v: float) -> str:
    """Chart labels: '$84M', '−$9.9M'."""
    a = abs(v)
    text = f"${a:.1f}M" if round(a, 1) < 10 else f"${a:,.0f}M"
    return f"−{text}" if v < 0 and round(a, 1) > 0 else text


def _m1(site, v: float) -> str:
    """``site.m1``, never "-0.0"."""
    return site.m1(round(v, 1) + 0.0)


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _sentence(text: str) -> str:
    return text if text.endswith((".", "?", "!")) else f"{text}."


def _percent(text: str) -> str:
    """The site's prose spells it out: '10.7 percent'."""
    return re.sub(r"(?<=\d)%", " percent", text)


def _signs(values: list[float]) -> str:
    """'raise', 'cost', 'mixed' or 'none'."""
    up, down = any(v > NONE for v in values), any(v < -NONE for v in values)
    return "mixed" if up and down else "raise" if up else "cost" if down else "none"


def _gain_or_loss(v: float) -> str:
    return "no change" if abs(v) < NONE else f"a {'gain' if v > 0 else 'loss'} of {money(v)}"


def _range(plan: dict) -> str:
    """The yearly averages of the lower and higher scenarios, in words."""
    ends = [[r[k] for r in plan["revenue"]] for k in ("low", "high")]
    if any(None in e for e in ends):
        return ""
    lo, hi = sorted(sum(e) / len(e) for e in ends)
    if money(lo) == money(hi) and (lo < 0) == (hi < 0):
        return "The same in the lower and higher scenarios."
    if lo >= 0:
        words = f"{money(lo)} to {money(hi)}"
    elif hi <= 0:
        words = f"A loss of {money(hi)} to {money(lo)}"
    else:
        words = f"From {_gain_or_loss(lo)} to {_gain_or_loss(hi)}"
    return f"{words} in the lower and higher scenarios."


def _range_sentence(plan: dict) -> str:
    words = _range(plan)
    if not words:
        return ""
    if words.startswith("The same"):
        return " The yearly average is the same in all three."
    words = words.removesuffix(" in the lower and higher scenarios.").removeprefix("From ")
    return f" The yearly average runs from {words[:1].lower() + words[1:]} between the lower and the higher."


def _goal_words(goal: dict) -> str:
    a = round(goal["amount"], 1)
    words = (f"bring in {money(a)} a year" if a > 0 else
             f"cost no more than {money(a)} a year" if a < 0 else "break even")
    return f"{words} {'in every year' if goal['every_year'] else 'on average'}"


def _warning(plan: dict, thing: str, total: float) -> str:
    goal = plan["goal"]
    if goal and goal["missed"]:
        short = _and([f"{y} (by {money(v)})" for y, v in goal["missed"]])
        out = f"The goal is to {_goal_words(goal)}. The {thing} would miss that figure in {short}."
        alt = goal["alternative"]
        if alt and alt["meets"]:
            out += f" {_cap(_percent(alt['plan']))} would meet the goal in every year."
        elif alt:
            out += f" No setting would meet it in every year. The closest is {_sentence(_percent(alt['plan']))}"
        return out
    if goal and goal["opposite"]:
        gain = total > 0
        return (f"Over all the years the {thing} would {'bring in' if gain else 'cost'} {money(total)}, but it "
                f"would {'lose money' if gain else 'bring in money'} in {_and(goal['opposite'])}.")
    return ""


def _top_share(plan: dict, total: float) -> float | None:
    """The share of an increase that filers at $1 million or more pay, when it is worth a tile (the report's
    rule)."""
    rows = plan["distribution"]["rows"]
    whole = sum(r["total_bracket_$M"] for r in rows)
    top = sum(r["total_bracket_$M"] for r in rows if r["group"].startswith("$1M"))
    if round(whole, 1) <= 0 or total <= 0:
        return None
    share = top / whole * 100
    return share if 10 <= share <= 100 else None


def _direction(totals: list[float]) -> str:
    """'gain', 'lose' or 'mixed' for the households, from each fifth's total (positive = gain)."""
    up, down = any(v >= NONE for v in totals), any(v <= -NONE for v in totals)
    if not (up or down):
        up, down = sum(totals) > 0, sum(totals) < 0
    return "mixed" if up and down else "lose" if down else "gain"


def _income_range(rows: list[dict], i: int) -> str:
    lo, hi = rows[i]["income_lo"], rows[i]["income_hi"]
    if i == 0:
        return f"Up to ${hi:,.0f}"
    return f"${lo:,.0f} and up" if i == len(rows) - 1 else f"${lo:,.0f} to ${hi:,.0f}"


def _fifths(site, plan: dict, *, thing: str, source: str, slug: str, figure: int, table: int,
            income_table: bool) -> str:
    """The section on the credits by household fifth. Empty for a plan published without the field."""
    if "credits_by_fifth" not in plan:
        return ""
    split = plan["credits_by_fifth"]
    if not split:
        return site.section("The Credits by Household Income", "<p>The split of the credits by household income "
                            "is not available for this estimate.</p>", "credits-by-income")
    esc, rows, year = site.esc, split["rows"], split["year"]
    totals = [r["total_gain_$M"] for r in rows]
    way = _direction(totals)
    heading = {"gain": "Who Would Gain From the Credits", "lose": "Who Would Lose From the Credits",
               "mixed": "The Credits by Household Income"}[way]
    low, each = rows[0], f"${abs(rows[0]['average_gain']):,.0f}"
    if way == "mixed":
        what = (f"would see about no change in {year}" if abs(low["total_gain_$M"]) < NONE else
                f"would {'gain' if low['total_gain_$M'] > 0 else 'lose'} {money(low['total_gain_$M'])} in {year}, "
                f"about {each} a household on average")
        said = f"of households {what}. Some fifths would gain from the credits and others would lose."
    else:
        share = f"{low['total_gain_$M'] / sum(totals) * 100:.0f} percent"
        said = (f"of households would get {share} of the added credit dollars in {year}, about {each} a household "
                "on average." if way == "gain" else
                f"of households would bear {share} of the lost credit dollars in {year}, about {each} less a "
                "household on average.")
    caveat = "These are fifths of households, each holding one household in five, ranked by cash income."
    if income_table:
        caveat += (" The income tax table is by income classes of tax filers, so the two cannot be added row by "
                   "row.")
    caveat += " Not everyone who qualifies for a credit claims it, and the figures allow for that."
    caveat += (" Many Hawaiʻi households include several tax filers, so a grandparent or grown child with a low income "
               "can qualify on their own return in a household near the top of the ranking.")
    groups = [r["group"] for r in rows]
    label = (f"Change in tax credits by household fifth, tax year {year}: "
             + ", ".join(f"{g} {_short(v)}" for g, v in zip(groups, totals, strict=True)) + ".")
    if min(totals) >= 0:
        chart = site.hbar_chart(groups, [("Change in tax credits", site.C_PRIMARY, totals)], label=label, fmt=_short)
    else:
        chart = site.diverging_bar_chart(groups, totals, label=label, fmt=_short)
    cells = [[esc(r["group"]), esc(_income_range(rows, i)), f"{r['households']:,.0f}", _m1(site, r["eitc_gain_$M"]),
              _m1(site, r["food_excise_gain_$M"]), _m1(site, r["total_gain_$M"]),
              site.signed_dollars(r["average_gain"])] for i, r in enumerate(rows)]
    body = (site.lead("The lowest fifth", said) + f"<p>{caveat}</p>"
            + site.figure(figure, f"Change in Tax Credits by Household Fifth, Hawaiʻi (Tax Year {year})", chart,
                          f"{source} Millions of dollars. A positive figure means households gain.")
            + site.table(["Household fifth", "Household income", "Households", "EITC ($ millions)",
                          "Food/excise credit ($ millions)", "Total ($ millions)", "Average per household"], cells,
                         caption=f"Table {table}. Tax Credits by Household Fifth, Tax Year {year}")
            + f'<p class="ha-est__source">A positive figure means households get more under the {thing}. The '
              f'average counts every household in the fifth, including those that get nothing. '
              f'<a href="../data/{esc(slug)}/credits_by_fifth.csv">Download the figures</a>.</p>')
    return site.section(heading, body, "credits-by-income")


def build(site, slug: str) -> tuple[str, dict]:
    """(the page, its card on the front page)."""
    esc = site.esc
    plan = json.loads((site.DATA / slug / "plan.json").read_text(encoding="utf-8"))
    notes = site.Notes()
    bill, goal, years = plan["bill"], plan["goal"], plan["years"]
    thing = "bill" if bill else "plan"
    first, last = years[0], years[-1]
    span = f"tax years {first} to {last}" if first != last else f"tax year {first}"
    mid = [r["mid"] for r in plan["revenue"]]
    total = sum(mid)
    average = total / len(mid)
    kind = _signs(mid)
    run_date = site.long_date(plan["run_date"])
    year = datetime.fromisoformat(plan["run_date"]).year

    # --- hero and stat tiles
    flags = ""
    if plan.get("preview"):
        flags += ('<div class="ha-est__callout"><p><strong>Preview, not published.</strong> This page is on this '
                  "computer only.</p></div>")
    if plan["under_review"]:
        flags += ('<div class="ha-est__callout"><p><strong>An update to this estimate is under review.</strong> '
                  f"The figures below are from the model run of {esc(run_date)}.</p></div>")
    hero = f"""
<section class="ha-est__hero"><div class="ha-est__hero-inner">{flags}
<p class="ha-est__eyebrow">Estimates · {esc(plan['topic'])}</p>
<h1>{esc(plan['title'])}</h1>
<hr class="ha-est__hero-rule">
<p class="ha-est__deck">{esc(plan['intro'])}</p>
<p class="ha-est__meta">Hawaiʻi Appleseed · Model run {esc(run_date)} · {esc(_cap(span))}</p>
</div></section>"""

    moved = "more" if average > 0 else "less"
    if abs(average) < NONE:
        head = ("$0", "<strong>About no change in revenue</strong> a year on average.")
    else:
        head = (money(average), f"<strong>{_cap(moved)} revenue a year on average.</strong>")
    tiles = [(head[0], f"{head[1]} {esc(_range(plan))}")]
    if goal and goal["figure"]:
        why = f" to {_goal_words(goal)}" if goal["amount"] is not None else ""
        tiles.append((_percent(goal["figure"]), f"<strong>{esc(_cap(goal['name']))}.</strong> Chosen by Hawaiʻi Appleseed"
                      f"{esc(why)}; the {thing} leaves it blank."))
    share = _top_share(plan, total)
    if share is not None:
        tiles.append((f"{share:.0f} percent", "Share of the added income tax in "
                      f"{plan['distribution']['year']} paid by <strong>filers at $1 million or more</strong>."))
    if len(years) > 1:
        words = "No change" if abs(total) < NONE else f"{'Added' if total > 0 else 'Lost'} revenue"
        tiles.append(("$0" if abs(total) < NONE else money(total), f"<strong>{words}</strong> over {esc(span)}."))
    stats = '<div class="ha-est__stats">' + "".join(
        f'<div class="ha-est__stat"><div class="ha-est__stat-num">{esc(v)}</div>'
        f'<div class="ha-est__stat-label">{label}</div></div>' for v, label in tiles) + "</div>"
    warning = _warning(plan, thing, total)
    if warning:
        stats += ('<section class="ha-est__section"><div class="ha-est__section-inner"><div class="ha-est__callout">'
                  f"<p><strong>Read this before quoting the figures.</strong> {esc(warning)}</p></div></div></section>")

    def wrap(inner: str) -> str:            # table cells do not wrap on their own
        return f'<span style="display:block;min-width:84px;white-space:normal;text-align:left">{inner}</span>'

    # --- what changes
    if bill:
        number = re.fullmatch(r"([A-Z]+)(\d+)", bill["bill"])
        name = f"{number[1]} {number[2]}" + (f", {bill['draft']}," if bill["draft"] else "")
        url = (f"https://www.capitol.hawaii.gov/session/measure_indiv.aspx?billtype={number[1]}"
               f"&billnumber={number[2]}&year={int(bill['year'])}")
        ref = notes.ref(f"Hawaiʻi State Legislature, {esc(name.rstrip(','))}, {int(bill['year'])} session. "
                        f'<a href="{esc(url)}">capitol.hawaii.gov</a>')
        opening = site.lead(f"{esc(name)} would change", f"the parts of Hawaiʻi’s tax law below.{ref}")
    else:
        opening = site.lead("This plan would change", "the parts of Hawaiʻi’s tax law below.")
    rows = []
    for c in plan["changes"]:
        cites = _CITE.findall(c["current"])
        now = esc(_cap(_CITE.sub("", c["current"])))
        now += "".join(notes.ref(f"Current law: {esc(x.replace('HRS', 'Hawaiʻi Revised Statutes', 1))}.")
                       for x in cites)
        after = esc(c["plan"]) + (" <strong>Filled in by Hawaiʻi Appleseed.</strong>" if c["filled"] else "")
        rows.append([wrap(esc(c["change"])), wrap(now), wrap(after)])
    changes = site.section(f"What the {_cap(thing)} Would Change", opening + (site.table(
        ["Change", wrap("Current law"), wrap(f"Under the {thing}")], rows,
        caption=f"Table 1. Current Law and the {_cap(thing)}") if rows else ""), "changes")

    # --- revenue
    number = 2                                  # the next table
    heading = {"raise": "What It Would Raise", "cost": "What It Would Cost"}.get(kind, "What It Would Do to Revenue")
    if kind == "raise":
        said = f"the {thing} would raise {money(average)} a year on average from Hawaiʻi residents, {span}."
    elif kind == "cost":
        said = f"the {thing} would cost {money(average)} a year on average, {span}."
    elif kind == "mixed":
        up = _and([str(y) for y, v in zip(years, mid, strict=True) if v > NONE])
        down = _and([str(y) for y, v in zip(years, mid, strict=True) if v < -NONE])
        said = (f"the {thing} would add revenue in {up} and give up revenue in {down}. Across {span} that is "
                f"{_gain_or_loss(average)} a year on average.")
    else:
        said = f"the {thing} would leave revenue about unchanged, {span}."
    cats = [str(y) for y in years]
    label = f"Change in revenue by tax year, middle scenario: {', '.join(f'{y} {_short(v)}' for y, v in zip(years, mid, strict=True))}."
    if min(mid) >= 0:
        chart = site.column_chart(cats, [("Change in revenue", site.C_PRIMARY, mid)], label=label, fmt=_short)
    else:
        chart = site.diverging_bar_chart(cats, mid, label=label, fmt=_short)
    source = "Source: Hawaiʻi Appleseed estimates, Census-Forecaster tax model; resident filers only."
    keys = [("low", "Lower"), ("mid", "Middle"), ("high", "Higher"), ("static_mid", "Before people respond")]
    keys = [(k, h) for k, h in keys if all(r[k] is not None for r in plan["revenue"])]
    by_year = [[str(r["year"]), *(_m1(site, r[k]) for k, _ in keys)] for r in plan["revenue"]]
    revenue = (site.lead("In the middle scenario,", esc(said))
               + site.figure(1, f"Change in Revenue by Tax Year, Hawaiʻi ({first} to {last})", chart,
                             f"{source} Middle scenario, against current law. A negative figure is revenue given up.")
               + site.table(["Tax year", *(h for _, h in keys)], by_year,
                            caption=f"Table {number}. Change in Revenue Against Current Law ($ Millions)")
               + f'<p class="ha-est__source">{source} “Before people respond” is the middle scenario with no change '
                 "in what people do.</p>")
    number += 1
    if plan["credits"]:
        split = [[str(c["year"]), _m1(site, c["income_tax"]), _m1(site, c["credits"]), _m1(site, v)]
                 for c, v in zip(plan["credits"], mid, strict=True)]
        revenue += (site.table(["Tax year", "Income tax", "Tax credits", "Net change"], split,
                               caption=f"Table {number}. Income Tax and Tax Credits, Middle Scenario ($ Millions)")
                    + "<p>A tax credit that grows is revenue the state gives up, so it shows as a negative figure.</p>")
        number += 1
    revenue = site.section(heading, revenue, "revenue")

    # --- who pays
    dist = plan["distribution"]["rows"]
    totals = [r["total_bracket_$M"] for r in dist]
    pays = any(v > NONE for v in totals) or any(r["pct_pay_more"] > 0 for r in dist)
    gains = any(v < -NONE for v in totals) or any(r["pct_pay_less"] > 0 for r in dist)
    if plan["credits"] and (pays or gains):
        who = "Income Tax by Income Class"          # who gains from the credits is not in these figures
    elif kind == "mixed" or (pays and gains):
        who = "Who Pays and Who Gains"
    elif (gains and not pays) or (not pays and kind == "cost"):
        who = "Who Would Gain"
    else:
        who = "Who Would Pay"
    split = plan.get("credits_by_fifth")
    income_table = not (plan["credits"] and not pays and not gains)
    if not income_table:
        follows = " The next section shows the credits by household income." if split else ""
        body = (f"<p>Not shown: this {thing} changes only tax credits, and the figures by income class cover income "
                f"tax alone.{follows}</p>")
    else:
        groups = [r["group"] for r in dist]
        label = (f"Change in income tax by income class, tax year {plan['distribution']['year']}: "
                 + ", ".join(f"{g} {_short(v)}" for g, v in zip(groups, totals, strict=True)) + ".")
        if min(totals) >= 0:
            chart = site.hbar_chart(groups, [("Change in income tax", site.C_PRIMARY, totals)], label=label,
                                    fmt=_short)
        else:
            chart = site.diverging_bar_chart(groups, totals, label=label, fmt=_short)
        rows = [[esc(r["group"]), f"{r['filer_count']:,.0f}", site.signed_dollars(r["avg_bracket_change"]),
                 _m1(site, r["total_bracket_$M"]), f"{r['pct_pay_more']:.0f}", f"{r['pct_pay_less']:.0f}"]
                for r in dist]
        ty = plan["distribution"]["year"]
        left = ""
        if split:
            left = " Changes to tax credits are not in these figures; the next section shows them."
        elif plan["credits"]:
            left = " Changes to tax credits, and the families who gain or lose from them, are not in these figures."
        scope = (f"cover income tax only, for tax year {ty}, before people change what they do.{left} A positive "
                 "figure means that income class pays more.")
        if share is None:
            opening = site.lead("These figures cover", scope.removeprefix("cover "))
        else:
            top = [r for r in dist if r["group"].startswith("$1M")]
            each = sum(r["total_bracket_$M"] for r in top) * 1e6 / sum(r["filer_count"] for r in top)
            opening = (site.lead("Filers at $1 million or more", f"would pay {share:.0f} percent of the added income "
                                 f"tax in {ty}, about ${round(each, -2):,.0f} more each on average.")
                       + f"<p>These figures {scope}</p>")
        body = (opening
                + site.figure(2, f"Change in Income Tax by Income Class, Hawaiʻi (Tax Year {ty})", chart,
                              f"{source} Millions of dollars.")
                + site.table(["Income class", "Tax filers", "Average change per filer", "Total change ($ millions)",
                              "Percent paying more", "Percent paying less"], rows,
                             caption=f"Table {number}. Income Tax by Income Class, Tax Year {ty}"))
    who = site.section(who, body, "who-pays")
    credit_split = _fifths(site, plan, thing=thing, source=source, slug=slug,
                           figure=3 if income_table else 2, table=number + 1 if income_table else number,
                           income_table=income_table)

    # --- how sure
    sure = site.lead("These are estimates, not predictions.", "We ran the "
                     f"{thing} under lower, middle and higher assumptions.{esc(_range_sentence(plan))}")
    stress = plan["stress"]
    if stress:
        measure = "worst year" if goal["every_year"] else "yearly average"
        sure += (f"<p>We also scored it in {stress['of']} cases that vary the level of capital gains, how strongly "
                 f"people respond and the path of top incomes. It reached the goal, to {esc(_goal_words(goal))}, in "
                 f"{stress['reached']} of them. Across the cases the {measure} ran from "
                 f"{esc(_gain_or_loss(stress['lowest']))} to {esc(_gain_or_loss(stress['highest']))}. These are "
                 "cases, not a probability: nothing says how likely each one is.</p>")
    sure = site.section("How Sure Are These Numbers", sure, "how-sure")

    # --- not counted
    items = ["Hawaiʻi residents only.", *(_sentence(x) for x in plan["not_modeled"]),
             *(f"Assumed: {_sentence(x)}" for x in plan["assumed"])]
    missing = site.section("What Is Not Counted",
                           "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in items) + "</ul>", "not-counted")

    # --- method and downloads
    commit = plan["model_commit"] or ""
    code_ref = ""
    if re.fullmatch(r"[0-9a-f]{7,40}", commit):
        code_ref = notes.ref(f"Hawaiʻi Appleseed, Census-Forecaster model, commit <code>{commit[:10]}</code>. "
                             f'<a href="{site.REPO_URL}/tree/{commit}">github.com</a>')
    base = f"../data/{esc(slug)}"
    fifth_item = (f'\n<li><a href="{base}/credits_by_fifth.csv"><code>credits_by_fifth.csv</code></a>: the credits by '
                  "household fifth</li>" if split else "")
    method = site.section("How These Estimates Are Calculated", f"""
{site.lead("A language model read", f"the {thing} text and matched it to the settings of our tax model. A person at Hawaiʻi Appleseed reviewed the result. The figures come from the tax model, not from the language model.")}
<p>The tax model uses a stand-in for Hawaiʻi’s taxpayers, built from Census Bureau survey data and state tax statistics. It figures each household’s tax under current law and again under the {thing}, and the estimate is the difference.{code_ref} <a href="{esc(plan['link'])}">Try this {thing} in the tax simulator</a>.</p>
<h3 style="font-size:18px;margin:28px 0 10px">Download the data</h3>
<ul class="ha-est__downloads">
<li><a href="{base}/revenue_by_year.csv"><code>revenue_by_year.csv</code></a>: change in revenue by tax year and scenario, $ millions</li>
<li><a href="{base}/distribution.csv"><code>distribution.csv</code></a>: income tax by income class</li>{fifth_item}
<li><a href="{base}/plan.json"><code>plan.json</code></a>: every figure on this page</li>
</ul>
""", "method")
    endnotes = site.section("Endnotes", notes.html(), "endnotes") if notes.items else ""
    page = site.page(slug=slug, title=f"{plan['title']} | Hawaiʻi Appleseed Estimates", description=plan["intro"],
                     body=hero + stats + changes + revenue + who + credit_split + sure + missing + method + endnotes,
                     depth=1, year=year)
    card = {
        "slug": slug,
        "category": "proposed",
        "eyebrow": plan["topic"],
        "title": plan["title"],
        "text": plan["card"],
        "stat": "$0" if abs(average) < NONE else money(average),
        "stat_label": ("change in revenue a year on average" if abs(average) < NONE else
                       f"{moved} revenue a year on average, {span}"),
        "date": run_date,
        "year": year,
    }
    return page, card
