"""Hawaii tax law year by year, as one page: a row for each provision, a column for each year, the words behind each value.

    python -m tax_law timeline -o timeline.html
    python -m tax_law timeline --bill X.spec.yaml -o bill.html      # with a bill's plan under each provision it changes

Internal: no person has checked the records line by line, and the page says so.
"""
from __future__ import annotations

import html
import json
from typing import Any

from tax_law import find, overlay, words
from tax_law.corpus import LATEST_SESSION, Record
from tax_law.review import GROUPS

FIRST, LAST = 2024, find.HORIZON


def short(rid: str, year: int, r: Record | None) -> str:
    """A value small enough for a cell; the panel gives it in full."""
    v: Any = r and r.value
    if v is None:
        return find.said(rid, year, r)
    if rid == "income_tax.brackets":
        (_, low), (first, _), *_, (top, high) = v["single"]
        return f"{low:g}% under ${first:,.0f} to {high:g}% over ${top:,.0f} (single)"
    if rid == "income_tax.standard_deduction":
        return f"${v['single']:,.0f} single, ${v['married_filing_jointly']:,.0f} joint"
    if rid == "credits.food_excise.table":
        return f"Up to ${v['single'][0][1]:,} a person"
    if rid == "credits.care.expense_limits":
        return f"Up to ${v['one']:,} of costs, ${v['two_or_more']:,} for two"
    if rid == "credits.renters":
        return "$50 an exemption"
    return words.value(rid, v)


def bill_rows(plan: dict, as_of: int = LATEST_SESSION) -> dict[str, list[dict]]:
    """{provision: its cells with the bill}: ``same`` where the bill leaves the law as it is. Only provisions it changes."""
    years = range(FIRST, LAST + 1)
    laid = overlay.lay_state(plan, years, as_of) if overlay.is_state(plan) else overlay.lay(plan, years, as_of)
    start = plan.get("effective") or ""
    out: dict[str, list[dict]] = {}
    for rid in dict.fromkeys(c.id for c in laid):
        cells: list[dict] = []
        at = {y: c for c in laid if c.id == rid for y in range(c.first_year, c.last_year + 1)}
        for year in years:
            c = at.get(year)
            cell: dict = {"from": year, "to": year, "same": c is None}
            if c:
                new, old = c.proposed.value, c.current and c.current.value
                mid = f"From {start}: " if start[:4] == str(year) and not start.endswith("-01-01") else ""
                cell |= {"short": mid + short(rid, year, c.proposed), "full": mid + find.said(rid, year, c.proposed),
                         "lines": [f"{who}: {text}" if who else text for who, text in words.differences(rid, old, new)]}
            if cells and {**cells[-1], "from": 0, "to": 0} == {**cell, "from": 0, "to": 0}:
                cells[-1]["to"] = year
            else:
                cells.append(cell)
        out[rid] = cells
    return out


def rows(as_of: int = LATEST_SESSION) -> list[dict]:
    """Each provision with its runs of years. ``why``: how a run began - an act set it, or the one before it ran out."""
    out = []
    for rid, label in words.LABELS.items():
        cells: list[dict] = []
        before: Record | None = None
        for a, b, r in find.runs(rid, FIRST, LAST, as_of):
            full = find.said(rid, a, r)
            why = ""
            if cells and full != cells[-1]["full"]:
                why = "lapse" if before and before.last_year == a - 1 else "act"
            elif cells:
                cells[-1]["to"] = b                                    # a new record with the same value: nothing changed
                before = r
                continue
            quotes = [[e["quote"], find.link(e["source"])] for e in r.evidence] if r else []
            if r and r.table:
                quotes = [["The rate table in the act.", find.link(r.table["source"])]]
            cells.append({"from": a, "to": b, "short": short(rid, a, r), "full": full, "why": why, "none": r is None or r.value is None,
                          "cite": words.cite(r) if r else "", "note": r.note if r else "", "quotes": quotes,
                          "table": [[words.STATUS_WORDS[s], t] for s, t in r.value.items()] if r and r.table else None})
            before = r
        use = next(x.model for _, _, x in find.runs(rid, FIRST, LAST, as_of) if x)
        out.append({"id": rid, "label": label, "group": GROUPS[rid.split(".")[0] + "."], "scored": use != "not_modeled", "cells": cells})
    return out


def page(plan: dict | None = None, as_of: int = LATEST_SESSION) -> str:
    data = rows(as_of)
    name, notes = "", []
    if plan:
        name = str(plan.get("label") or plan.get("name") or "the bill")
        laid = bill_rows(plan, as_of)
        for r in data:
            r["bill"] = laid.get(r["id"])
        notes = [f"General excise tax on {what}: {does}, from {plan['effective']}." for what, does in overlay.state_exemptions(plan)]
        if not laid and not notes:
            notes = ["This plan changes nothing in the law shown."]
    years = list(range(FIRST, LAST + 1))
    # "</" inside a script would end it
    blob = json.dumps({"rows": data, "years": years, "bill": name}, ensure_ascii=False).replace("</", "<\\/")
    groups = "".join(f'<option>{html.escape(g)}</option>' for g in dict.fromkeys(GROUPS.values()))
    said = (f"<p><b>{html.escape(name[:1].upper() + name[1:])}</b> is laid over the law under each provision it changes. It shows what the bill's plan holds, which "
            "a computer read from the bill: other parts of the bill are not here. Years are shown as if the bill had no end unless its plan has one.</p>"
            + "".join(f"<p>{html.escape(n)}</p>" for n in notes)) if plan else ""
    title = "Hawai\u02bbi tax law, year by year" + (f", with {name}" if plan else "")
    return (_PAGE.replace("{{GROUPS}}", groups).replace("{{SESSION}}", str(as_of)).replace("{{TITLE}}", html.escape(title))
            .replace("{{BILL}}", said).replace("{{MOVES}}", "Only provisions the bill changes" if plan else "Only provisions that change")
            .replace("{{KEY}}", '<span><i class="bill"></i>With the bill</span>' if plan else "")
            .replace("{{COUNT}}", str(len(data))).replace("{{DATA}}", blob))


_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{{TITLE}}</title><style>
:root{color-scheme:light;--ink:#2F3E46;--soft:#5b6a70;--line:#CAD2C5;--tint:#F4F7F4;--act:#DCE8DF;--actline:#52796F;--lapse:#F3E3C6;--lapseline:#A87420}
*{box-sizing:border-box}body{font:15px/1.45 -apple-system,"Segoe UI",sans-serif;color:var(--ink);background:#fff;margin:0;padding:1.5rem 1.5rem 3rem}
h1{font-size:1.6rem;margin:0 0 .25rem}p{margin:.25rem 0 .75rem;max-width:62rem}.soft{color:var(--soft);font-size:.9rem}
.bar{display:flex;flex-wrap:wrap;gap:.75rem 1.25rem;align-items:center;margin:1rem 0 .75rem}
select,input[type=search]{font:inherit;padding:.35rem .5rem;border:1px solid #8d9a94;border-radius:4px;background:#fff;color:inherit}
.key{display:flex;flex-wrap:wrap;gap:.4rem 1.1rem;font-size:.85rem}.key i{display:inline-block;width:1.4rem;height:.95rem;vertical-align:-2px;margin-right:.35rem;border:1px solid var(--line)}
.key .act,.act button{background:var(--act);box-shadow:inset 4px 0 var(--actline)}.key .lapse,.lapse button{background:var(--lapse);box-shadow:inset 4px 0 var(--lapseline)}
.key .none,.none button{background:repeating-linear-gradient(45deg,#fff 0 5px,#e6eae4 5px 7px)}
.key .bill,.bill button{background:#DDE6F4;box-shadow:inset 4px 0 #3F629E}.bill button{font-weight:600}tr.with th{padding-left:1rem;font-weight:600}td.same{color:var(--soft);font-size:.82rem;padding:.35rem .65rem;vertical-align:middle;border-top:1px dashed var(--line)}
.act.none button{box-shadow:inset 4px 0 var(--actline)}.lapse.none button{box-shadow:inset 4px 0 var(--lapseline)}
.wrap{overflow-x:auto}table{border-collapse:separate;border-spacing:2px;width:100%;min-width:72rem;table-layout:fixed}
col.name{width:17rem}thead th{position:sticky;top:0;background:#fff;text-align:left;padding:.3rem .45rem;border-bottom:2px solid var(--ink);z-index:2}
thead small{display:block;font-weight:400;color:var(--soft)}tbody th{text-align:left;font-weight:500;padding:.35rem .5rem .35rem 0;vertical-align:middle;font-size:.9rem}
tbody th small{display:block;font-weight:400;color:var(--soft)}tr.g th{font-size:1.05rem;font-weight:700;padding-top:1.1rem}td{padding:0;height:1px}
td button{font:inherit;font-size:.82rem;line-height:1.3;color:inherit;text-align:left;width:100%;height:100%;min-height:2.9rem;padding:.35rem .5rem .35rem .65rem;border:0;border-radius:4px;background:var(--tint);cursor:pointer;display:block}
td button span{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
td button:hover,td button:focus-visible{outline:2px solid var(--ink);outline-offset:0}
dialog{border:0;border-radius:8px;padding:1.25rem 1.5rem;width:min(44rem,94vw);max-height:86vh;overflow:auto;color:inherit;box-shadow:0 8px 40px #2F3E4655}
dialog::backdrop{background:#2F3E4666}dialog h2{margin:0 2.5rem .1rem 0;font-size:1.2rem}dialog .x{position:absolute;right:.9rem;top:.9rem;font:inherit;border:1px solid var(--line);background:#fff;border-radius:4px;padding:.2rem .6rem;cursor:pointer}
.run{border-top:1px solid var(--line);padding:.7rem 0}.run.on{background:var(--tint);margin:0 -.75rem;padding:.7rem .75rem}.run b{font-weight:600}
blockquote{margin:.4rem 0;padding-left:.7rem;border-left:3px solid var(--line);font-size:.88rem}a{color:#3F5F57}
.rates{border-spacing:0;width:auto;min-width:0;table-layout:auto;font-size:.85rem;margin:.4rem 0}.rates td,.rates th{height:auto;padding:.1rem .9rem .1rem 0;position:static;border:0;font-weight:400}.rates th{font-weight:600}
.who{font-weight:600;font-size:.88rem;margin-top:.45rem}.who::first-letter{text-transform:uppercase}.moves{columns:2;list-style:none;margin:.1rem 0;padding:0;font-size:.88rem}
@media print{.bar{display:none}body{padding:0}}
</style>
<h1>{{TITLE}}</h1>{{BILL}}
<p>{{COUNT}} provisions as they stand after the {{SESSION}} session. Choose a cell for the statute's words and a link.</p>
<p class="soft"><b>Internal.</b> A computer has checked each figure against its quoted text. No person has checked them all against the statutes. Income taxes and credits run by tax year, the other taxes by calendar year.</p>
<div class="bar"><label>Tax <select id="group"><option value="">All</option>{{GROUPS}}</select></label>
<label>Find <input type="search" id="q" placeholder="solar, food, renters"></label>
<label><input type="checkbox" id="moves" checked> {{MOVES}}</label>
<label><input type="checkbox" id="scored"> Only those used in estimates</label></div>
<div class="key"><span><i class="act"></i>Changed or ended by an act</span><span><i class="lapse"></i>Changed because a temporary law ran out</span><span><i class="none"></i>Not in law, or no record</span>{{KEY}}</div>
<div class="wrap"><table id="t"><colgroup><col class="name"></colgroup><thead></thead><tbody></tbody></table></div><p id="empty" class="soft" hidden>No provision matches.</p>
<dialog id="d" aria-labelledby="dh"></dialog>
<script type="application/json" id="data">{{DATA}}</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),$=s=>document.querySelector(s);
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const span=c=>c.from===c.to?String(c.from):c.to===D.years.at(-1)?c.from+' on':c.from+' to '+c.to;
D.years.forEach(()=>$('colgroup').append(el('col')));
function draw(){
  const g=$('#group').value,q=$('#q').value.trim().toLowerCase(),moves=$('#moves').checked&&!q,sc=$('#scored').checked;
  const show=D.rows.filter(r=>(!g||r.group===g)&&(!moves||(D.bill?r.bill:r.cells.length>1))&&(!sc||r.scored)&&(!q||(r.label+' '+r.id+' '+r.cells.map(c=>c.full).join(' ')).toLowerCase().includes(q)));
  const head=el('tr');head.append(el('th','','Provision'));
  D.years.forEach(y=>{const n=show.filter(r=>r.cells.some(c=>c.why&&c.from===y)).length,th=el('th','',y);th.append(el('small','',n?n+(n===1?' change':' changes'):'\\u00a0'));head.append(th)});
  $('thead').replaceChildren(head);const body=[];let last='';
  for(const r of show){
    if(r.group!==last){last=r.group;const tr=el('tr','g'),th=el('th','',last);th.colSpan=D.years.length+1;tr.append(th);body.push(tr)}
    const tr=el('tr'),th=el('th','',r.label);th.append(el('small','',r.scored?'Used in estimates':'On record only'));tr.append(th);
    r.cells.forEach((c,i)=>{const td=el('td',[c.why,c.none?'none':''].join(' ').trim());td.colSpan=c.to-c.from+1;
      const b=el('button');b.append(el('span','',c.short));b.title=span(c)+': '+c.full;b.onclick=()=>open_(r,i);td.append(b);tr.append(td)});
    body.push(tr);
    if(r.bill){const w=el('tr','with');w.append(el('th','','With '+D.bill));
      r.bill.forEach((c,i)=>{const td=el('td',c.same?'same':'bill',c.same?'no change':null);td.colSpan=c.to-c.from+1;
        if(!c.same){const b=el('button');b.append(el('span','',c.short));b.title=span(c)+': '+c.full;b.onclick=()=>openBill(r,i);td.append(b)}w.append(td)});body.push(w)}}
  $('tbody').replaceChildren(...body);$('#empty').hidden=show.length>0}
function open_(r,i){
  const d=$('#d'),x=el('button','x','Close');x.onclick=()=>d.close();const h=el('h2','',r.label);h.id='dh';
  const out=[x,h,el('div','soft',r.scored?'Used in estimates':'On record only: the model does not score it')];
  r.cells.forEach((c,j)=>{const s=el('div','run'+(i===j?' on':''));s.append(el('b','',span(c)));
    if(c.why)s.append(el('span','soft',c.why==='lapse'?'  the temporary law before it ran out':'  changed by an act'));
    if(c.table){const t=el('table','rates'),hr=el('tr');c.table.forEach(([n])=>{const th=el('th','',n);th.colSpan=2;hr.append(th)});t.append(hr);
      c.table[0][1].forEach((_,k)=>{const tr=el('tr');c.table.forEach(([,rows])=>{tr.append(el('td','','over $'+rows[k][0].toLocaleString('en-US')),el('td','',rows[k][1]+'%'))});t.append(tr)});s.append(t)}
    else s.append(el('div','',c.full));
    if(c.cite)s.append(el('div','soft',c.cite));if(c.note)s.append(el('div','soft',c.note));
    c.quotes.forEach(([t,u])=>{const q=el('blockquote','',t+' '),a=el('a','','Source');a.href=u;a.target='_blank';a.rel='noopener';q.append(a);s.append(q)});out.push(s)});
  d.replaceChildren(...out);d.showModal();d.querySelector('.on').scrollIntoView({block:'nearest'})}
function openBill(r,i){
  const d=$('#d'),x=el('button','x','Close');x.onclick=()=>d.close();const h=el('h2','',r.label);h.id='dh';
  const out=[x,h,el('div','soft','Current law and '+D.bill)];
  r.bill.forEach((c,j)=>{const s=el('div','run'+(i===j?' on':''));s.append(el('b','',span(c)));
    if(c.same)s.append(el('div','','No change from current law'));else c.lines.forEach(l=>{l=l.replaceAll('->','\\u2192');const parts=l.split('; ');
      if(parts.length<4){s.append(el('div','',l));return}
      const who=parts[0].match(/^([a-z ]+): (.*)$/);if(who){s.append(el('div','who',who[1]));parts[0]=who[2]}
      const u=el('ul','moves');parts.forEach(p=>u.append(el('li','',p)));s.append(u)});out.push(s)});
  d.replaceChildren(...out);d.showModal();d.querySelector('.on').scrollIntoView({block:'nearest'})}
$('#d').onclick=e=>{if(e.target===$('#d'))$('#d').close()};
['#group','#q','#moves','#scored'].forEach(s=>$(s).addEventListener('input',draw));draw();
</script></html>
"""
