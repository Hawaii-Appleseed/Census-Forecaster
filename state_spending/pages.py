"""One reading of a budget book page: words with positions to rows, columns, sections and fund lines.

The same code reads the PDF's text layer and the text recognition of ``vision.py``; both arrive as words
``(x0, y0, x1, y1, text)`` in page points. Nothing here opens a file, so it runs anywhere.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import cache
from statistics import median
from typing import NamedTuple

COLUMNS = 8
PREFIXES = "AGS|AGR|ATG|BED|BUF|CCA|DEF|EDN|GOV|HHL|HMS|HRD|HTH|LAW|LBR|LNR|LTG|PSD|SUB|TAX|TRN|UOH"


class Word(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def x(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def y(self) -> float:
        return (self.y0 + self.y1) / 2


# Look-alikes: Cyrillic and Greek from the recognition, letters for digits from the old text layers.
FOLD = str.maketrans("АВЕКМНОРСТХЗБІ" "авекмнорстхзбі" "ΟοΙ", "ABEKMHOPCTX36I" "abekmhopctx36i" "OoI")
DIGITS = str.maketrans({"o": "0", "O": "0", "l": "1", "I": "1", "!": "1", "s": "5", "S": "5", "B": "8", "’": "'", "‘": "'"})
NUMERICISH = re.compile(r"^[-($]*[\doOlIsSB][\doOlIsSB,.' ’]*[)\]|:]*$")


def amount(text: str) -> int | None:
    """The dollar figure a word prints, or None for a position count, a rule or a label."""
    t = text.translate(FOLD).strip(" $|¦:;[]{}_~")
    if "*" in t or not any(c.isdigit() for c in t):
        return None
    t = t.translate(DIGITS).strip(" .,'")
    negative = t.startswith(("-", "("))
    t = t.strip("-()|")
    if not re.fullmatch(r"\d[\d,.' ]*", t) or re.search(r"\.\d{1,2}$", t):
        return None
    groups = [g for g in re.split(r"[,.' ]+", t) if g]
    if len(groups) > 1 and len(groups[-1]) == 4 and groups[-1].endswith("1"):
        groups[-1] = groups[-1][:3]                 # the printed rule after column 4, read as a 1
    n = int("".join(groups))
    return -n if negative else n


def split_words(words: list[Word]) -> list[Word]:
    """One word per blank-separated piece; a piece of a number stays with the rest of it."""
    out = []
    for w in words:
        w = w._replace(text=w.text.translate(FOLD))
        pieces = list(re.finditer(r"\S+", w.text))
        if len(pieces) < 2:
            out.append(w)
            continue
        step = (w.x1 - w.x0) / len(w.text)
        merged: list[list] = []
        for m in pieces:
            broken = merged and re.search(r"\d[,.]$", merged[-1][2]) and re.match(r"[\doO]{3}\b", m.group())
            if broken or (merged and re.search(r"\d$", merged[-1][2]) and re.match(r"[,.][\doO]{3}\b", m.group())):
                merged[-1][1], merged[-1][2] = m.end(), merged[-1][2] + m.group()
            else:
                merged.append([m.start(), m.end(), m.group()])
        out += [Word(w.x0 + step * a, w.y0, w.x0 + step * b, w.y1, t) for a, b, t in merged]
    return out


def tilt(words: list[Word]) -> float:
    """The slope of the text lines, found as the one that packs words most tightly into rows."""
    def packed(slope: float) -> float:
        ys = sorted(w.y - slope * w.x for w in words)
        score, j = 0, 0
        for i, y in enumerate(ys):
            while y - ys[j] > 2.0:
                j += 1
            score += i - j
        return score

    flat = packed(0.0)
    best = max((i / 1000 for i in range(-20, 21)), key=lambda s: (packed(s), -abs(s)))
    return best if packed(best) > flat * 1.02 else 0.0


def rows_of(words: list[Word], tolerance: float = 4.0) -> list[list[Word]]:
    """Words grouped into printed lines, top to bottom, each left to right."""
    if not words:
        return []
    slope = tilt(words)
    rows: list[list[Word]] = []
    level = None
    for y, w in sorted(((w.y - slope * w.x, w) for w in words), key=lambda p: (p[0], p[1].x0)):
        if level is None or y - level > tolerance:
            rows.append([])
            level = y
        else:
            level = (level * len(rows[-1]) + y) / (len(rows[-1]) + 1)
        rows[-1].append(w)
    rows = [sorted(r, key=lambda w: w.x0) for r in rows]
    return [join_fragments(r) for r in rows]


def join_fragments(row: list[Word]) -> list[Word]:
    """'4,1' beside '25,902' is one number: columns stand much further apart than a broken word."""
    out: list[Word] = []
    for w in row:
        if (out and w.x0 - out[-1].x1 < 4.5 and NUMERICISH.match(out[-1].text) and NUMERICISH.match(w.text)
                and (re.search(r"[,.']$", out[-1].text) or re.match(r"[,.']", w.text))):
            a = out[-1]
            out[-1] = Word(a.x0, min(a.y0, w.y0), w.x1, max(a.y1, w.y1), a.text + w.text)
        else:
            out.append(w)
    return out


def header_edges(rows: list[list[Word]], book: int) -> dict[int, float]:
    """Right edge of each year column found in the page's header; column 0 is fiscal year ``book``."""
    for row in rows[:16]:
        found = {}
        for w in row:
            m = re.search(r"(20\d\d)-(\d\d)\W*$", w.text.translate(DIGITS))
            if m and int(m.group(2)) == (int(m.group(1)) + 1) % 100:
                col = int(m.group(1)) - (book - 1)
                if 0 <= col < COLUMNS:
                    found[col] = w.x1
        if len(found) >= 2:
            return found
    return {}


def fill_edges(found: dict[int, float], template: dict[int, float]) -> dict[int, float]:
    """All the columns of a page: the ones its header shows, the rest from the volume's usual places."""
    shift = median(found[c] - template[c] for c in found if c in template) if set(found) & set(template) else 0.0
    near = {c: x for c, x in found.items() if c not in template or abs(x - template[c] - shift) <= 12}
    return {c: near.get(c, x + shift) for c, x in template.items()} | near


def cells(row: list[Word], edges: dict[int, float]) -> tuple[str, dict[int, int]]:
    """A row's label and its amounts by column. A column with nothing printed is simply absent."""
    cols = sorted(edges)
    pitch = median((edges[b] - edges[a]) / (b - a) for a, b in zip(cols, cols[1:], strict=False))
    label, found = [], {}
    for w in row:
        if w.x < edges[cols[0]] - 0.85 * pitch:
            label.append(w.text)
            continue
        value = amount(w.text)
        if value is None:
            continue
        col = min(cols, key=lambda c: abs(edges[c] - w.x1))
        off = w.x1 - edges[col]
        if abs(off) > 0.45 * pitch or (col == 3 and w.text.strip() == "1" and off > 3):
            continue
        if col not in found or len(w.text) > found[col][1]:
            found[col] = (value, len(w.text))
    return " ".join(label), {c: v for c, (v, _) in found.items()}


def page_cells(rows: list[list[Word]], edges: dict[int, float]) -> list[tuple[str, dict[int, int]]]:
    """``cells`` for a whole page. Amounts that came loose from a tilted or uneven line go back to it."""
    out: list[tuple[str, dict[int, int], float]] = []
    for row in rows:
        if re.fullmatch(r"[-–— ]+\d+[-–— ]+", " ".join(w.text for w in row)):
            continue                                        # the printed page number
        label, values = cells(row, edges)
        y = median(w.y for w in row)
        if out and y - out[-1][2] < 8.5:
            above, have, _ = out[-1]
            if not set(have) & set(values):
                if values and not letters(label) and takes_amounts(above):
                    out[-1] = (above, have | values, y)     # loose amounts just under their label
                    continue
                if have and not letters(above) and takes_amounts(label):
                    out.pop()                               # loose amounts just over their label
                    values = have | values
        out.append((label, values, y))
    return [(label, values) for label, values, _ in out]


def takes_amounts(label: str) -> bool:
    return classify(label)[0] in ("fund", "cost", "total")


def letters(text: str) -> str:
    return re.sub(r"[^A-Z]", "", text.translate(FOLD).upper())


LABELS = {  # canonical letters -> (kind, key)
    "CURRENTLEASEPAYMENTS": ("head", "lease"),
    "OPERATINGCOST": ("head", "operating"),
    "CAPITALINVESTMENT": ("head", "capital"),
    "CAPITALIMPROVEMENTCOSTS": ("head", "capital"),
    "CAPITALINVESTMENTCOSTS": ("head", "capital"),
    "CAPITALAPPROPRIATIONS": ("head", "capital"),
    "CAPITALIMPROVEMENTAPPROPRIATIONS": ("head", "capital"),
    "BYMEANSOFFINANCING": ("other", "mof"),
    "TOTALCURRENTLEASEPAYMENTSC": ("total", "lease"),
    "TOTALOPERATINGCOST": ("total", "operating"),
    "TOTALCAPITALCOST": ("total", "capital"),
    "TOTALCAPITALAPPROPRIATIONS": ("total", "capital"),
    "TOTALCAPITALEXPENDITURES": ("total", "capital"),
    "TOTALPOSITIONS": ("other", "positions"),
    "TOTALPERMPOSITIONS": ("other", "positions"),
    "TOTALTEMPPOSITIONS": ("other", "positions"),
    "TOTALPROGRAMCOST": ("other", "program"),
    "PERSONALSERVICES": ("cost", "ps"),
    "OTHERCURRENTEXPENSES": ("cost", "oce"),
    "EQUIPMENT": ("cost", "equipment"),
    "MOTORVEHICLE": ("cost", "vehicle"),
    "MOTORVEHICLES": ("cost", "vehicle"),
    "PLANS": ("cost", "plans"),
    "LANDACQUISITION": ("cost", "land"),
    "DESIGN": ("cost", "design"),
    "CONSTRUCTION": ("cost", "construction"),
    "GENERALFUND": ("fund", "GF"),
    "SPECIALFUND": ("fund", "special"),
    "FEDERALFUNDS": ("fund", "federal"),
    "OTHERFEDERALFUNDS": ("fund", "other federal"),
    "PRIVATECONTRIBUTIONS": ("fund", "private"),
    "PRIVATECONTRIB": ("fund", "private"),
    "COUNTYFUNDS": ("fund", "county"),
    "TRUSTFUNDS": ("fund", "trust"),
    "INTERDEPTTRANSFERS": ("fund", "interdept"),
    "INTERDEPTTRANSFER": ("fund", "interdept"),
    "REVOLVINGFUND": ("fund", "revolving"),
    "OTHERFUNDS": ("fund", "other"),
    "FEDERALSTIMULUSFUNDS": ("fund", "stimulus"),
    "GOBONDS": ("fund", "go"),
    "GENERALOBLIGATIONBONDS": ("fund", "go"),
    "GOBONDSREIMB": ("fund", "go reimb"),
    "GOREIMB": ("fund", "go reimb"),
    "GOBONDSREPAID": ("fund", "go reimb"),
    "REVENUEBONDS": ("fund", "revenue bond"),
}


@cache
def classify(label: str) -> tuple[str, str]:
    key = letters(label)
    if key in LABELS:
        return LABELS[key]
    if len(key) < 5:
        return "other", ""
    best = max(LABELS, key=lambda k: SequenceMatcher(None, key, k).ratio())
    if SequenceMatcher(None, key, best).ratio() >= 0.85:
        return LABELS[best]
    for start, found in (("TOTALCURRENT", ("total", "lease")), ("TOTALOPERATING", ("total", "operating")),
                         ("TOTALCAPITAL", ("total", "capital"))):
        if key.startswith(start) and "POSITION" not in key:
            return found
    return "other", key


def sections(rows: list[tuple[str, dict[int, int]]]) -> dict[str, dict]:
    """lease / operating / capital -> {"cost": {line: {col: n}}, "total": {col: n}, "funds": {fund: {col: n}}}.

    Cost lines belong to the total line under them; fund lines to the total line over them.
    """
    out: dict[str, dict] = {}
    pending: dict[str, dict] = {}
    current = None
    for label, values in rows:
        kind, key = classify(label)
        if kind == "head":
            pending, current = {}, None
        elif kind == "cost" and values:
            pending[key] = values
            current = None
        elif kind == "total":
            out[key] = {"cost": pending, "total": values, "funds": {}}
            pending, current = {}, key
        elif kind == "fund" and values and current:
            funds = out[current]["funds"]
            funds[key] = {c: funds.get(key, {}).get(c, 0) + values.get(c, 0) for c in funds.get(key, {}) | values}
        elif key == "program":
            current = None
        elif kind == "other" and values and current and key not in ("", "positions", "mof"):
            out[current]["funds"][key] = values           # a fund name not in the list still counts in the sum
    return out


class Header(NamedTuple):
    program: str | None
    structure: str
    title: str


def header(rows: list[list[Word]]) -> Header | None:
    """The page's program, or None when it is not an operating and capital (P61-A) page."""
    top = [" ".join(w.text for w in r) for r in rows[:14]]
    keys = [letters(t) for t in top]
    head = "".join(keys)
    if "PERFORMANCE" in head or "REQUESTEDAPPROPRIATIONS" in head:
        return None
    if not ("PROGRAMEXPENDITURE" in head or ("APPROPRIATIONS" in head and "PROGRAMID" in head)
            or ("OPERATINGANDCAPITAL" in head and "PROGRAM" in head)):
        return None
    program, structure, title = None, "", ""
    for i, (text, key) in enumerate(zip(top, keys, strict=True)):
        if "PROGRAMEXPENDITURE" in key:
            break
        m = re.search(rf"\b({PREFIXES}) ?([0-9OoIlS]{{3}})\b", text.translate(FOLD))
        if m and program is None and "TITLE" not in key:
            program = m.group(1) + m.group(2).translate(DIGITS)
        if re.search(r"T[IL1]TLE", text):            # before STRUCTURE: a title may say "infrastructure"
            title = re.sub(r"^.*?T[IL1]TLE\W*", "", text).strip()
            if not title and i and not re.search(r"STRUCTURE|PROGRAMID", keys[i - 1]):
                title = top[i - 1].strip()           # tilt put the title a line above its label
        elif "STRUCTURE" in key:
            structure = re.sub(r"\D", "", re.split(r"N[Oo0]\b\.?:?", text, maxsplit=1)[-1])
    return Header(program, structure, title)


def request_rows(rows: list[tuple[str, dict[int, int]]], state: dict) -> None:
    """General fund lines of the Requested Appropriations volume, into ``state["out"]``.

    ``state`` carries the program and section across pages; out[program][section][column] = amount.
    """
    for label, values in rows:
        m = re.search(rf"\b({PREFIXES}) ?(\d{{3}})(?=\d?[A-Z]?\b)", label.translate(FOLD))
        key = letters(label)
        if m:
            state["program"], state["section"] = m.group(1) + m.group(2), None
        elif key.startswith(("DEPARTMENTOF", "OFFICEOF", "UNIVERSITYOF", "STATEWIDE", "TOTALPROGRAM")):
            state["program"] = None                         # a summary, or the end of the program's block
        elif key.startswith("CURRENTLEASE"):
            state["section"] = "lease"
        elif key == "OPERATING":
            state["section"] = "operating"
        elif key.startswith(("CAPITAL", "TOTALCOSTS")):
            state["section"] = "capital"
        elif classify(label) == ("fund", "GF") and state.get("program") and state.get("section") in ("lease", "operating"):
            found = state["out"].setdefault(state["program"], {})
            found.setdefault(state["section"], values)      # the first block under an ID is the program's own
