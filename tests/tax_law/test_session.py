"""Following a session, offline: made-up folder pages, drafts and status feeds."""
from __future__ import annotations

import pytest

from tax_law import session as S
from tax_law.cli import main

HOUSE = "https://data.capitol.hawaii.gov/sessions/session2027/"


def _folder(folder: str, files: dict[str, str]) -> str:
    rows = "<br>".join(f' {when}        8000 <A HREF="/sessions/session2027/{folder}/{n}">{n}</A>' for n, when in files.items())
    return f"<html><pre>{rows}</pre></html>"


def _bill(*sections: str) -> str:
    return "<p>BE IT ENACTED:</p>" + "".join(f"<p>SECTION {i}. {s}</p>" for i, s in enumerate(sections, 1))


FINDS = "The legislature finds that section 235-55.75, Hawaii Revised Statutes, helps working families."
EITC = 'Section 235-55.75, Hawaii Revised Statutes, is amended by amending subsection (a) to read as follows: "(a) see section 245-3"'
CREDIT = 'Chapter 235, Hawaii Revised Statutes, is amended by adding a new section to read as follows: "§235- Credit."'
CIGARETTES = 'Section 245&#8209;3, Hawaii Revised Statutes, is amended by amending subsection (a) to read as follows: "(a) x"'


class Capitol:
    """The server: pages by address, and what was asked for."""

    def __init__(self):
        self.drafts = {"HB1_.HTM": ("1/20/2027  9:00 AM", _bill(FINDS, EITC)), "HB2_.HTM": ("1/20/2027  9:00 AM", _bill(FINDS)),
                       "SB3_.HTM": ("1/20/2027  9:00 AM", _bill(CREDIT)), "SB4_.HTM": ("1/20/2027  9:00 AM", _bill(CIGARETTES)),
                       "SB4_HD1_.HTM": ("4/1/2027  9:00 AM", _bill(CIGARETTES)), "SB4_HD1_PROPOSED_.HTM": ("3/1/2027  9:00 AM", "")}
        self.feeds = {b: ("1/21/2027  9:00 AM", f"<title>{b}</title><title>1/21/27 {b}: Referred to FIN.</title>")
                      for b in ("HB1", "HB2", "SB3", "SB4")}
        self.asked: list[str] = []

    def __call__(self, url: str) -> bytes:
        name = url.removeprefix(HOUSE)
        self.asked.append(name)
        if name == "bills/":
            return _folder("bills", {n: t for n, (t, _) in self.drafts.items()}).encode()
        if name == "rss/":
            return _folder("rss", {f"{b}.xml": t for b, (t, _) in self.feeds.items()}).encode()
        folder, _, file = name.partition("/")
        return (self.drafts[file][1] if folder == "bills" else self.feeds[file.removesuffix(".xml")][1]).encode()


@pytest.fixture
def capitol(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "STATE", tmp_path / "state")
    monkeypatch.setattr(S, "LRT_CACHE", tmp_path / "no-cache")
    return Capitol()


def test_only_what_a_draft_amends_counts():
    def read(*sections):
        return S.amended(S.instructions(S.plain(_bill(*sections))))

    ids, adds = read(FINDS, EITC, CREDIT)
    assert set(ids) == {"credits.eitc.percent", "credits.eitc.refundable"} and adds == ["235"]
    assert read(FINDS) == ([], [])
    # Act 188 of 2026: a section added elsewhere that mentions the film credit
    assert read('Chapter 201, Hawaii Revised Statutes, is amended by adding a new section to read: "see section 235-17"') == ([], [])
    # Act 24 of 2026, section 7: an act that amends an act
    assert read('Act 261, Session Laws of Hawaii 2019, as amended by Act 139, Session Laws of Hawaii 2024, is amended by amending '
                'section 5 to read as follows: "Section 235-110.91, Hawaii Revised Statutes, is repealed."') == (["credits.research"], [])


def test_a_run_reads_the_drafts_then_only_what_changed(capitol):
    s = S.Session.read(2027)
    s.update(capitol)
    assert set(s.latest()) == {"HB1", "SB3", "SB4"} and s.unread == 0
    assert "rss/HB2.xml" not in capitol.asked and not any("PROPOSED" in a for a in capitol.asked)
    capitol.asked.clear()
    s = S.Session.read(2027)
    s.update(capitol)
    assert capitol.asked == ["bills/", "rss/"]
    capitol.drafts["HB1_.HTM"] = ("2/2/2027  9:00 AM", _bill(FINDS))              # posted again without the change
    s.update(capitol)
    assert "bills/HB1_.HTM" in capitol.asked and "HB1" not in s.latest()


def test_a_limit_leaves_the_rest_for_next_time(capitol):
    s = S.Session.read(2027)
    s.update(capitol, limit=2)
    assert s.unread and "not read yet" in S.report(s)
    s.update(capitol)
    assert s.unread == 0 and len(s.latest()) == 3


def test_an_act_is_unsettled_until_a_record_or_a_review(capitol, monkeypatch, capsys):
    capitol.feeds["SB4"] = ("6/1/2027  9:00 AM", "<title>6/1/27 SB4: Act 031, on 06/01/2027 (Gov. Msg. No. 1).</title>"
                                                  "<title>1/21/27 SB4: Referred.</title>")
    s = S.Session.read(2027)
    s.update(capitol)
    assert s.bills["SB4"]["act"] == 31 and S.unsettled(s) == ["SB4"]
    assert "Became law, no record yet (1)\n\n- SB4 HD1, Act 31: Tax per cigarette" in S.report(s)
    assert main(["session", "2027", "--offline", "--unsettled"]) == 0
    assert capsys.readouterr().out == "SB4, Act 31\n"
    monkeypatch.setattr(S, "reviewed", lambda year: {31: "enforcement only"})
    assert S.unsettled(s) == [] and "Became law, settled (1)" in S.report(s)


def test_a_page_that_is_not_a_folder_is_an_error():
    with pytest.raises(S.SessionError):
        S.Session(2027, {}, {}).update(lambda url: b"<html>Access denied</html>")


def test_acts_the_records_cite():
    assert {20, 24, 35, 182, 185, 205} <= S.on_record(2026)


# --- the review sheet -------------------------------------------------------------------------------

def test_the_review_sheet_shows_the_law_in_force(tmp_path):
    from tax_law import load, review

    assert main(["review", "-o", str(tmp_path / "s.html")]) == 0
    page = (tmp_path / "s.html").read_text()
    shown = review.in_force()
    assert page.count('type="checkbox"') == len(shown)
    assert {r.id for r, _, _ in shown} == {r.id for r in load().records}
    hotel = [(r.value, a, b) for r, a, b in shown if r.id == "transient_accommodations.rate"]
    assert hotel == [(10.25, 2018, 2025), (11, 2026, 2030), (10, 2031, None)]          # 9.25% never applies again
