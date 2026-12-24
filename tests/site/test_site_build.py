"""The committed estimates site must be exactly what its committed data produces.

site/ is deployed as-is by .github/workflows/pages.yml, with no build step,
so a data refresh without a rebuild (or a hand edit of a generated page) would
publish numbers that disagree with the downloadable CSVs. These tests fail
first. Fix by running `python scripts/build_site.py` and committing site/.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_site", REPO / "scripts" / "build_site.py")
build_site = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = build_site   # dataclasses resolve their module through sys.modules
spec.loader.exec_module(build_site)

pytestmark = pytest.mark.smoke


def test_committed_site_matches_a_fresh_build(tmp_path):
    written = build_site.build(out=tmp_path)
    for path in written:
        rel = path.relative_to(tmp_path)
        committed = REPO / "site" / rel
        assert committed.exists(), f"site/{rel} is missing; run scripts/build_site.py"
        assert committed.read_bytes() == path.read_bytes(), (
            f"site/{rel} is stale; run `python scripts/build_site.py` and commit site/")


ESTIMATE_PAGES = sorted((REPO / "site").glob("*/index.html"))


def test_every_estimate_is_on_the_home_page():
    home = (REPO / "site" / "index.html").read_text()
    assert len(ESTIMATE_PAGES) == len(build_site.ESTIMATES)
    for est in build_site.ESTIMATES:
        assert f'href="{est.slug}/"' in home, est.slug


@pytest.mark.parametrize("page", ESTIMATE_PAGES, ids=lambda p: p.parent.name)
def test_endnotes_numbered_in_reading_order(page):
    text = page.read_text()
    first_seen = []
    for n in re.findall(r'href="#en(\d+)"', text):
        if n not in first_seen:
            first_seen.append(n)
    assert first_seen == [str(i) for i in range(1, len(first_seen) + 1)]
    assert len(set(re.findall(r'id="(ref-\d+)"', text))) == len(re.findall(r'id="ref-\d+"', text))


@pytest.mark.parametrize("page", ESTIMATE_PAGES, ids=lambda p: p.parent.name)
def test_downloads_resolve(page):
    hrefs = re.findall(r'href="(\.\./data/[^"]+)"', page.read_text())
    assert hrefs
    for href in hrefs:
        assert (page.parent / href).resolve().exists(), href


def test_revenue_tracker_page_states_what_its_data_says(tmp_path):
    """The tracker page is built from site/data/revenue-tracker/tracker.json alone (no model chain): its headline
    figures are that file's, and it says which months are preliminary and why growth, not levels, is compared."""
    t = json.loads((REPO / "site" / "data" / "revenue-tracker" / "tracker.json").read_text())
    build_site.build(out=tmp_path)
    text = (tmp_path / "revenue-tracker" / "index.html").read_text()
    four = t["taxes"]["four_major"]
    assert f"{four['fytd'] / 1e9:,.2f} billion" in text
    assert f"{abs(four['growth_pct']):.1f} percent" in text
    assert t["as_of_label"] in text and f"fiscal year {t['fiscal_year']}" in text
    for tax in ("General excise and use", "Individual income", "Transient accommodations", "Corporate income"):
        assert tax in text
    assert "GROWTH, NOT LEVELS" in text           # the lead-in is set in caps
    assert "preliminary" in text
    assert 'href="revenue-tracker/"' in (tmp_path / "index.html").read_text()


def test_tax_simulator_scores_act24_as_the_act24_page_does():
    """The simulator's current law is the Act 24 page's: its golden
    act24_vs_act46 case (the model's own answer, which the kernel tests
    reproduce) equals the Act 24 page's published bracket change, static and
    after response, every scenario and year, to the page's two decimals. Both
    score capital gains on the DOTAX-anchored base with the statutory
    alternative tax; a change to either that the other does not follow fails
    here."""
    import gzip
    fis = build_site.read_csv(REPO / "site" / "data" / "act-24" / "fiscal_by_scenario.csv")
    golden = json.loads(gzip.open(REPO / "tests" / "simulator" / "golden.json.gz").read())
    rev = next(c for c in golden["cases"] if c["name"] == "act24_vs_act46")["expected"]["revenue"]
    assert len(rev) == 15
    for r in rev:
        pub = build_site._fiscal(fis, r["scenario"].upper(), r["tax_year"])
        assert round(r["static_$M"], 2) == pub["bracket_delta_static_$M"], r
        assert round(r["behavioral_$M"], 2) == pub["bracket_delta_post_$M"], r


def test_tax_simulator_compares_with_the_capital_gains_page():
    """The simulator page quotes its capital gains method next to the capital
    gains page. build_simulator_population.py takes that page's figures from
    site/data/capital-gains/; they must be the figures committed for it, or
    the comparison is with a stale run."""
    d = REPO / "site" / "data"
    rev = build_site.read_csv(d / "capital-gains" / "revenue_by_year.csv")
    cg = json.loads((d / "tax-simulator" / "cg_page_comparison.json").read_text())["rows"]
    assert {(r["option"], r["tax_year"]) for r in cg} == {(o, y) for o in ("cap9", "ordinary") for y in range(2027, 2032)}
    for r in cg:
        pub = build_site._rev(rev, r["tax_year"], "act24", r["option"])
        assert r["published_static_$M"] == pub["static_M"], r
        assert r["published_behavioral_$M"] == pub["behavioral_M"], r


def test_tax_simulator_states_its_reading_of_the_gains_cap():
    """The page says the alternative tax is computed as the statute defines
    it. For schedules whose rates fall back below the gains rate, the
    statute's income "taxed at a rate below" it is read as the income below
    the first bracket whose rate reaches it (cg_alternative.cap_floor); the
    page must say so."""
    text = (REPO / "site" / "tax-simulator" / "index.html").read_text()
    assert "as the statute defines it" in text
    assert "can be read more than one way" in text
    assert "first bracket whose rate reaches the gains rate" in text


def test_okina_is_the_real_character():
    for page in (REPO / "site").rglob("*.html"):
        text = page.read_text()
        assert "Hawai'i" not in text and "Hawaiʻi" in text, page  # okina-lint:ignore
        assert not re.search(r"Hawai[‘’`]i", text), page  # okina-lint:ignore


def test_every_page_has_a_link_preview_and_a_canonical_url():
    # Shared links showed text only before 2026-12: no og:image, no canonical, no favicon.
    for html_path in [REPO / "site" / "index.html", *ESTIMATE_PAGES]:
        text = html_path.read_text()
        slug = "" if html_path.parent == REPO / "site" else html_path.parent.name
        url = build_site.BASE_URL + (f"{slug}/" if slug else "")
        assert f'<link rel="canonical" href="{url}">' in text, html_path
        img = f"assets/og/{slug or 'index'}.png"
        assert f'<meta property="og:image" content="{build_site.BASE_URL}{img}">' in text, html_path
        assert (REPO / "site" / img).exists(), img
        assert 'rel="icon"' in text, html_path


def test_sitemap_lists_every_estimate():
    sitemap = (REPO / "site" / "sitemap.xml").read_text()
    for html_path in ESTIMATE_PAGES:
        assert f"<loc>{build_site.BASE_URL}{html_path.parent.name}/</loc>" in sitemap, html_path
    assert f"Sitemap: {build_site.BASE_URL}sitemap.xml" in (REPO / "site" / "robots.txt").read_text()


def test_every_image_is_keyed_on_what_draws_it():
    # PNGs differ by platform (FreeType), so they are compared through these keys, not their bytes.
    keys = json.loads((REPO / "site" / "assets" / "images.json").read_text())
    on_disk = {str(f.relative_to(REPO / "site")) for f in (REPO / "site" / "assets").rglob("*.png")
               if f.parent.name == "og" or f.name in ("favicon-32.png", "apple-touch-icon.png")}
    assert on_disk == set(keys)


def test_the_latest_act24_revision_note_matches_the_published_estimate():
    """A run that moves the estimate needs its own note."""
    rows = build_site.read_csv(REPO / "site" / "data" / "act-24" / "fiscal_by_scenario.csv")
    tot = {s: round(sum(r["total_impact_$M"] for r in rows if r["scenario"] == s), 1) for s in ("LOW", "MID", "HIGH")}
    note = build_site.ACT24_REVISION_3
    assert (tot["MID"], (tot["LOW"], tot["HIGH"])) == (note["after"], note["range_after"])


def test_the_state_estimate_leads_the_act24_page_and_comes_from_the_models_file():
    from tax_modeler.scenarios.dotax_basis import ESTIMATE, dotax_estimate
    state = build_site.act24_state()
    assert ESTIMATE.samefile(build_site.ACT24_STATE_CSV)
    five = sum(state["total_M"].values())
    assert abs(dotax_estimate().sum().sum() - five) < 0.05
    html = (REPO / "site" / "act-24" / "index.html").read_text(encoding="utf-8")
    first = html.index("ha-est__stat-num")
    assert html[first:].startswith(f'ha-est__stat-num">${five / 1000:,.2f} billion')
    assert state["letter_url"] in html and state["date"] in html
    assert 'href="#two-estimates"' in html and 'id="two-estimates"' in html


def test_a_new_state_estimate_needs_its_source_updated_too(tmp_path, monkeypatch):
    csv_copy = tmp_path / "dotax_act24_estimate.csv"
    head, *lines = build_site.ACT24_STATE_CSV.read_text(encoding="utf-8").splitlines()
    csv_copy.write_text("\n".join([head, *lines, "another_line,10,0,0,0,0"]) + "\n", encoding="utf-8")
    monkeypatch.setattr(build_site, "ACT24_STATE_CSV", csv_copy)
    with pytest.raises(ValueError, match="update both"):
        build_site.act24_state()


def test_act24_revision_note_adds_up_and_is_linked_from_the_headline():
    rv = build_site.ACT24_REVISION
    assert round(rv["before"] + sum(v for _, v in rv["parts"]), 1) == rv["after"]
    html = (REPO / "site" / "act-24" / "index.html").read_text(encoding="utf-8")
    later = build_site.ACT24_REVISION_2         # each revision starts where the one before it ended
    assert (later["before"], later["range_before"]) == (rv["after"], rv["range_after"])
    latest = build_site.ACT24_REVISION_3
    assert (latest["before"], latest["range_before"]) == (later["after"], later["range_after"])
    assert 'href="#why-changed"' in html and 'id="why-changed"' in html
    note = html[html.index('id="why-changed"'):]        # not the header, whose run date can be the same day
    assert latest["date"].upper() in note[:note.index("</section>")]        # the lead-in is set in capitals
