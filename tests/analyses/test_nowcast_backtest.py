"""``analyses/nowcast_backtest.py``: each rule on hand-built frames, and the committed results (CI has no survey files)."""
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]


def _module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


nb = _module(REPO / "analyses" / "nowcast_backtest.py")
fetch = _module(REPO / "scripts" / "fetch_nowcast_inputs.py")
OUT = REPO / "reports" / "nowcast_backtest"


def _files():
    h = pd.DataFrame({"SERIALNO": ["a", "b", "c"], "area": ["Honolulu", "Hawaii", "Honolulu"], "WGTP": [10, 20, 0],
                      "income": [100_000.0, 20_000.0, np.nan], "FS": [2, 1, 2], "HHT": [1, 4, np.nan]})
    p = pd.DataFrame({"SERIALNO": ["a", "a", "b", "c"], "area": ["Honolulu", "Honolulu", "Hawaii", "Honolulu"],
                      "AGEP": [40, 5, 70, 20], "POVPIP": [300.0, 300.0, 98.0, 50.0], "PWGTP": [10, 10, 20, 5]})
    for c in (*nb.EARNED, *nb.BENEFITS, *nb.FLAT, *nb.OTHER):
        p[c] = 0.0
    p.loc[0, "WAGP"], p.loc[2, "SSP"] = 100_000.0, 20_000.0
    return h, p


def test_no_change_leaves_poverty_ratios_alone():
    cpi, pay = nb.growth_inputs()
    h, p = _files()
    f = nb.income_factors(2023, 2024, "no_change", cpi, pay)
    h2, p2 = nb.move(h, p, f)
    assert p2["POVPIP"].to_numpy() == pytest.approx(p["POVPIP"].to_numpy())
    assert h2["income"][0] / h["income"][0] == pytest.approx(cpi[2024] / cpi[2023])


def test_each_household_grows_by_its_own_income():
    h, p = _files()
    h2, p2 = nb.move(h, p, dict(earned=1.10, benefits=1.05, flat=1.0, other=1.02, line=1.03))
    assert h2["income"][:2].tolist() == pytest.approx([110_000, 21_000])
    assert p2["POVPIP"].tolist() == pytest.approx([300 * 1.10 / 1.03] * 2 + [98 * 1.05 / 1.03, 50 * 1.02 / 1.03])


def test_prior_pay_uses_nothing_from_the_target_year():
    cpi = {2019: 100.0, 2021: 106.0}
    pay = {2018: 100.0, 2019: 103.0, 2021: 999.0}
    f = nb.income_factors(2019, 2021, "prior_pay", cpi, pay)
    assert f["earned"] == pytest.approx(1.03 ** 2)
    assert f["benefits"] == pytest.approx(1.016 * 1.013)


def test_rates_count_only_people_with_a_poverty_status():
    h, p = _files()
    p.loc[3, "POVPIP"] = np.nan
    people = pd.DataFrame({"SERIALNO": "x", "area": np.repeat(nb.AREAS[1:], 2), "AGEP": [5, 70] * 3, "POVPIP": 400.0, "PWGTP": 10})
    homes = pd.DataFrame({"SERIALNO": ["x"], "area": ["Maui and Kauai"], "WGTP": [10], "income": [90_000.0]})
    m = nb.measure(pd.concat([h, homes]), pd.concat([p, people]))
    assert m["State", "poverty_all"] == pytest.approx(20.0)          # 20 of 100; the person with no status is left out
    assert m["Hawaii", "poverty_65up"] == pytest.approx(100 * 20 / 30)


def test_blank_cells_written_as_spaces_load_as_missing(tmp_path):
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        z.writestr("ss14hhi.csv", "SERIALNO,HINCP,wgtp1\n001,     ,5\n002,70000,6\n")
    d = nb._read(tmp_path / "x.zip", {"SERIALNO", "HINCP", "WGTP1"})
    assert d["SERIALNO"].tolist() == ["001", "002"]
    assert np.isnan(d["HINCP"][0]) and d["HINCP"][1] == 70000 and list(d["WGTP1"]) == [5, 6]
    with zipfile.ZipFile(tmp_path / "y.zip", "w") as z:
        z.writestr("y.csv", "SERIALNO,HINCP\n1,n/k\n")
    with pytest.raises(ValueError, match="read as text"):
        nb._read(tmp_path / "y.zip", {"SERIALNO", "HINCP"})


def test_an_area_with_an_unpublished_county_is_left_out(monkeypatch):
    t = pd.DataFrame({1: [5.0, 1.0, 2.0, np.nan]}, index=["0400000US15", "0500000US15003", "0500000US15001", "0500000US15009"])
    monkeypatch.setattr(nb, "table", lambda year, name: t)
    assert set(nb._areas(2025, "b17024")) == {"State", "Honolulu", "Hawaii"}
    t.loc["0500000US15007"] = 3.0
    assert np.isnan(nb._areas(2025, "b17024")["Maui and Kauai"][1])     # a blank cell is not a zero


def test_saipe_line_is_read_from_its_columns(tmp_path):
    line = "15 003 78965 71100 86830 8.1 7.3 8.9 15660 12200 19120 8.2 6.4 10.0 1 1 1 7.9 6.0 9.8 111227 108276 114178"
    (tmp_path / "s.txt").write_text(line + "\n01 003 1 1 1 1 1 1\n")
    rows = {r["metric"]: r["value"] for r in fetch.saipe_rows(tmp_path / "s.txt")}
    assert rows == {"poverty_all": 8.1, "poverty_child": 8.2, "median_income": 111227.0}


def test_committed_results_say_what_the_readme_says():
    s = pd.read_csv(OUT / "summary.csv")
    s = s[(s["area"] == "State") & (s["group"] == "year ahead, 9 tests")].set_index("metric")
    assert s["tests"].eq(9).all()
    assert s.loc["poverty_all", ["no_change", "prior_pay", "same_pay"]].round(2).tolist() == [0.96, 0.99, 1.07]
    assert pd.read_csv(OUT / "matching.csv")["exact"].all()
    d = pd.read_csv(OUT / "against_published.csv").query("area == 'State'")
    miss = d.assign(e=d["error"].abs()).groupby(["method", "metric"])["e"].mean().round(2)
    assert miss["matched", "below_200"] == 0.41 and miss["no_change", "below_200"] == 0.62
    assert miss["matched", "child_below_200"] == 2.12 and miss["no_change", "child_below_200"] == 1.80
    text = (OUT / "README.md").read_text()
    assert "| Poverty | 0.96 | 0.99 | 1.07 | 0.61 |" in text and "| 1.80 | **2.12** |" in text
