"""``analyses/wage_forecast.py``: the rules on small frames, and the committed results rebuilt from committed inputs."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]


def _module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


wf = _module(REPO / "analyses" / "wage_forecast.py")
fetch = _module(REPO / "scripts" / "fetch_wage_forecast_inputs.py")


@pytest.fixture(scope="module")
def data():
    return wf.load()


@pytest.fixture(scope="module")
def errors(data):
    return wf.backtest(data)


def _tiny():
    years = [2021, 2022, 2023]
    f = lambda *v: pd.DataFrame([v], index=["15000"], columns=years, dtype=float)   # noqa: E731
    table = {"wages": f(80, 90, 100), "income_ex_gains": f(120, 140, 150), "returns": f(1, 1, 1)}
    return dict(income={"state": table}, payroll=pd.DataFrame([[10., 11., 12., 15.]], index=["15000"], columns=[*years, 2025]),
                prices=pd.Series({2021: 90., 2022: 95., 2023: 100., 2025: 110.}))


def test_wages_follow_payroll_and_the_rest_follows_prices():
    e = {s: wf.estimates(_tiny(), "state", s, 2023, 2025) for s in wf.SERIES}
    assert e["wages"]["payroll"].item() == pytest.approx(125)
    assert e["income_ex_gains"]["payroll_and_prices"].item() == pytest.approx(125 + 50 * 1.1)
    assert e["wages"]["trend"].item() == pytest.approx(100 * 100 / 80)


def test_an_estimate_reads_no_income_after_its_base_year():
    d = _tiny()
    before = wf.estimates(d, "state", "income_ex_gains", 2022, 2023)
    for s in wf.SERIES:
        d["income"]["state"][s][2023] = 1e9
    after = wf.estimates(d, "state", "income_ex_gains", 2022, 2023)
    assert all(before[m].equals(after[m]) for m in before)


def test_every_state_and_hawaii_county_has_payroll(data):
    assert len(data["income"]["state"]["wages"]) == 51
    assert data["payroll"].loc[list(wf.HAWAII)].notna().all().all()


def test_committed_tables_are_what_the_code_makes(data, errors):
    for name, made in (("summary", wf.summarise(errors)), ("coverage", wf.coverage(errors)), ("forecast", wf.forecast(data, errors))):
        pd.testing.assert_frame_equal(pd.read_csv(wf.OUT / f"{name}.csv"), made.reset_index(drop=True), check_dtype=False, atol=1e-3, rtol=1e-6)


def test_payroll_beats_every_simpler_method_on_wages(errors):
    m = wf.summarise(errors).query("areas == 'all' and series == 'wages'").pivot_table(index=["level", "horizon"], columns="method", values="median")
    assert (m["payroll"] < m.drop(columns="payroll").min(axis=1)).all()


def test_scoring_waits_for_the_irs_then_reads_it(data):
    frozen = pd.read_csv(wf.REGISTERED)
    d = dict(data, income={k: {s: t.copy() for s, t in v.items()} for k, v in data["income"].items()})
    for t in d["income"]["state"].values():
        t.drop(columns=[y for y in t if y > 2023], inplace=True)
        t[2024] = t[2023] * 1.05
    for t in d["income"]["county"].values():
        t.drop(columns=[y for y in t if y > 2023], inplace=True)
    s = wf.score(d, frozen)
    assert set(s["area"]) == {"State"} and set(s["tax_year"]) == {2024}
    assert s["held_flat_error_pct"].tolist() == pytest.approx([100 * (1 / 1.05 - 1)] * 2, abs=1e-3)


def test_registering_twice_is_refused(monkeypatch):
    before = wf.REGISTERED.read_bytes()
    with pytest.raises(SystemExit, match="already registered"):
        wf.main(["register"])
    assert wf.REGISTERED.read_bytes() == before


def test_payroll_reader_keeps_all_ownership_rows_and_drops_withheld(tmp_path):
    (tmp_path / "a.csv").write_text("area_fips,own_code,year,annual_avg_emplvl,total_annual_wages\n"
                                    "15000,0,2025,10,500\n15000,5,2025,8,400\n15003,0,2025,0,0\n06037,0,2025,1,9\nC1234,0,2025,1,9\n")
    got = fetch.payroll({2025: tmp_path / "a.csv"}, {"15003"})
    assert got.values.tolist() == [["15000", 2025, 10, 500]]
