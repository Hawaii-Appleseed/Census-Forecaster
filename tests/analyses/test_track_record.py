"""``analyses/track_record.py``: scoring and aggregation on canned inputs, and the committed table."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("track_record", REPO / "analyses" / "track_record.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

CSV = REPO / "reports" / "track_record" / "track_record.csv"


def _row(**kw):
    base = dict(act="A", provision="p", tax_type="t", measure="m", estimate_basis="level", target_period="TY1",
                information_cutoff="c", horizon_years=1, model_estimate=90.0, actual=100.0, actual_source="f",
                last_pre_act_actual=60.0, status="scored", leakage=tr.NONE_LEAK)
    return tr.make_row(**{**base, **kw})


def _table(*rows):
    return pd.DataFrame(list(rows), columns=tr.COLUMNS)


def test_error_and_implied_effects_are_derived():
    r = _row()
    assert r["error_pct"] == pytest.approx(-10.0)
    assert r["implied_effect_model"] == pytest.approx(30.0)
    assert r["implied_effect_actual"] == pytest.approx(40.0)


def test_unscored_rows_carry_no_error_and_scored_rows_need_both_sides():
    assert _row(status="pending_data", actual=None)["error_pct"] is None
    with pytest.raises(ValueError, match="scored row"):
        _row(actual=None)
    with pytest.raises(ValueError, match="unknown columns"):
        _row(modle_estimate=1)


def test_aggregate_gives_n_beside_each_mean_and_ignores_unscored():
    df = _table(_row(), _row(target_period="TY2", model_estimate=130.0),
                _row(target_period="TY3", horizon_years=2, model_estimate=105.0),
                _row(target_period="TY4", status="pending_data", actual=None))
    a = tr.aggregate(df).set_index("horizon_years")
    assert a.loc[1, "n"] == 2 and a.loc[1, "mean_abs_error_pct"] == pytest.approx(20.0)
    assert a.loc[1, "mean_error_pct"] == pytest.approx(10.0)
    assert a.loc[2, "n"] == 1


def test_coverage_counts_only_scored_rows_with_a_range():
    rng = dict(range_kind="scenario range")
    df = _table(_row(model_low=80.0, model_high=110.0, **rng),
                _row(target_period="TY2", model_low=80.0, model_high=95.0, **rng), _row(target_period="TY3"))
    assert tr.coverage(df) == (1, 2)


def test_validate_catches_blank_leakage_and_one_sided_range():
    assert tr.validate(_table(_row())) == []
    assert any("leakage" in p for p in tr.validate(_table(_row(leakage=""))))
    assert any("one-sided" in p for p in tr.validate(_table(_row(model_low=1.0))))
    assert any("duplicate" in p for p in tr.validate(_table(_row(), _row())))


def test_tat_level_is_static_without_a_response_and_falls_with_one():
    static = tr.tat_level(100.0, 0.11 / 0.10, 0.11, 0.10, 0.0)
    assert static == pytest.approx(110.0)
    assert tr.tat_level(100.0, 0.11 / 0.10, 0.11, 0.10, -1.0) == pytest.approx(110.0 * (1 - 0.01 / 1.10))


def test_act163_takeup_is_fitted_under_the_old_law_only():
    model = pd.DataFrame([{"tax_year": y, "eitc20_nonrefundable_$M": 40.0 + y - 2022,
                           "food_prior_$M": 50.0, "cdcc_prior_$M": 10.0, "eitc40_$M": 80.0,
                           "food_act163_$M": 100.0, "cdcc_act163_$M": 30.0} for y in (2022, 2023, 2024)])
    actual = {"eitc": {2022: 20.0, 2023: 999.0}, "food_excise": {2022: 25.0, 2023: 999.0},
              "cdcc": {2022: 5.0, 2023: 999.0}}
    out = tr.act163_estimates(model, actual)
    assert out["factors"] == {"eitc": 0.5, "food_excise": 0.5, "cdcc": 0.5}
    assert out["estimates"][("eitc", 2023)] == 40.0 and out["estimates"][("food_excise", 2024)] == 50.0


def test_committed_table_matches_the_schema():
    df = pd.read_csv(CSV)
    assert tr.validate(df) == []
    scored = df[df.status == "scored"]
    assert len(scored)
    for col in ("information_cutoff", "actual_source", "leakage"):
        assert scored[col].notna().all() and (scored[col].str.strip() != "").all(), col
    for path in scored.actual_source.unique():
        assert (REPO / path).exists(), path


def test_committed_estimates_are_what_the_committed_inputs_build():
    # Estimates only: actuals move when the ledger or monthly series is refreshed, and the table is rebuilt then.
    built = tr.build_table()
    committed = pd.read_csv(CSV)
    keys = ["act", "provision", "target_period"]
    assert built[keys].values.tolist() == committed[keys].values.tolist()
    pd.testing.assert_series_equal(built["model_estimate"].astype(float), committed["model_estimate"].astype(float),
                                   atol=1e-3, rtol=0)
