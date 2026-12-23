"""The IRS $1M+ income history and what the Act 24 estimate takes from it (analyses/top_income_backtest.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analyses"))

import top_income_backtest as tib  # noqa: E402


@pytest.fixture(scope="module")
def history():
    return tib.load()


def test_history_is_complete(history):
    assert sorted(history.year.unique()) == list(range(2010, 2024))
    assert (history.groupby(["year", "class"]).state.nunique() == 52).all()   # 50 states, DC, US


def test_hawaii_matches_the_printed_tables(history):
    one = history[(history.state == "HAWAII") & (history["class"] == "1m")].set_index("year")
    assert one.returns.loc[[2010, 2012, 2023]].tolist() == [623, 850, 1960]
    assert one.loc[2023, "agi"] / 1e3 == pytest.approx(4917, abs=1)
    assert one.loc[2023, "gains"] / 1e3 == pytest.approx(1446, abs=1)


def test_states_add_to_the_nation(history):
    agi = tib.table(history, "1m", "agi")
    ratio = agi.drop(index=tib.US).sum() / agi.loc[tib.US]
    assert ratio.between(0.97, 1.001).all()   # the rest is filed from outside the states


def test_no_starting_level_forecasts_better_than_the_five_year_mean(history):
    """Why the $1M+ class keeps its five-year window: the rules tie. If one pulls ahead, revisit TOP_CLASS_WINDOW."""
    rmse = tib.backtest(history).groupby("level").error.apply(lambda e: np.sqrt((e**2).mean()))
    assert rmse["mean of 5"] < rmse.min() + 0.02
    assert 0.25 < rmse["mean of 5"] < 0.40


def test_fixed_top_share_income_is_at_least_the_class_floor(history):
    income = tib.top_share_income(history, "HAWAII", "agi")
    assert (income > 5e5).all()
