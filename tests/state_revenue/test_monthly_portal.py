"""The DOTAX portal parser and its guards, on a saved response (no network)."""
from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

import pytest
from state_revenue import tracker
from state_revenue.scripts import refresh_monthly_portal as rmp

FIXTURE = Path(__file__).parent / "fixtures" / "portal_batchedDataV2_collections.txt"
NAMES = list(rmp.TAX_NAMES)


def fixture_text() -> str:
    return FIXTURE.read_text()


def synthetic_response(rows: list[tuple[str, str, float | None]]) -> str:
    """A batchedDataV2 body for (date, tax, amount) rows; a None amount is
    sent the way the portal does, as a nullIndex entry with no packed value."""
    nulls = [i for i, r in enumerate(rows) if r[2] is None]
    cols = [
        {"nullIndex": [], "dateColumn": {"values": [r[0] for r in rows]}},
        {"nullIndex": [], "stringColumn": {"values": [r[1] for r in rows]}},
        {"nullIndex": nulls, "doubleColumn": {"values": [r[2] for r in rows if r[2] is not None]}},
    ]
    payload = {"dataResponse": [{"dataSubset": [{"dataset": {"tableDataset": {"column": cols}}}]}]}
    return ")]}'\n" + json.dumps(payload)


def rows_for(months: list[str], skip: set[tuple[str, str]] = frozenset()):
    return [(f"{m}-01", n, 1000.0 + i) for m in months for i, n in enumerate(NAMES) if (m, n) not in skip]


def test_fixture_parses_to_four_taxes_and_sixteen_months():
    rows = rmp.find_collections_rows(fixture_text())
    assert len(rows) == 64
    months = rmp.build_months(rows)
    assert list(months) == tracker.month_range("2025-07", "2026-10")
    assert set(months["2026-10"]) == set(rmp.TAX_NAMES.values())
    # the values quoted when the response was captured
    assert months["2026-10"]["general_excise"] == pytest.approx(412_816_802)
    assert months["2026-10"]["transient_accommodations"] == pytest.approx(60_240_990)


def test_the_fixture_agrees_with_the_bundle_on_the_months_both_hold():
    months = rmp.build_months(rmp.find_collections_rows(fixture_text()))
    bundle, last = tracker.bundle_monthly()
    assert last == "2025-12"
    rmp.check_against_bundle(months, bundle)   # does not raise
    assert len(set(months) & set(bundle)) == 6


def test_null_index_positions_are_restored_not_shifted():
    cols = {"nullIndex": [1, 3], "doubleColumn": {"values": [10.0, 30.0, 50.0]}}
    kind, values = rmp.column_values(cols, 5)
    assert kind == "doubleColumn" and values == [10.0, None, 30.0, None, 50.0]
    with pytest.raises(rmp.PortalError):
        rmp.column_values({"nullIndex": [1], "doubleColumn": {"values": [1.0, 2.0, 3.0]}}, 5)


def test_a_null_amount_is_refused_not_dropped():
    rows = rows_for(["2025-07", "2025-08"])
    rows[2] = (rows[2][0], rows[2][1], None)
    parsed = rmp.find_collections_rows(synthetic_response(rows))
    assert parsed[2][2] is None and parsed[3][2] == rows[3][2]     # the next row kept its own value
    with pytest.raises(rmp.PortalError, match="not an amount"):
        rmp.build_months(parsed)


def test_unexpected_tax_names_are_refused():
    rows = [(d, "Mystery Tax" if n == NAMES[0] else n, v) for d, n, v in rows_for(["2025-07", "2025-08"])]
    with pytest.raises(rmp.PortalError, match="tax names"):
        rmp.build_months(rmp.find_collections_rows(synthetic_response(rows)))


def test_a_month_gap_is_refused():
    rows = rows_for(["2025-07", "2025-09"])
    with pytest.raises(rmp.PortalError, match="consecutive"):
        rmp.build_months(rmp.find_collections_rows(synthetic_response(rows)))


def test_a_month_missing_one_tax_is_refused():
    rows = rows_for(["2025-07", "2025-08"], skip={("2025-08", NAMES[1])})
    with pytest.raises(rmp.PortalError, match="missing a tax"):
        rmp.build_months(rmp.find_collections_rows(synthetic_response(rows)))


def test_a_repeated_row_is_refused():
    rows = rows_for(["2025-07"])
    with pytest.raises(rmp.PortalError, match="twice"):
        rmp.build_months(rows + rows[:1])


def test_only_net_corporate_income_may_be_negative():
    rows = rows_for(["2025-07"])
    corp = next(i for i, r in enumerate(rows) if r[1] == "Corporate Income")
    rows[corp] = (rows[corp][0], rows[corp][1], -5.0)
    assert rmp.build_months(rows)["2025-07"]["corporate_income"] == -5.0
    ge = next(i for i, r in enumerate(rows) if r[1] == "General Excise & Use")
    rows[ge] = (rows[ge][0], rows[ge][1], -5.0)
    with pytest.raises(rmp.PortalError, match="positive"):
        rmp.build_months(rows)


def test_a_response_with_no_collections_table_is_refused():
    with pytest.raises(rmp.PortalError):
        rmp.find_collections_rows(")]}'\n" + json.dumps({"dataResponse": []}))
    with pytest.raises(rmp.PortalError):
        rmp.find_collections_rows("<html>sign in</html>")


def test_bundle_disagreement_is_refused():
    months = rmp.build_months(rmp.find_collections_rows(fixture_text()))
    bundle, _ = tracker.bundle_monthly()
    bad = copy.deepcopy(months)
    bad["2025-10"]["general_excise"] *= 1.002          # 0.2%, outside the 0.1% tolerance
    with pytest.raises(rmp.PortalError, match="outside"):
        rmp.check_against_bundle(bad, bundle)
    near = copy.deepcopy(months)
    near["2025-10"]["general_excise"] *= 1.0005
    rmp.check_against_bundle(near, bundle)
    with pytest.raises(rmp.PortalError, match="overlap"):
        rmp.check_against_bundle({m: v for m, v in months.items() if m > "2025-12"}, bundle)


def test_payload_flags_months_after_the_bundle_as_preliminary():
    months = rmp.build_months(rmp.find_collections_rows(fixture_text()))
    payload = rmp.build_payload(months, "2025-12", date(2026, 12, 4))
    flags = {m: v["preliminary"] for m, v in payload["months"].items()}
    assert flags["2025-12"] is False and flags["2026-01"] is True and flags["2026-10"] is True
    assert sum(flags.values()) == 10


def test_a_shorter_series_is_refused():
    old = {"months": {"2025-07": {}, "2025-08": {}, "2025-09": {}}}
    with pytest.raises(rmp.PortalError, match="lost"):
        rmp.check_not_shorter(old, {"2025-07": {}, "2025-08": {}})


def run_main(monkeypatch, tmp_path, text: str, *, old: dict | None = None, args=()):
    out = tmp_path / "monthly_portal.json"
    if old is not None:
        out.write_text(json.dumps(old))
    monkeypatch.setattr(rmp, "OUT_PATH", out)
    monkeypatch.setattr(rmp, "REQUEST_PATH", tmp_path / "request.json")
    monkeypatch.setattr(rmp, "fetch", lambda: (text, None))
    return rmp.main(list(args)), out


def test_main_writes_the_file_from_the_fixture(monkeypatch, tmp_path):
    rc, out = run_main(monkeypatch, tmp_path, fixture_text())
    assert rc == 0
    data = json.loads(out.read_text())
    assert min(data["months"]) == "2025-07" and max(data["months"]) == "2026-10"
    assert data["bundle_last_complete_month"] == "2025-12"


def test_main_refuses_bad_data_and_keeps_the_old_file(monkeypatch, tmp_path, capsys):
    bad = fixture_text().replace("Individual Income", "Personal Income")
    rc, out = run_main(monkeypatch, tmp_path, bad, old={"months": {"keep": 1}})
    assert rc == 1
    assert json.loads(out.read_text()) == {"months": {"keep": 1}}
    assert "refusing to write" in capsys.readouterr().err


def test_main_if_new_leaves_an_unchanged_file_alone(monkeypatch, tmp_path):
    _, out = run_main(monkeypatch, tmp_path, fixture_text())
    first = json.loads(out.read_text())
    first["fetch_date"] = "2000-01-01"
    out.write_text(json.dumps(first))
    rc, out = run_main(monkeypatch, tmp_path, fixture_text(), args=["--if-new"])
    assert rc == 0 and json.loads(out.read_text())["fetch_date"] == "2000-01-01"


def test_the_committed_portal_file_is_the_shape_the_tracker_reads():
    data = tracker.load_portal()
    months = rmp.build_months([(f"{m}-01", n, v[k]) for m, v in data["months"].items()
                               for n, k in rmp.TAX_NAMES.items()])
    bundle, last = tracker.bundle_monthly()
    rmp.check_against_bundle(months, bundle)
    assert data["bundle_last_complete_month"] == last
    assert all(v["preliminary"] == (m > last) for m, v in data["months"].items())
