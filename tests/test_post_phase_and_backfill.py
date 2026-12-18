"""Offline tests for post-phase guard, intraday cutoff, backfill, trade replay, and NSE fallback."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import run_s4
import s4.data as s4_data
from s4.ledger import append_trades, load_nav_history, load_state, save_next_orders, save_state, upsert_nav_row
from s4.strategy import latest_completed_trading_day, parse_holidays

IST = ZoneInfo("Asia/Kolkata")


def _load_cfg() -> dict:
    return json.loads(Path("config.json").read_text(encoding="utf-8"))


def _setup_workspace(
    tmp_path: Path,
    holdings: list[dict] | None = None,
    cash: float = 43777.90783530487,
    start_date: str = "2026-12-11",
    nifty_start: float = 25921.80,
    last_post_date: str = "2026-12-15",
    nav_rows: list[dict] | None = None,
    trades: list[dict] | None = None,
) -> Path:
    shutil.copy("config.json", tmp_path / "config.json")
    shutil.copy("nse_universe.csv", tmp_path / "nse_universe.csv")
    data_dir = tmp_path / "data"

    if holdings is None:
        holdings = [
            {"sleeve": "momentum", "symbol": "CUPID", "qty": 27, "entry_date": start_date, "avg_cost": 466.45},
            {"sleeve": "momentum", "symbol": "WELCORP", "qty": 5, "entry_date": start_date, "avg_cost": 2208.52},
            {"sleeve": "momentum", "symbol": "ACUTAAS", "qty": 3, "entry_date": start_date, "avg_cost": 4261.42},
            {"sleeve": "gold", "symbol": "GOLDBEES", "qty": 382, "entry_date": start_date, "avg_cost": 104.65},
        ]

    state = {
        "mode": "PAPER",
        "start_date": start_date,
        "start_capital": 200000.0,
        "nifty_start": nifty_start,
        "cash": cash,
        "holdings": holdings,
        "pending_div_trades": [],
        "processed_div_events": [],
        "last_rebalance_month": "2026-12",
        "last_prices": {"CUPID": 430.4, "WELCORP": 2231.7, "ACUTAAS": 4199.0, "GOLDBEES": 103.09},
        "last_updated_ist": "2026-12-15 16:30:00 IST",
        "last_post_date": last_post_date,
        "last_pre_date": "2026-12-15",
    }
    save_state(data_dir, state)

    if trades is None:
        # Match initial capital - cash across initial holdings
        trades = [
            {
                "date": start_date,
                "sleeve": "momentum",
                "side": "BUY",
                "symbol": "CUPID",
                "qty": 27,
                "price": 465.9,
                "gross_val": 12579.3,
                "charges": 14.92,
                "dp_charge": 0.0,
                "net_val": 12594.22,
                "reason": "Initial buy",
            },
            {
                "date": start_date,
                "sleeve": "momentum",
                "side": "BUY",
                "symbol": "WELCORP",
                "qty": 5,
                "price": 2205.9,
                "gross_val": 11029.5,
                "charges": 13.08,
                "dp_charge": 0.0,
                "net_val": 11042.58,
                "reason": "Initial buy",
            },
            {
                "date": start_date,
                "sleeve": "momentum",
                "side": "BUY",
                "symbol": "ACUTAAS",
                "qty": 3,
                "price": 4256.38,
                "gross_val": 12769.14,
                "charges": 15.15,
                "dp_charge": 0.0,
                "net_val": 12784.29,
                "reason": "Initial buy",
            },
            {
                "date": start_date,
                "sleeve": "gold",
                "side": "BUY",
                "symbol": "GOLDBEES",
                "qty": 382,
                "price": 104.53,
                "gross_val": 39930.46,
                "charges": 47.36,
                "dp_charge": 0.0,
                "net_val": 39977.82,
                "reason": "Initial buy",
            },
        ]
        # Adjust cash in state to exactly match trades if default cash was used
        total_spent = sum(t["net_val"] for t in trades)
        state["cash"] = round(200000.0 - total_spent, 6)
        save_state(data_dir, state)

    append_trades(data_dir, trades)

    if nav_rows is None:
        nav_rows = [
            {
                "date": "2026-12-11",
                "nav": 199581.2,
                "cash": state["cash"],
                "momentum_val": 115933.95,
                "gold_val": 39869.34,
                "div_val": 0.0,
                "nifty_norm": 200000.0,
            },
            {
                "date": "2026-12-14",
                "nav": 198507.78,
                "cash": state["cash"],
                "momentum_val": 115318.93,
                "gold_val": 39410.94,
                "div_val": 0.0,
                "nifty_norm": 200074.83,
            },
            {
                "date": "2026-12-15",
                "nav": 198107.31,
                "cash": state["cash"],
                "momentum_val": 114830.6,
                "gold_val": 39498.8,
                "div_val": 0.0,
                "nifty_norm": 200447.5,
            },
        ]

    for r in nav_rows:
        upsert_nav_row(data_dir, r)

    save_next_orders(
        data_dir,
        {
            "generated_at_ist": "2026-12-15 08:45:00 IST",
            "for_date": "2026-12-15",
            "orders": [],
            "notes": "No orders",
        },
    )
    return tmp_path


def _make_market(
    date_prices: dict[str, dict[str, float]],
    gold_prices: dict[str, float],
    nifty_prices: dict[str, float],
) -> dict:
    all_dates = sorted(set(date_prices.keys()) | set(gold_prices.keys()) | set(nifty_prices.keys()))
    idx = pd.to_datetime(all_dates)
    syms = sorted({s for row in date_prices.values() for s in row.keys()})
    close_df = pd.DataFrame(
        {s: [date_prices.get(d, {}).get(s, np.nan) for d in all_dates] for s in syms},
        index=idx,
        dtype="float64",
    )
    vol_df = pd.DataFrame(
        {s: [100000.0 for _ in all_dates] for s in syms},
        index=idx,
        dtype="float64",
    )
    gold_ser = pd.Series([gold_prices.get(d, np.nan) for d in all_dates], index=idx, dtype="float64")
    nifty_ser = pd.Series([nifty_prices.get(d, np.nan) for d in all_dates], index=idx, dtype="float64")
    return {
        "close": close_df,
        "volume": vol_df,
        "gold_close": gold_ser,
        "nifty_close": nifty_ser,
        "latest_date": idx[-1].date() if len(idx) else None,
    }


def test_latest_completed_trading_day_cutoff_weekends_and_holidays():
    cfg = _load_cfg()
    holidays = parse_holidays(cfg)

    # Trading day before 15:45 IST -> previous trading day
    assert latest_completed_trading_day(datetime(2026, 12, 16, 10, 24, tzinfo=IST), holidays) == date(2026, 12, 15)
    assert latest_completed_trading_day(datetime(2026, 12, 16, 15, 44, tzinfo=IST), holidays) == date(2026, 12, 15)
    # Exactly 15:45 IST or later -> same trading day
    assert latest_completed_trading_day(datetime(2026, 12, 16, 15, 45, tzinfo=IST), holidays) == date(2026, 12, 16)
    assert latest_completed_trading_day(datetime(2026, 12, 17, 1, 36, tzinfo=IST), holidays) == date(2026, 12, 16)
    # Weekend -> Friday
    assert latest_completed_trading_day(datetime(2026, 12, 19, 18, 0, tzinfo=IST), holidays) == date(2026, 12, 18)
    assert latest_completed_trading_day(datetime(2026, 12, 20, 18, 0, tzinfo=IST), holidays) == date(2026, 12, 18)
    # Monday before close -> Friday
    assert latest_completed_trading_day(datetime(2026, 12, 14, 9, 0, tzinfo=IST), holidays) == date(2026, 12, 11)
    # Holiday (2026-12-25 is Friday) -> Thursday 2026-12-24 even after 16:00
    assert latest_completed_trading_day(datetime(2026, 12, 25, 16, 30, tzinfo=IST), holidays) == date(2026, 12, 24)


def test_delayed_post_cron_0136_writes_previous_trading_day(tmp_path, monkeypatch):
    ws = _setup_workspace(tmp_path, last_post_date="2026-12-15")
    market = _make_market(
        date_prices={
            "2026-12-15": {"CUPID": 430.0, "WELCORP": 2230.0, "ACUTAAS": 4200.0},
            "2026-12-16": {"CUPID": 440.0, "WELCORP": 2250.0, "ACUTAAS": 4250.0},
            "2026-12-17": {"CUPID": 450.0, "WELCORP": 2260.0, "ACUTAAS": 4300.0},
        },
        gold_prices={"2026-12-15": 103.0, "2026-12-16": 104.0, "2026-12-17": 105.0},
        nifty_prices={"2026-12-15": 26000.0, "2026-12-16": 26100.0, "2026-12-17": 26200.0},
    )
    fetch_calls = []

    def fake_fetch(*args, **kwargs):
        fetch_calls.append(kwargs.get("as_of_date"))
        return market

    monkeypatch.setattr(run_s4, "fetch_prices", fake_fetch)

    # Dec 16's post cron delayed to Dec 17 01:36 IST -> writes Dec 16, sets last_post_date = 2026-12-16
    rc = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 17, 1, 36, tzinfo=IST),
    )
    assert rc == 0
    nav_df = load_nav_history(ws / "data")
    assert list(nav_df["date"]) == ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]
    assert load_state(ws / "data")["last_post_date"] == "2026-12-16"
    assert len(fetch_calls) == 1

    # Backup delayed cron at Dec 17 01:52 IST -> skips because Dec 16 is already recorded
    rc2 = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 17, 1, 52, tzinfo=IST),
    )
    assert rc2 == 0
    assert len(fetch_calls) == 1

    # Dec 17 evening post at 16:30 IST -> NOT skipped, writes Dec 17
    rc3 = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 17, 16, 30, tzinfo=IST),
    )
    assert rc3 == 0
    assert len(fetch_calls) == 2
    nav_df2 = load_nav_history(ws / "data")
    assert list(nav_df2["date"]) == ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"]
    assert load_state(ws / "data")["last_post_date"] == "2026-12-17"


def test_delayed_post_cron_1024_does_not_mark_new_day_done_and_evening_runs(tmp_path, monkeypatch):
    # Nav stops at Dec 14; Dec 15 post cron delayed to Dec 16 10:24 IST (during market hours)
    ws = _setup_workspace(
        tmp_path,
        last_post_date="2026-12-14",
        nav_rows=[
            {
                "date": "2026-12-11",
                "nav": 199581.2,
                "cash": 123601.09,
                "momentum_val": 36110.77,
                "gold_val": 39869.34,
                "div_val": 0.0,
                "nifty_norm": 200000.0,
            },
            {
                "date": "2026-12-14",
                "nav": 198507.78,
                "cash": 123601.09,
                "momentum_val": 35495.75,
                "gold_val": 39410.94,
                "div_val": 0.0,
                "nifty_norm": 200074.83,
            },
        ],
    )
    # Mock Yahoo even includes a partial intraday bar for Dec 16 — must be ignored at 10:24 IST
    market_morning = _make_market(
        date_prices={
            "2026-12-15": {"CUPID": 430.0, "WELCORP": 2230.0, "ACUTAAS": 4200.0},
            "2026-12-16": {"CUPID": 999.0, "WELCORP": 9999.0, "ACUTAAS": 9999.0},
        },
        gold_prices={"2026-12-15": 103.0, "2026-12-16": 200.0},
        nifty_prices={"2026-12-15": 26000.0, "2026-12-16": 27000.0},
    )
    monkeypatch.setattr(run_s4, "fetch_prices", lambda *a, **kw: market_morning)

    rc = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 16, 10, 24, tzinfo=IST),
    )
    assert rc == 0
    nav_df = load_nav_history(ws / "data")
    assert list(nav_df["date"]) == ["2026-12-11", "2026-12-14", "2026-12-15"]
    # Must NOT mark 2026-12-16 as done!
    assert load_state(ws / "data")["last_post_date"] == "2026-12-15"

    # Evening post on Dec 16 at 16:30 IST with --skip-if-done-today MUST run and write Dec 16
    market_evening = _make_market(
        date_prices={
            "2026-12-15": {"CUPID": 430.0, "WELCORP": 2230.0, "ACUTAAS": 4200.0},
            "2026-12-16": {"CUPID": 445.0, "WELCORP": 2245.0, "ACUTAAS": 4240.0},
        },
        gold_prices={"2026-12-15": 103.0, "2026-12-16": 104.5},
        nifty_prices={"2026-12-15": 26000.0, "2026-12-16": 26150.0},
    )
    monkeypatch.setattr(run_s4, "fetch_prices", lambda *a, **kw: market_evening)

    rc2 = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 16, 16, 30, tzinfo=IST),
    )
    assert rc2 == 0
    nav_df2 = load_nav_history(ws / "data")
    assert list(nav_df2["date"]) == ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]
    assert load_state(ws / "data")["last_post_date"] == "2026-12-16"


def test_evening_post_skipped_only_when_latest_completed_recorded(tmp_path, monkeypatch):
    # Bug repro: state.json has bogus last_post_date="2026-12-17", but nav_history stops at Dec 15
    ws = _setup_workspace(tmp_path, last_post_date="2026-12-17")
    market = _make_market(
        date_prices={
            "2026-12-16": {"CUPID": 440.0, "WELCORP": 2250.0, "ACUTAAS": 4250.0},
            "2026-12-17": {"CUPID": 450.0, "WELCORP": 2260.0, "ACUTAAS": 4300.0},
        },
        gold_prices={"2026-12-16": 104.0, "2026-12-17": 105.0},
        nifty_prices={"2026-12-16": 26100.0, "2026-12-17": 26200.0},
    )
    calls = 0

    def fake_fetch(*a, **kw):
        nonlocal calls
        calls += 1
        return market

    monkeypatch.setattr(run_s4, "fetch_prices", fake_fetch)

    # Even with --skip-if-done-today and last_post_date == 2026-12-17, it must NOT skip
    rc = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 17, 16, 30, tzinfo=IST),
    )
    assert rc == 0
    assert calls == 1
    assert list(load_nav_history(ws / "data")["date"]) == [
        "2026-12-11",
        "2026-12-14",
        "2026-12-15",
        "2026-12-16",
        "2026-12-17",
    ]

    # Now that Dec 17 and all prior days are recorded, backup run at 16:53 IST IS skipped
    rc2 = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 17, 16, 53, tzinfo=IST),
    )
    assert rc2 == 0
    assert calls == 1

    # Manual run without --skip-if-done-today still runs (rebuilds dashboard) and keeps existing rows
    rc3 = run_s4.main(
        ["--phase", "post"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 17, 17, 0, tzinfo=IST),
    )
    assert rc3 == 0
    assert (ws / "docs" / "index.html").exists()


def test_backfill_multiple_days_preserves_existing_replays_trades_and_ignores_intraday(tmp_path, monkeypatch):
    # Initial portfolio on Dec 11: 27 CUPID + 382 GOLDBEES
    # Rebalance on Dec 17 pre-market: SELL 27 CUPID, BUY 10 SYRMA
    trades = [
        {
            "date": "2026-12-11",
            "sleeve": "momentum",
            "side": "BUY",
            "symbol": "CUPID",
            "qty": 27,
            "price": 465.0,
            "gross_val": 12555.0,
            "charges": 15.0,
            "dp_charge": 0.0,
            "net_val": 12570.0,
            "reason": "Init CUPID",
        },
        {
            "date": "2026-12-11",
            "sleeve": "gold",
            "side": "BUY",
            "symbol": "GOLDBEES",
            "qty": 382,
            "price": 104.0,
            "gross_val": 39728.0,
            "charges": 47.0,
            "dp_charge": 0.0,
            "net_val": 39775.0,
            "reason": "Init GOLDBEES",
        },
        {
            "date": "2026-12-17",
            "sleeve": "momentum",
            "side": "SELL",
            "symbol": "CUPID",
            "qty": 27,
            "price": 450.0,
            "gross_val": 12150.0,
            "charges": 14.0,
            "dp_charge": 15.93,
            "net_val": 12120.07,
            "reason": "Exit CUPID",
        },
        {
            "date": "2026-12-17",
            "sleeve": "momentum",
            "side": "BUY",
            "symbol": "SYRMA",
            "qty": 10,
            "price": 1700.0,
            "gross_val": 17000.0,
            "charges": 20.0,
            "dp_charge": 0.0,
            "net_val": 17020.0,
            "reason": "Buy SYRMA",
        },
    ]
    cash_dec11 = 200000.0 - 12570.0 - 39775.0  # 147655.0
    cash_dec17 = cash_dec11 + 12120.07 - 17020.0  # 142755.07

    existing_rows = [
        {
            "date": "2026-12-11",
            "nav": 199581.2,
            "cash": cash_dec11,
            "momentum_val": 12000.0,
            "gold_val": 39800.0,
            "div_val": 0.0,
            "nifty_norm": 200000.0,
        },
        {
            "date": "2026-12-14",
            "nav": 198507.78,
            "cash": cash_dec11,
            "momentum_val": 11800.0,
            "gold_val": 39500.0,
            "div_val": 0.0,
            "nifty_norm": 200074.83,
        },
        {
            "date": "2026-12-15",
            "nav": 198107.31,
            "cash": cash_dec11,
            "momentum_val": 11500.0,
            "gold_val": 39600.0,
            "div_val": 0.0,
            "nifty_norm": 200447.5,
        },
    ]
    post_rebal_holdings = [
        {"sleeve": "momentum", "symbol": "SYRMA", "qty": 10, "entry_date": "2026-12-17", "avg_cost": 1702.0},
        {"sleeve": "gold", "symbol": "GOLDBEES", "qty": 382, "entry_date": "2026-12-11", "avg_cost": 104.12},
    ]
    ws = _setup_workspace(
        tmp_path,
        holdings=post_rebal_holdings,
        cash=cash_dec17,
        nifty_start=25000.0,
        last_post_date="2026-12-15",
        nav_rows=existing_rows,
        trades=trades,
    )

    # Mock Yahoo includes Dec 15 (changed price to prove Dec 15 is NOT overwritten!), Dec 16, Dec 17, AND intraday Dec 18
    market = _make_market(
        date_prices={
            "2026-12-15": {"CUPID": 999.0, "SYRMA": 999.0},
            "2026-12-16": {"CUPID": 440.0, "SYRMA": 1680.0},
            "2026-12-17": {"CUPID": 450.0, "SYRMA": 1750.0},
            "2026-12-18": {"CUPID": 460.0, "SYRMA": 1800.0},
        },
        gold_prices={"2026-12-15": 150.0, "2026-12-16": 105.0, "2026-12-17": 106.0, "2026-12-18": 110.0},
        nifty_prices={"2026-12-15": 25000.0, "2026-12-16": 25250.0, "2026-12-17": 25500.0, "2026-12-18": 26000.0},
    )
    monkeypatch.setattr(run_s4, "fetch_prices", lambda *a, **kw: market)

    # Run at 2026-12-18 11:35 IST (market open, before 15:45 cutoff)
    rc = run_s4.main(
        ["--phase", "post", "--skip-if-done-today"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 18, 11, 35, tzinfo=IST),
    )
    assert rc == 0

    nav_df = load_nav_history(ws / "data")
    assert list(nav_df["date"]) == ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"]

    # Existing rows Dec 11, 14, 15 untouched
    row_15 = nav_df[nav_df["date"] == "2026-12-15"].iloc[0]
    assert float(row_15["nav"]) == 198107.31

    # Dec 16 valued with PRE-rebalance holdings (27 CUPID @ 440 + 382 GOLDBEES @ 105 + cash_dec11)
    row_16 = nav_df[nav_df["date"] == "2026-12-16"].iloc[0]
    assert float(row_16["cash"]) == round(cash_dec11, 2)
    assert float(row_16["momentum_val"]) == round(27 * 440.0, 2)
    assert float(row_16["gold_val"]) == round(382 * 105.0, 2)
    assert float(row_16["nifty_norm"]) == round(200000.0 * (25250.0 / 25000.0), 2)

    # Dec 17 valued with POST-rebalance holdings (10 SYRMA @ 1750 + 382 GOLDBEES @ 106 + cash_dec17)
    row_17 = nav_df[nav_df["date"] == "2026-12-17"].iloc[0]
    assert float(row_17["cash"]) == round(cash_dec17, 2)
    assert float(row_17["momentum_val"]) == round(10 * 1750.0, 2)
    assert float(row_17["gold_val"]) == round(382 * 106.0, 2)
    assert float(row_17["nifty_norm"]) == round(200000.0 * (25500.0 / 25000.0), 2)


def test_trade_replay_disagreement_warns_and_uses_state_for_latest_day(tmp_path, monkeypatch, caplog):
    # State has extra cash (50000) that disagrees with trades.csv
    ws = _setup_workspace(tmp_path, last_post_date="2026-12-15")
    state = load_state(ws / "data")
    state["cash"] = 50000.0
    save_state(ws / "data", state)

    market = _make_market(
        date_prices={"2026-12-16": {"CUPID": 440.0, "WELCORP": 2250.0, "ACUTAAS": 4250.0}},
        gold_prices={"2026-12-16": 104.0},
        nifty_prices={"2026-12-16": 26100.0},
    )
    monkeypatch.setattr(run_s4, "fetch_prices", lambda *a, **kw: market)

    with caplog.at_level(logging.WARNING):
        rc = run_s4.main(
            ["--phase", "post"],
            base_dir=ws,
            now_ist=datetime(2026, 12, 16, 16, 30, tzinfo=IST),
        )
    assert rc == 0
    assert any("disagrees with state.json" in rec.message for rec in caplog.records)
    nav_df = load_nav_history(ws / "data")
    row_16 = nav_df[nav_df["date"] == "2026-12-16"].iloc[0]
    assert float(row_16["cash"]) == 50000.0


def test_nse_bhavcopy_and_index_fallback_when_yahoo_has_nan(tmp_path, monkeypatch, caplog):
    ws = _setup_workspace(tmp_path, nifty_start=25000.0, last_post_date="2026-12-15")
    state = load_state(ws / "data")
    expected_cash = round(float(state["cash"]), 2)

    # Yahoo has all closes on Dec 16, but NaN for WELCORP, ACUTAAS, GOLDBEES and missing Nifty on Dec 17
    market = _make_market(
        date_prices={
            "2026-12-16": {"CUPID": 440.0, "WELCORP": 2250.0, "ACUTAAS": 4250.0},
            "2026-12-17": {"CUPID": 450.0, "WELCORP": np.nan, "ACUTAAS": np.nan},
        },
        gold_prices={"2026-12-16": 104.0, "2026-12-17": np.nan},
        nifty_prices={"2026-12-16": 25250.0, "2026-12-17": np.nan},
    )
    monkeypatch.setattr(run_s4, "fetch_prices", lambda *a, **kw: market)

    bhavcopy_17122026 = (
        "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE\n"
        " WELCORP, EQ, 17-Dec-2026, 2250, 2255, 2280, 2240, 2270, 2275.50, 2260\n"
        " ACUTAAS, EQ, 17-Dec-2026, 4250, 4260, 4310, 4230, 4295, 4300.25, 4280\n"
        " GOLDBEES, EQ, 17-Dec-2026, 104, 104.5, 105.5, 104.2, 105.1, 105.20, 104.9\n"
        " GOLDBEES, BL, 17-Dec-2026, 104, 104, 104, 104, 104, 999.00, 104\n"
    )
    ind_17122026 = (
        "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change\n"
        "Nifty 50,17-12-2026,25300.00,25550.00,25250.00,25500.00,250.00\n"
        "Nifty 500,17-12-2026,22000.00,22100.00,21900.00,22050.00,150.00\n"
    )

    seen_headers = []

    class FakeResp:
        def __init__(self, text: str, status_code: int = 200):
            self.text = text
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def fake_get(url, headers=None, timeout=15):
        seen_headers.append((url, headers))
        if "sec_bhavdata_full_17122026.csv" in url:
            return FakeResp(bhavcopy_17122026)
        if "ind_close_all_17122026.csv" in url:
            return FakeResp(ind_17122026)
        return FakeResp("", status_code=404)

    monkeypatch.setattr(s4_data.requests, "get", fake_get)

    rc = run_s4.main(
        ["--phase", "post"],
        base_dir=ws,
        now_ist=datetime(2026, 12, 18, 11, 35, tzinfo=IST),
    )
    assert rc == 0
    assert any("Mozilla/5.0" in (hdr or {}).get("User-Agent", "") for _, hdr in seen_headers)

    nav_df = load_nav_history(ws / "data")
    assert list(nav_df["date"]) == ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"]
    row_17 = nav_df[nav_df["date"] == "2026-12-17"].iloc[0]
    expected_mom = round(27 * 450.0 + 5 * 2275.50 + 3 * 4300.25, 2)
    expected_gold = round(382 * 105.20, 2)
    assert float(row_17["cash"]) == expected_cash
    assert float(row_17["momentum_val"]) == expected_mom
    assert float(row_17["gold_val"]) == expected_gold
    assert float(row_17["nifty_norm"]) == round(200000.0 * (25500.0 / 25000.0), 2)

    # Also test: when both Yahoo AND NSE archive fail for Dec 18, Dec 18 is NOT written with fallback avg_cost
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        rc2 = run_s4.main(
            ["--phase", "post"],
            base_dir=ws,
            now_ist=datetime(2026, 12, 18, 16, 30, tzinfo=IST),
        )
    assert rc2 == 0
    assert list(load_nav_history(ws / "data")["date"]) == [
        "2026-12-11",
        "2026-12-14",
        "2026-12-15",
        "2026-12-16",
        "2026-12-17",
    ]
    assert any("Skipping EOD NAV for 2026-12-18" in rec.message for rec in caplog.records)


def test_fetch_prices_uses_threads_false_and_retries_missing_ticker(monkeypatch):
    dates = pd.to_datetime(["2026-12-15", "2026-12-16", "2026-12-17"])
    download_calls = []

    def fake_download(tickers, start, end, auto_adjust=True, threads=True, progress=False, group_by=None):
        download_calls.append({"tickers": tickers, "threads": threads})
        if isinstance(tickers, list):
            # Simulate HFCL.NS failing silently in the batch download (e.g. sqlite lock)
            cols = pd.MultiIndex.from_tuples(
                [
                    ("CUPID.NS", "Close"),
                    ("CUPID.NS", "Volume"),
                    ("GOLDBEES.NS", "Close"),
                    ("GOLDBEES.NS", "Volume"),
                    ("^NSEI", "Close"),
                    ("^NSEI", "Volume"),
                ]
            )
            data = [
                [430.0, 1000.0, 103.0, 5000.0, 26000.0, 0.0],
                [440.0, 1000.0, 104.0, 5000.0, 26100.0, 0.0],
                [450.0, 1000.0, np.nan, 5000.0, 26200.0, 0.0],
            ]
            return pd.DataFrame(data, index=dates, columns=cols)

        # Individual retry for HFCL.NS
        assert tickers == "HFCL.NS"
        return pd.DataFrame(
            {"Close": [175.0, 176.0, 177.0], "Volume": [2000.0, 2000.0, 2000.0]},
            index=dates,
        )

    monkeypatch.setattr(s4_data.yf, "download", fake_download)

    res = s4_data.fetch_prices(
        ["CUPID", "HFCL"],
        gold_symbol="GOLDBEES",
        benchmark_symbol="^NSEI",
        as_of_date=date(2026, 12, 17),
        drop_incomplete_trailing=False,
        ffill_gold=False,
        strict=False,
    )
    assert all(c["threads"] is False for c in download_calls)
    assert len(download_calls) == 2
    assert res["latest_date"] == date(2026, 12, 17)
    assert float(res["close"].loc[pd.Timestamp("2026-12-17"), "HFCL"]) == 177.0
    # ffill_gold=False must preserve trailing NaN on GOLDBEES rather than carrying forward 104.0
    assert np.isnan(res["gold_close"].loc[pd.Timestamp("2026-12-17")])
