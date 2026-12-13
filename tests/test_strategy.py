"""Offline unit tests for s4.strategy using synthetic market data."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from s4.ledger import load_nav_history, upsert_nav_row
from s4.strategy import (
    compute_universe_and_ranks,
    create_initial_state,
    execute_rebalance,
    is_first_trading_day_of_month,
    is_last_trading_day_of_month,
    parse_holidays,
    process_dividend_entries,
    process_dividend_exits,
    shift_trading_days,
)


@pytest.fixture
def cfg():
    return json.loads(Path("config.json").read_text(encoding="utf-8"))


def _make_synthetic_market(n_days: int = 270, n_stocks: int = 30):
    dates = pd.bdate_range("2025-11-01", periods=n_days)
    close_data = {}
    vol_data = {}
    for i in range(n_stocks):
        sym = f"STK{i:02d}"
        # Highest return for STK00, descending monotonically
        ret_total = 0.80 - i * 0.02
        daily_factor = (1.0 + ret_total) ** (1.0 / 252.0)
        prices = 100.0 * (daily_factor ** np.arange(n_days))
        close_data[sym] = prices
        vol_data[sym] = np.full(n_days, 50000.0 + (n_stocks - i) * 1000.0)
    return pd.DataFrame(close_data, index=dates), pd.DataFrame(vol_data, index=dates)


def test_sanity_filters_etf_jump_and_min_days(cfg):
    close_df, vol_df = _make_synthetic_market(n_days=260, n_stocks=15)
    # Add an ETF that should be excluded
    close_df["NIFTYBEES"] = close_df["STK00"] * 2.0
    vol_df["NIFTYBEES"] = vol_df["STK00"] * 5.0
    # Add a stock with a >40% single-day jump
    close_df["JUMPER"] = 100.0
    close_df.iloc[-5:, close_df.columns.get_loc("JUMPER")] = 160.0
    vol_df["JUMPER"] = 100000.0
    # Add a stock with <200 valid days
    close_df["NEWLIST"] = np.nan
    close_df.iloc[-150:, close_df.columns.get_loc("NEWLIST")] = 200.0
    vol_df["NEWLIST"] = 100000.0

    ranking = compute_universe_and_ranks(close_df, vol_df, cfg)
    syms = set(ranking["ranked_df"]["symbol"])
    assert "NIFTYBEES" not in syms
    assert "JUMPER" not in syms
    assert "NEWLIST" not in syms
    assert ranking["ranked_df"].iloc[0]["symbol"] == "STK00"


def test_integer_shares_price_skip_and_no_negative_cash(cfg):
    close_df, vol_df = _make_synthetic_market(n_days=260, n_stocks=25)
    # Make STK00 way too expensive (> 1.5 * slot = 1.5 * 13000 = 19500)
    close_df["STK00"] = 25000.0
    ranking = compute_universe_and_ranks(close_df, vol_df, cfg)
    prices = {col: float(close_df[col].iloc[-1]) for col in close_df.columns}
    gold_close = 100.0

    state = create_initial_state(cfg, start_date="2026-12-01", nifty_start=24000.0)
    res = execute_rebalance(
        state=state,
        ranking=ranking,
        prices=prices,
        gold_close=gold_close,
        trade_date="2026-12-01",
        cfg=cfg,
        is_init=True,
    )

    mom_holdings = [h for h in state["holdings"] if h["sleeve"] == "momentum"]
    gold_holdings = [h for h in state["holdings"] if h["sleeve"] == "gold"]

    assert len(mom_holdings) == 10
    assert all(h["symbol"] != "STK00" for h in mom_holdings)
    assert all(isinstance(h["qty"], int) and h["qty"] > 0 for h in mom_holdings)
    assert len(gold_holdings) == 1
    assert isinstance(gold_holdings[0]["qty"], int)
    assert gold_holdings[0]["qty"] == 399  # floor(40000 / (100 * 1.0015)) = 399
    assert state["cash"] >= 0.0
    # ~15% cash reserve (~30,000 + leftover integer rounding)
    assert 25000.0 <= state["cash"] <= 40000.0
    assert len(res["trades"]) == 11


def test_hold_to_rank_20_zero_trims_and_sells_before_buys(cfg):
    close_df, vol_df = _make_synthetic_market(n_days=260, n_stocks=25)
    ranking = compute_universe_and_ranks(close_df, vol_df, cfg)
    prices = {col: float(close_df[col].iloc[-1]) for col in close_df.columns}
    gold_close = 100.0

    state = create_initial_state(cfg, start_date="2026-11-02", nifty_start=24000.0)
    execute_rebalance(
        state=state,
        ranking=ranking,
        prices=prices,
        gold_close=gold_close,
        trade_date="2026-11-02",
        cfg=cfg,
        is_init=True,
    )

    # Next month: STK00 drops to rank 15 (<= 20 -> KEEP with zero trim/top-up),
    # STK01 drops to rank 22 (> 20 -> SELL full exit), STK10 rises to rank 1 (BUY).
    new_order = (
        ["STK10"]
        + [f"STK{i:02d}" for i in range(2, 10)]
        + [f"STK{i:02d}" for i in range(11, 16)]
        + ["STK00"]
        + [f"STK{i:02d}" for i in range(16, 21)]
        + ["STK01"]
        + [f"STK{i:02d}" for i in range(21, 25)]
    )
    ranked_df = pd.DataFrame(
        {
            "rank": list(range(1, len(new_order) + 1)),
            "symbol": new_order,
            "m0": [0.5 - 0.01 * k for k in range(len(new_order))],
            "close": [prices[s] for s in new_order],
            "avg_turnover_126": [1e7] * len(new_order),
        }
    )
    new_ranking = {
        "ranked_df": ranked_df,
        "rank_map": dict(zip(ranked_df["symbol"], ranked_df["rank"])),
        "m0_map": dict(zip(ranked_df["symbol"], ranked_df["m0"])),
        "close_map": dict(zip(ranked_df["symbol"], ranked_df["close"])),
        "universe_set": set(new_order),
    }

    stk00_qty_before = next(h["qty"] for h in state["holdings"] if h["symbol"] == "STK00")
    # Double STK00 price so it would trigger a trim if trimming were enabled — must NOT trim!
    prices["STK00"] *= 2.0

    res = execute_rebalance(
        state=state,
        ranking=new_ranking,
        prices=prices,
        gold_close=gold_close,
        trade_date="2026-12-01",
        cfg=cfg,
        is_init=False,
    )

    mom_holdings = {h["symbol"]: h["qty"] for h in state["holdings"] if h["sleeve"] == "momentum"}
    assert "STK01" not in mom_holdings
    assert "STK10" in mom_holdings
    assert mom_holdings["STK00"] == stk00_qty_before
    assert len(mom_holdings) == 10
    # Verify SELL appears before BUY in trade log
    sides = [t["side"] for t in res["trades"] if t["sleeve"] == "momentum"]
    assert sides == ["SELL", "BUY"]


def test_gold_band_behavior(cfg):
    close_df, vol_df = _make_synthetic_market(n_days=260, n_stocks=25)
    ranking = compute_universe_and_ranks(close_df, vol_df, cfg)
    prices = {col: float(close_df[col].iloc[-1]) for col in close_df.columns}

    # Case 1: Gold weight ~18% (inside [15%, 25%]) -> zero gold trades
    state = create_initial_state(cfg, start_date="2026-11-02", nifty_start=24000.0)
    execute_rebalance(state, ranking, prices, gold_close=100.0, trade_date="2026-11-02", cfg=cfg, is_init=True)
    res_in = execute_rebalance(state, ranking, prices, gold_close=90.0, trade_date="2026-12-01", cfg=cfg, is_init=False)
    assert not any(t["sleeve"] == "gold" for t in res_in["trades"])

    # Case 2: Gold drops to ~10% (< 15%) -> BUY back to 20%
    res_low = execute_rebalance(state, ranking, prices, gold_close=50.0, trade_date="2027-01-04", cfg=cfg, is_init=False)
    gold_trades_low = [t for t in res_low["trades"] if t["sleeve"] == "gold"]
    assert len(gold_trades_low) == 1 and gold_trades_low[0]["side"] == "BUY"

    # Case 3: Gold surges above 25% -> SELL back to 20%
    res_high = execute_rebalance(state, ranking, prices, gold_close=120.0, trade_date="2027-02-01", cfg=cfg, is_init=False)
    gold_trades_high = [t for t in res_high["trades"] if t["sleeve"] == "gold"]
    assert len(gold_trades_high) == 1 and gold_trades_high[0]["side"] == "SELL"


def test_dividend_calendar_dates_entry_exit_and_idempotency(cfg):
    holidays = parse_holidays(cfg)
    # 2026-12-25 is an NSE holiday (Friday); 2026-12-26/27 are weekend.
    # Ex-date = 2026-12-29 (Tue):
    #   T-1 = 2026-12-28 (Mon)
    #   T-2 = 2026-12-24 (Thu, skips 25/26/27)
    #   T-3 = 2026-12-23 (Wed)
    #   T-4 = 2026-12-22 (Tue)
    #   T-5 = 2026-12-21 (Mon)
    ex_dt = date(2026, 12, 29)
    assert shift_trading_days(ex_dt, -1, holidays) == date(2026, 12, 28)
    assert shift_trading_days(ex_dt, -5, holidays) == date(2026, 12, 21)

    # 2026-05-01 is Friday holiday -> May 4 (Mon) is 1st trading day of May 2026
    assert not is_first_trading_day_of_month(date(2026, 5, 1), holidays)
    assert is_first_trading_day_of_month(date(2026, 5, 4), holidays)
    assert is_last_trading_day_of_month(date(2026, 12, 31), holidays)

    state = create_initial_state(cfg, start_date="2026-12-01", nifty_start=24000.0)
    state["cash"] = 30000.0
    state["holdings"] = [
        {"sleeve": "momentum", "symbol": "HELDMOM", "qty": 1700, "entry_date": "2026-12-01", "avg_cost": 100.0}
    ]
    prices = {"DIVOK": 200.0, "LOWYLD": 200.0, "HELDMOM": 100.0, "GOLDBEES": 100.0}
    universe_set = {"DIVOK", "LOWYLD", "HELDMOM"}
    events = [
        {"symbol": "DIVOK", "ex_date": ex_dt, "amount": 8.0},    # 4% >= 3% -> BUY at T-5
        {"symbol": "LOWYLD", "ex_date": ex_dt, "amount": 2.0},   # 1% < 3% -> skip
        {"symbol": "HELDMOM", "ex_date": ex_dt, "amount": 10.0}, # held in momentum -> skip
    ]

    trades_1, orders_1 = [], []
    process_dividend_entries(state, events, universe_set, prices, date(2026, 12, 21), cfg, trades_1, orders_1)
    assert len(trades_1) == 1
    assert trades_1[0]["symbol"] == "DIVOK"
    assert trades_1[0]["side"] == "BUY"
    assert trades_1[0]["gross_val"] >= 5000.0

    # Re-running same T-5 day must be idempotent (zero duplicate buys)
    trades_dup, orders_dup = [], []
    process_dividend_entries(state, events, universe_set, prices, date(2026, 12, 21), cfg, trades_dup, orders_dup)
    assert trades_dup == []

    # On T-1 (2026-12-28), full exit must fire once
    dp_today = set()
    trades_exit, orders_exit = [], []
    process_dividend_exits(state, prices, "2026-12-28", cfg, dp_today, trades_exit, orders_exit)
    assert len(trades_exit) == 1
    assert trades_exit[0]["side"] == "SELL"
    assert trades_exit[0]["dp_charge"] == 15.93
    assert not any(h["sleeve"] == "div" for h in state["holdings"])

    # Re-running T-1 exit is idempotent
    trades_exit2, orders_exit2 = [], []
    process_dividend_exits(state, prices, "2026-12-28", cfg, dp_today, trades_exit2, orders_exit2)
    assert trades_exit2 == []


def test_nav_history_dedupes_same_date(tmp_path):
    upsert_nav_row(
        tmp_path,
        {
            "date": "2026-12-11",
            "nav": 200000.0,
            "cash": 30000.0,
            "momentum_val": 130000.0,
            "gold_val": 40000.0,
            "div_val": 0.0,
            "nifty_norm": 200000.0,
        },
    )
    upsert_nav_row(
        tmp_path,
        {
            "date": "2026-12-11",
            "nav": 198000.0,
            "cash": 30000.0,
            "momentum_val": 128000.0,
            "gold_val": 40000.0,
            "div_val": 0.0,
            "nifty_norm": 199000.0,
        },
    )
    df = load_nav_history(tmp_path)
    assert len(df) == 1
    assert float(df.iloc[0]["nav"]) == 198000.0


def test_run_pre_phase_idempotent_on_rebalance_day(tmp_path, monkeypatch, cfg):
    import shutil
    import run_s4
    from s4.ledger import load_trades, save_state

    shutil.copy("config.json", tmp_path / "config.json")
    shutil.copy("nse_universe.csv", tmp_path / "nse_universe.csv")
    close_df, vol_df = _make_synthetic_market(n_days=265, n_stocks=25)
    ranking = compute_universe_and_ranks(close_df, vol_df, cfg)
    prices = {col: float(close_df[col].iloc[-1]) for col in close_df.columns}

    state = create_initial_state(cfg, start_date="2026-12-11", nifty_start=25000.0)
    execute_rebalance(state, ranking, prices, gold_close=100.0, trade_date="2026-12-11", cfg=cfg, is_init=True)
    # Force one holding to drop out of top 20 on next rebalance by replacing STK00 with STK24
    for h in state["holdings"]:
        if h["symbol"] == "STK00":
            h["symbol"] = "STK24"
    save_state(tmp_path / "data", state)

    gold_ser = pd.Series(100.0, index=close_df.index)
    nifty_ser = pd.Series(25000.0, index=close_df.index)
    monkeypatch.setattr(
        run_s4,
        "fetch_prices",
        lambda *a, **kw: {
            "close": close_df,
            "volume": vol_df,
            "gold_close": gold_ser,
            "nifty_close": nifty_ser,
            "latest_date": date(2026, 12, 31),
        },
    )
    monkeypatch.setattr(run_s4, "fetch_upcoming_dividends", lambda *a, **kw: [])

    # 2027-01-01 is Friday (1st trading day of Jan 2027)
    rebal_day = date(2027, 1, 1)
    assert run_s4.run_pre_phase(tmp_path, cfg, rebal_day, refresh_universe=False) == 0
    trades_after_1 = load_trades(tmp_path / "data")
    assert len(trades_after_1) == 2  # 1 SELL (STK24) + 1 BUY (STK00)

    # Running --phase pre a second time on same day must produce zero new trades
    assert run_s4.run_pre_phase(tmp_path, cfg, rebal_day, refresh_universe=False) == 0
    trades_after_2 = load_trades(tmp_path / "data")
    assert len(trades_after_2) == 2

