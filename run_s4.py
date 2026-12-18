"""CLI entrypoint for the S4 Paper-Trading Tracker."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from build_dashboard import build_dashboard
from s4.data import (
    fetch_nse_bhavcopy_closes,
    fetch_nse_index_close,
    fetch_prices,
    fetch_upcoming_dividends,
    load_universe,
)
from s4.ledger import (
    append_trades,
    ensure_trades_file,
    load_nav_history,
    load_state,
    load_trades,
    save_next_orders,
    save_state,
    upsert_nav_row,
)
from s4.strategy import (
    compute_universe_and_ranks,
    compute_valuation,
    create_initial_state,
    deep_copy_state,
    execute_rebalance,
    expected_trading_days,
    is_first_trading_day_of_month,
    is_trading_day,
    latest_completed_trading_day,
    parse_holidays,
    process_dividend_entries,
    process_dividend_exits,
    replay_portfolio_as_of,
)

IST = ZoneInfo("Asia/Kolkata")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("run_s4")


def _load_config(base_dir: Path) -> dict[str, Any]:
    return json.loads((base_dir / "config.json").read_text(encoding="utf-8"))


def _ensure_ist(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _ist_now_str(now_ist: datetime | None = None) -> str:
    dt = _ensure_ist(now_ist) if now_ist is not None else datetime.now(IST)
    return dt.strftime("%Y-%m-%d %H:%M:%S IST")


def _extract_latest_prices(market: dict[str, Any], gold_symbol: str) -> dict[str, float]:
    close_df = market["close"]
    latest_row = close_df.iloc[-1].dropna()
    prices = {str(sym): float(px) for sym, px in latest_row.items() if float(px) > 0}
    gold_valid = market["gold_close"].dropna()
    if not gold_valid.empty:
        prices[gold_symbol] = float(gold_valid.iloc[-1])
    return prices


def _print_portfolio_summary(
    title: str,
    state: dict[str, Any],
    prices: dict[str, float],
    gold_symbol: str,
    orders: list[dict[str, Any]],
    m0_map: dict[str, float] | None = None,
    rank_map: dict[str, int] | None = None,
) -> None:
    val = compute_valuation(state, prices, gold_symbol)
    nav = val["nav"]
    print(f"\n=== {title} ===")
    print(
        f"NAV: Rs {nav:,.2f} | Cash: Rs {val['cash']:,.2f} ({val['cash']/nav*100:.1f}%) | "
        f"Momentum: Rs {val['momentum_val']:,.2f} ({val['momentum_val']/nav*100:.1f}%) | "
        f"Gold: Rs {val['gold_val']:,.2f} ({val['gold_val']/nav*100:.1f}%) | "
        f"Div: Rs {val['div_val']:,.2f} ({val['div_val']/nav*100:.1f}%)"
    )
    if state.get("holdings"):
        print("\nHoldings:")
        header = f"{'Sleeve':<10} {'Symbol':<12} {'Qty':>6} {'Price':>10} {'Value':>12} {'Wt%':>7}"
        if rank_map is not None:
            header += f" {'Rank':>5} {'M0':>9}"
        print(header)
        for h in state["holdings"]:
            sym = h["symbol"]
            px = prices.get(sym, float(h.get("avg_cost", 0.0)))
            v = int(h["qty"]) * px
            line = f"{h['sleeve']:<10} {sym:<12} {int(h['qty']):>6} {px:>10.2f} {v:>12.2f} {v/nav*100:>6.1f}%"
            if rank_map is not None:
                rk = rank_map.get(sym)
                m0 = m0_map.get(sym) if m0_map else None
                rk_s = str(rk) if rk is not None else "-"
                m0_s = f"{m0*100:+.1f}%" if m0 is not None else "-"
                line += f" {rk_s:>5} {m0_s:>9}"
            print(line)

    print(f"\nOrders ({len(orders)}):")
    if not orders:
        print("  (No orders)")
    else:
        for o in orders:
            print(
                f"  {o['side']:<4} {o['qty']:>5} {o['symbol']:<12} [{o['sleeve']}] "
                f"@ ~Rs {o['approx_price']:.2f} | {o['reason']}"
            )


def _init_portfolio(
    base_dir: Path,
    cfg: dict[str, Any],
    as_of_date: date,
    refresh_universe: bool = True,
) -> dict[str, Any]:
    data_dir = base_dir / "data"
    gold_sym = str(cfg.get("gold_symbol", "GOLDBEES"))
    bench_sym = str(cfg.get("benchmark_symbol", "^NSEI"))

    universe_df = load_universe(base_dir / "nse_universe.csv", refresh=refresh_universe)
    market = fetch_prices(
        universe_df["symbol"].tolist(),
        gold_symbol=gold_sym,
        benchmark_symbol=bench_sym,
        as_of_date=as_of_date,
    )
    ranking = compute_universe_and_ranks(market["close"], market["volume"], cfg)
    prices = _extract_latest_prices(market, gold_sym)
    market_date = market["latest_date"].isoformat()
    nifty_start = float(market["nifty_close"].iloc[-1])

    state = create_initial_state(cfg, start_date=market_date, nifty_start=nifty_start)
    res = execute_rebalance(
        state=state,
        ranking=ranking,
        prices=prices,
        gold_close=prices[gold_sym],
        trade_date=market_date,
        cfg=cfg,
        is_init=True,
    )
    state["last_prices"] = {
        h["symbol"]: round(prices.get(h["symbol"], float(h["avg_cost"])), 4)
        for h in state["holdings"]
    }
    state["last_prices"][gold_sym] = round(prices[gold_sym], 4)
    state["last_updated_ist"] = _ist_now_str()

    val = compute_valuation(state, prices, gold_sym)
    save_state(data_dir, state)
    ensure_trades_file(data_dir)
    append_trades(data_dir, res["trades"])
    upsert_nav_row(
        data_dir,
        {
            "date": market_date,
            "nav": val["nav"],
            "cash": val["cash"],
            "momentum_val": val["momentum_val"],
            "gold_val": val["gold_val"],
            "div_val": val["div_val"],
            "nifty_norm": float(state["start_capital"]),
        },
    )
    save_next_orders(
        data_dir,
        {
            "generated_at_ist": state["last_updated_ist"],
            "for_date": market_date,
            "orders": res["orders"],
            "notes": "Initial S4 paper portfolio deployment.",
        },
    )
    build_dashboard(base_dir)
    _print_portfolio_summary(
        f"S4 Paper Portfolio Initialized ({market_date})",
        state,
        prices,
        gold_sym,
        res["orders"],
        m0_map=ranking["m0_map"],
        rank_map=ranking["rank_map"],
    )
    return state


def run_dry_run(
    base_dir: Path,
    cfg: dict[str, Any],
    as_of_date: date,
    refresh_universe: bool = True,
) -> int:
    gold_sym = str(cfg.get("gold_symbol", "GOLDBEES"))
    bench_sym = str(cfg.get("benchmark_symbol", "^NSEI"))

    universe_df = load_universe(base_dir / "nse_universe.csv", refresh=refresh_universe)
    market = fetch_prices(
        universe_df["symbol"].tolist(),
        gold_symbol=gold_sym,
        benchmark_symbol=bench_sym,
        as_of_date=as_of_date,
    )
    ranking = compute_universe_and_ranks(market["close"], market["volume"], cfg)
    prices = _extract_latest_prices(market, gold_sym)
    market_date = market["latest_date"].isoformat()
    nifty_last = float(market["nifty_close"].iloc[-1])

    existing = load_state(base_dir / "data")
    if existing is None:
        sim_state = create_initial_state(cfg, start_date=market_date, nifty_start=nifty_last)
        res = execute_rebalance(
            state=sim_state,
            ranking=ranking,
            prices=prices,
            gold_close=prices[gold_sym],
            trade_date=market_date,
            cfg=cfg,
            is_init=True,
        )
        title = f"DRY RUN: Planned Initial S4 Portfolio ({market_date})"
    else:
        sim_state = deep_copy_state(existing)
        trades_out: list[dict[str, Any]] = []
        orders_out: list[dict[str, Any]] = []
        dp_today: set[str] = set()
        holidays = parse_holidays(cfg)
        trade_str = as_of_date.isoformat()

        process_dividend_exits(sim_state, prices, trade_str, cfg, dp_today, trades_out, orders_out)
        if is_first_trading_day_of_month(as_of_date, holidays) and sim_state.get("last_rebalance_month") != trade_str[:7]:
            execute_rebalance(
                state=sim_state,
                ranking=ranking,
                prices=prices,
                gold_close=prices[gold_sym],
                trade_date=trade_str,
                cfg=cfg,
                is_init=False,
                dp_charged_today=dp_today,
                trades_out=trades_out,
                orders_out=orders_out,
            )
        div_events = fetch_upcoming_dividends(ranking["universe_set"], as_of_date)
        process_dividend_entries(
            sim_state, div_events, ranking["universe_set"], prices, as_of_date, cfg, trades_out, orders_out
        )
        res = {"trades": trades_out, "orders": orders_out}
        title = f"DRY RUN: Planned Actions for {trade_str} (Market close {market_date})"

    _print_portfolio_summary(
        title,
        sim_state,
        prices,
        gold_sym,
        res["orders"],
        m0_map=ranking["m0_map"],
        rank_map=ranking["rank_map"],
    )
    print("\n[dry-run] No files written to data/ or docs/.")
    return 0


def run_pre_phase(
    base_dir: Path,
    cfg: dict[str, Any],
    as_of_date: date,
    force: bool = False,
    refresh_universe: bool = True,
) -> int:
    holidays = parse_holidays(cfg)
    if not is_trading_day(as_of_date, holidays) and not force:
        logger.info("Market closed on %s (weekend/holiday) — skipping pre phase.", as_of_date.isoformat())
        return 0

    data_dir = base_dir / "data"
    state = load_state(data_dir)
    if state is None:
        logger.info("data/state.json missing — auto-initializing paper portfolio.")
        _init_portfolio(base_dir, cfg, as_of_date, refresh_universe=refresh_universe)
        return 0

    gold_sym = str(cfg.get("gold_symbol", "GOLDBEES"))
    bench_sym = str(cfg.get("benchmark_symbol", "^NSEI"))
    universe_df = load_universe(base_dir / "nse_universe.csv", refresh=refresh_universe)
    extra_held = [h["symbol"] for h in state.get("holdings", []) if h["symbol"] != gold_sym]
    fetch_syms = sorted(set(universe_df["symbol"].tolist()) | set(extra_held))

    market = fetch_prices(
        fetch_syms,
        gold_symbol=gold_sym,
        benchmark_symbol=bench_sym,
        as_of_date=as_of_date,
    )
    ranking = compute_universe_and_ranks(market["close"], market["volume"], cfg)
    prices = _extract_latest_prices(market, gold_sym)
    trade_str = as_of_date.isoformat()

    trades_out: list[dict[str, Any]] = []
    orders_out: list[dict[str, Any]] = []
    dp_today: set[str] = set()
    notes_parts: list[str] = []

    process_dividend_exits(state, prices, trade_str, cfg, dp_today, trades_out, orders_out)

    is_first_td = is_first_trading_day_of_month(as_of_date, holidays)
    cur_ym = as_of_date.strftime("%Y-%m")
    if is_first_td:
        if state.get("last_rebalance_month") != cur_ym:
            execute_rebalance(
                state=state,
                ranking=ranking,
                prices=prices,
                gold_close=prices[gold_sym],
                trade_date=trade_str,
                cfg=cfg,
                is_init=False,
                dp_charged_today=dp_today,
                trades_out=trades_out,
                orders_out=orders_out,
            )
            notes_parts.append(f"Monthly rebalance executed for {cur_ym}.")
        else:
            notes_parts.append(f"Monthly rebalance already completed for {cur_ym} (idempotent skip).")
    else:
        notes_parts.append("Not 1st trading day of month (no momentum/gold rebalance).")

    div_events = fetch_upcoming_dividends(ranking["universe_set"], as_of_date)
    process_dividend_entries(
        state, div_events, ranking["universe_set"], prices, as_of_date, cfg, trades_out, orders_out
    )

    state["last_updated_ist"] = _ist_now_str()
    for h in state.get("holdings", []):
        if h["symbol"] in prices:
            state.setdefault("last_prices", {})[h["symbol"]] = round(prices[h["symbol"]], 4)
    state.setdefault("last_prices", {})[gold_sym] = round(prices[gold_sym], 4)

    save_state(data_dir, state)
    ensure_trades_file(data_dir)
    if trades_out:
        append_trades(data_dir, trades_out)
    save_next_orders(
        data_dir,
        {
            "generated_at_ist": state["last_updated_ist"],
            "for_date": trade_str,
            "orders": orders_out,
            "notes": " ".join(notes_parts),
        },
    )
    logger.info("Pre phase complete for %s: %d trades executed.", trade_str, len(trades_out))
    return 0


def _recorded_nav_dates(data_dir: Path) -> set[date]:
    nav_df = load_nav_history(data_dir)
    if nav_df.empty:
        return set()
    dates: set[date] = set()
    for val in nav_df["date"]:
        raw = str(val).strip()[:10]
        if not raw:
            continue
        dates.add(date.fromisoformat(raw))
    return dates


def _filter_market_to_max_date(market: dict[str, Any], max_date: date) -> dict[str, Any]:
    """Drop any price bars strictly after `max_date` (e.g. intraday bars before 15:45 IST)."""
    if not market:
        return {}
    out: dict[str, Any] = {}
    for key in ("close", "volume", "gold_close", "nifty_close"):
        obj = market.get(key)
        if obj is None or obj.empty:
            out[key] = obj
            continue
        mask = [pd.Timestamp(idx).date() <= max_date for idx in obj.index]
        out[key] = obj.loc[mask]

    ref_obj = out.get("nifty_close")
    if ref_obj is not None and not ref_obj.empty:
        out["latest_date"] = max(pd.Timestamp(idx).date() for idx in ref_obj.index)
    elif out.get("close") is not None and not out["close"].empty:
        out["latest_date"] = max(pd.Timestamp(idx).date() for idx in out["close"].index)
    else:
        out["latest_date"] = None
    return out


def _series_price_on_date(ser: pd.Series | None, target_date: date) -> float | None:
    if ser is None or ser.empty:
        return None
    for idx, val in ser.items():
        if pd.Timestamp(idx).date() == target_date:
            try:
                fval = float(val)
            except (TypeError, ValueError):
                return None
            if np.isfinite(fval) and fval > 0:
                return fval
            return None
    return None


def _extract_day_prices(
    market: dict[str, Any],
    target_date: date,
    required_syms: set[str],
    gold_sym: str,
) -> tuple[dict[str, float], float | None]:
    day_prices: dict[str, float] = {}
    close_df = market.get("close")
    for sym in required_syms:
        if sym == gold_sym:
            px = _series_price_on_date(market.get("gold_close"), target_date)
        elif close_df is not None and not close_df.empty and sym in close_df.columns:
            px = _series_price_on_date(close_df[sym], target_date)
        else:
            px = None
        if px is not None:
            day_prices[sym] = px
    nifty_px = _series_price_on_date(market.get("nifty_close"), target_date)
    return day_prices, nifty_px


def _holdings_signature(holdings: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    sig: dict[tuple[str, str], int] = {}
    for h in holdings:
        qty = int(h.get("qty", 0))
        if qty > 0:
            key = (str(h["sleeve"]).strip(), str(h["symbol"]).strip().upper())
            sig[key] = sig.get(key, 0) + qty
    return sig


def _resolve_portfolio_for_date(
    d: date,
    latest_completed: date,
    state: dict[str, Any],
    trades_df: pd.DataFrame,
    start_cap: float,
) -> dict[str, Any]:
    """Resolve cash and holdings as of `d` via trade replay, falling back to state.json if needed."""
    replayed = replay_portfolio_as_of(trades_df, start_cap, d)
    d_str = d.isoformat()
    has_trades_after_d = False
    if trades_df is not None and not trades_df.empty:
        has_trades_after_d = any(
            str(td).strip()[:10] > d_str for td in trades_df["date"] if str(td).strip()
        )

    state_pos = _holdings_signature(state.get("holdings", []))
    replay_pos = _holdings_signature(replayed["holdings"])
    state_cash = float(state.get("cash", start_cap))
    replay_cash = float(replayed["cash"])
    cash_tol = max(0.05, 0.01 * max(1, int(replayed["trade_count"])))

    if has_trades_after_d:
        return {"cash": replay_cash, "holdings": replayed["holdings"]}

    if (trades_df is None or trades_df.empty) and state_pos:
        logger.warning(
            "trades.csv is empty while state.json has holdings; valuing %s from state.json.",
            d_str,
        )
        return {"cash": state_cash, "holdings": deep_copy_state(state)["holdings"]}

    if replay_pos == state_pos and abs(replay_cash - state_cash) <= cash_tol:
        return {"cash": state_cash, "holdings": deep_copy_state(state)["holdings"]}

    if d == latest_completed:
        logger.warning(
            "Trade replay as of %s disagrees with state.json (replay cash=%.2f vs state cash=%.2f, "
            "holdings_match=%s); valuing latest day from state.json.",
            d_str,
            replay_cash,
            state_cash,
            replay_pos == state_pos,
        )
        return {"cash": state_cash, "holdings": deep_copy_state(state)["holdings"]}

    return {"cash": replay_cash, "holdings": replayed["holdings"]}


def run_post_phase(
    base_dir: Path,
    cfg: dict[str, Any],
    as_of_date: date | None = None,
    force: bool = False,
    refresh_universe: bool = True,
    now_ist: datetime | None = None,
) -> int:
    holidays = parse_holidays(cfg)
    data_dir = base_dir / "data"
    state = load_state(data_dir)

    if now_ist is not None:
        effective_now = _ensure_ist(now_ist)
    else:
        real_now = datetime.now(IST)
        if as_of_date is None or as_of_date == real_now.date():
            effective_now = real_now
        else:
            effective_now = datetime.combine(as_of_date, time(16, 30), tzinfo=IST)

    latest_completed = latest_completed_trading_day(effective_now, holidays)
    if as_of_date is not None and as_of_date < latest_completed:
        latest_completed = latest_completed_trading_day(
            datetime.combine(as_of_date, time(16, 30), tzinfo=IST), holidays
        )

    if state is None:
        init_date = as_of_date or effective_now.date()
        if not is_trading_day(init_date, holidays) and not force:
            logger.info("Market closed on %s and state.json missing — skipping post phase.", init_date.isoformat())
            return 0
        logger.info("data/state.json missing — auto-initializing paper portfolio.")
        _init_portfolio(base_dir, cfg, init_date, refresh_universe=refresh_universe)
        return 0

    gold_sym = str(cfg.get("gold_symbol", "GOLDBEES"))
    bench_sym = str(cfg.get("benchmark_symbol", "^NSEI"))

    recorded = _recorded_nav_dates(data_dir)
    start_str = str(state.get("start_date") or cfg.get("start_date") or latest_completed.isoformat()).strip()[:10]
    start_d = date.fromisoformat(start_str)
    if recorded:
        start_d = min(start_d, min(recorded))

    missing_dates = [
        d for d in expected_trading_days(start_d, latest_completed, holidays) if d not in recorded
    ]

    if not missing_dates:
        logger.info(
            "No missing EOD NAV rows through latest completed trading day %s.",
            latest_completed.isoformat(),
        )
        if recorded:
            state["last_post_date"] = max(recorded).isoformat()
        state["last_updated_ist"] = _ist_now_str(effective_now)
        save_state(data_dir, state)
        build_dashboard(base_dir)
        return 0

    trades_df = load_trades(data_dir)
    start_cap = float(state.get("start_capital") or cfg["starting_capital"])
    portfolios_by_date = {
        d: _resolve_portfolio_for_date(d, latest_completed, state, trades_df, start_cap)
        for d in missing_dates
    }

    fetch_eq = sorted(
        {
            h["symbol"]
            for p in portfolios_by_date.values()
            for h in p["holdings"]
            if h["symbol"] != gold_sym
        }
        | {h["symbol"] for h in state.get("holdings", []) if h["symbol"] != gold_sym}
    )
    if not fetch_eq:
        universe_df = load_universe(base_dir / "nse_universe.csv", refresh=False)
        fetch_eq = universe_df["symbol"].tolist()[:10]

    lookback_days = max(45, (latest_completed - min(missing_dates)).days + 15)
    try:
        market = fetch_prices(
            fetch_eq,
            gold_symbol=gold_sym,
            benchmark_symbol=bench_sym,
            lookback_calendar_days=lookback_days,
            as_of_date=latest_completed,
            drop_incomplete_trailing=False,
            ffill_gold=False,
            strict=False,
        )
    except Exception as exc:
        logger.warning("yfinance fetch failed during post phase (%s); falling back to NSE archives.", exc)
        market = {}
    market = _filter_market_to_max_date(market, latest_completed)

    nifty_start = float(state.get("nifty_start") or 0.0)
    written_dates: dict[date, dict[str, float]] = {}

    for d in missing_dates:
        portfolio_d = portfolios_by_date[d]
        required_syms = {h["symbol"] for h in portfolio_d["holdings"]} | {gold_sym}
        day_prices, nifty_close_d = _extract_day_prices(market, d, required_syms, gold_sym)

        missing_eq = sorted(s for s in required_syms if s not in day_prices)
        if missing_eq:
            logger.warning(
                "Yahoo missing closes on %s for %s; trying NSE bhavcopy fallback.",
                d.isoformat(),
                missing_eq,
            )
            bhav = fetch_nse_bhavcopy_closes(d)
            for s in missing_eq:
                px = bhav.get(s)
                if px is not None and np.isfinite(px) and px > 0:
                    day_prices[s] = float(px)

        if nifty_close_d is None:
            logger.warning(
                "Yahoo missing Nifty 50 close on %s; trying NSE index archive fallback.",
                d.isoformat(),
            )
            nifty_close_d = fetch_nse_index_close(d, index_name="Nifty 50")

        still_missing = sorted(s for s in required_syms if s not in day_prices)
        if still_missing or nifty_close_d is None or not np.isfinite(nifty_close_d) or nifty_close_d <= 0:
            logger.error(
                "Skipping EOD NAV for %s: missing official closes for equities=%s nifty_missing=%s "
                "(leaving missing to retry on a later run).",
                d.isoformat(),
                still_missing,
                nifty_close_d is None or not np.isfinite(nifty_close_d) or nifty_close_d <= 0,
            )
            continue

        val = compute_valuation(
            {"cash": portfolio_d["cash"], "holdings": portfolio_d["holdings"]},
            day_prices,
            gold_sym,
        )
        eff_nifty_start = nifty_start if nifty_start > 0 else nifty_close_d
        nifty_norm = start_cap * (nifty_close_d / eff_nifty_start) if eff_nifty_start > 0 else start_cap

        upsert_nav_row(
            data_dir,
            {
                "date": d.isoformat(),
                "nav": val["nav"],
                "cash": val["cash"],
                "momentum_val": val["momentum_val"],
                "gold_val": val["gold_val"],
                "div_val": val["div_val"],
                "nifty_norm": nifty_norm,
            },
        )
        written_dates[d] = day_prices
        logger.info("Recorded EOD NAV for %s: NAV Rs %.2f", d.isoformat(), val["nav"])

    recorded_after = _recorded_nav_dates(data_dir)
    if recorded_after:
        latest_recorded = max(recorded_after)
        state["last_post_date"] = latest_recorded.isoformat()
        if written_dates and max(written_dates) == latest_recorded:
            latest_prices = written_dates[latest_recorded]
            state.setdefault("last_prices", {})
            for h in state.get("holdings", []):
                sym = h["symbol"]
                if sym in latest_prices:
                    state["last_prices"][sym] = round(latest_prices[sym], 4)
            if gold_sym in latest_prices:
                state["last_prices"][gold_sym] = round(latest_prices[gold_sym], 4)

    state["last_updated_ist"] = _ist_now_str(effective_now)
    save_state(data_dir, state)
    build_dashboard(base_dir)
    return 0


def _post_phase_done(base_dir: Path, cfg: dict[str, Any], now_ist: datetime) -> bool:
    """True only if nav_history.csv has all trading days from first row through latest completed trading day."""
    data_dir = base_dir / "data"
    state = load_state(data_dir)
    if state is None:
        return False
    holidays = parse_holidays(cfg)
    latest_completed = latest_completed_trading_day(_ensure_ist(now_ist), holidays)
    recorded = _recorded_nav_dates(data_dir)
    if not recorded or latest_completed not in recorded:
        return False
    first_nav = min(recorded)
    return all(d in recorded for d in expected_trading_days(first_nav, latest_completed, holidays))


def _sync_last_post_date(base_dir: Path) -> None:
    """Keep state['last_post_date'] equal to the latest date present in nav_history.csv."""
    data_dir = base_dir / "data"
    state = load_state(data_dir)
    if state is None:
        return
    recorded = _recorded_nav_dates(data_dir)
    if not recorded:
        return
    latest_str = max(recorded).isoformat()
    if str(state.get("last_post_date", "")) != latest_str:
        state["last_post_date"] = latest_str
        save_state(data_dir, state)


def _phase_done_today(base_dir: Path, phase: str, today: date) -> bool:
    """True if the committed state marks this phase as already completed on `today` (IST)."""
    state = load_state(base_dir / "data")
    if not state:
        return False
    key = "last_pre_date" if phase == "pre" else "last_post_date"
    return str(state.get(key, "")) == today.isoformat()


def _mark_phase_done(base_dir: Path, phase: str, today: date) -> None:
    data_dir = base_dir / "data"
    state = load_state(data_dir)
    if state is None:
        return
    key = "last_pre_date" if phase == "pre" else "last_post_date"
    if str(state.get(key, "")) != today.isoformat():
        state[key] = today.isoformat()
        save_state(data_dir, state)


def main(
    argv: list[str] | None = None,
    base_dir: Path | None = None,
    now_ist: datetime | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="S4 Paper-Trading Tracker CLI")
    parser.add_argument("--dry-run", action="store_true", help="Compute portfolio/orders without writing data/")
    parser.add_argument("--init-paper", action="store_true", help="Initialize paper portfolio if state.json is missing")
    parser.add_argument(
        "--phase",
        choices=["pre", "post", "both"],
        default=None,
        help="Scheduled run phase: pre, post, or both",
    )
    parser.add_argument("--as-of", type=str, default=None, help="Override IST date (YYYY-MM-DD)")
    parser.add_argument("--force", action="store_true", help="Run pre/post even on weekends/holidays")
    parser.add_argument("--no-refresh-universe", action="store_true", help="Skip network refresh of Nifty 500 CSV")
    parser.add_argument(
        "--skip-if-done-today",
        action="store_true",
        help="Skip pre if last_pre_date is today, or post if nav_history already has all EOD rows through latest completed trading day",
    )
    args = parser.parse_args(argv)

    root = (base_dir or Path(".")).resolve()
    cfg = _load_config(root)
    effective_now = _ensure_ist(now_ist) if now_ist is not None else datetime.now(IST)
    today_ist = effective_now.date()
    as_of_date = (
        datetime.strptime(args.as_of, "%Y-%m-%d").date()
        if args.as_of
        else today_ist
    )
    refresh_univ = not args.no_refresh_universe

    if args.dry_run:
        return run_dry_run(root, cfg, as_of_date, refresh_universe=refresh_univ)

    if args.init_paper:
        existing = load_state(root / "data")
        if existing is not None:
            logger.info("data/state.json already exists; skipping --init-paper.")
            return 0
        _init_portfolio(root, cfg, as_of_date, refresh_universe=refresh_univ)
        return 0

    phase = args.phase or "both"
    post_now = (
        datetime.combine(as_of_date, time(16, 30), tzinfo=IST)
        if (args.as_of and now_ist is None and as_of_date != today_ist)
        else effective_now
    )
    for ph in ("pre", "post"):
        if phase not in (ph, "both"):
            continue
        if ph == "pre":
            if args.skip_if_done_today and _phase_done_today(root, "pre", today_ist):
                logger.info("pre phase already completed today (%s) — skipping (same-day guard).", today_ist.isoformat())
                continue
            rc = run_pre_phase(root, cfg, as_of_date, force=args.force, refresh_universe=refresh_univ)
            if rc != 0:
                return rc
            _mark_phase_done(root, "pre", today_ist)
        else:
            if args.skip_if_done_today and _post_phase_done(root, cfg, post_now):
                latest_done = latest_completed_trading_day(_ensure_ist(post_now), parse_holidays(cfg))
                logger.info(
                    "post phase already recorded EOD NAV through %s — skipping.",
                    latest_done.isoformat(),
                )
                continue
            rc = run_post_phase(
                root,
                cfg,
                as_of_date,
                force=args.force,
                refresh_universe=refresh_univ,
                now_ist=post_now,
            )
            if rc != 0:
                return rc
            _sync_last_post_date(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
