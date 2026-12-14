"""CLI entrypoint for the S4 Paper-Trading Tracker."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from build_dashboard import build_dashboard
from s4.data import fetch_prices, fetch_upcoming_dividends, load_universe
from s4.ledger import (
    append_trades,
    ensure_trades_file,
    load_state,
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
    is_first_trading_day_of_month,
    is_trading_day,
    parse_holidays,
    process_dividend_entries,
    process_dividend_exits,
)

IST = ZoneInfo("Asia/Kolkata")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("run_s4")


def _load_config(base_dir: Path) -> dict[str, Any]:
    return json.loads((base_dir / "config.json").read_text(encoding="utf-8"))


def _ist_now_str() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _extract_latest_prices(market: dict[str, Any], gold_symbol: str) -> dict[str, float]:
    close_df = market["close"]
    latest_row = close_df.iloc[-1].dropna()
    prices = {str(sym): float(px) for sym, px in latest_row.items() if float(px) > 0}
    prices[gold_symbol] = float(market["gold_close"].iloc[-1])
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


def run_post_phase(
    base_dir: Path,
    cfg: dict[str, Any],
    as_of_date: date,
    force: bool = False,
    refresh_universe: bool = True,
) -> int:
    holidays = parse_holidays(cfg)
    data_dir = base_dir / "data"
    state = load_state(data_dir)

    if state is None:
        if not is_trading_day(as_of_date, holidays) and not force:
            logger.info("Market closed on %s and state.json missing — skipping post phase.", as_of_date.isoformat())
            return 0
        logger.info("data/state.json missing — auto-initializing paper portfolio.")
        _init_portfolio(base_dir, cfg, as_of_date, refresh_universe=refresh_universe)
        return 0

    gold_sym = str(cfg.get("gold_symbol", "GOLDBEES"))
    bench_sym = str(cfg.get("benchmark_symbol", "^NSEI"))
    held_eq = sorted({h["symbol"] for h in state.get("holdings", []) if h["symbol"] != gold_sym})
    if not held_eq:
        universe_df = load_universe(base_dir / "nse_universe.csv", refresh=False)
        held_eq = universe_df["symbol"].tolist()[:10]

    market = fetch_prices(
        held_eq,
        gold_symbol=gold_sym,
        benchmark_symbol=bench_sym,
        lookback_calendar_days=45,
        as_of_date=as_of_date,
    )
    prices = _extract_latest_prices(market, gold_sym)
    market_date = market["latest_date"].isoformat()

    latest_nifty = float(market["nifty_close"].iloc[-1])
    nifty_start = float(state.get("nifty_start") or latest_nifty)
    start_cap = float(state.get("start_capital") or cfg["starting_capital"])
    nifty_norm = start_cap * (latest_nifty / nifty_start) if nifty_start > 0 else start_cap

    val = compute_valuation(state, prices, gold_sym)
    upsert_nav_row(
        data_dir,
        {
            "date": market_date,
            "nav": val["nav"],
            "cash": val["cash"],
            "momentum_val": val["momentum_val"],
            "gold_val": val["gold_val"],
            "div_val": val["div_val"],
            "nifty_norm": nifty_norm,
        },
    )

    state.setdefault("last_prices", {})
    for h in state.get("holdings", []):
        sym = h["symbol"]
        if sym in prices:
            state["last_prices"][sym] = round(prices[sym], 4)
    state["last_prices"][gold_sym] = round(prices[gold_sym], 4)
    state["last_updated_ist"] = _ist_now_str()

    save_state(data_dir, state)
    build_dashboard(base_dir)
    logger.info("Post phase complete for market date %s: NAV Rs %.2f", market_date, val["nav"])
    return 0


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


def main() -> int:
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
        help="Skip a phase whose last_pre_date/last_post_date marker in state.json is already today (IST)",
    )
    args = parser.parse_args()

    base_dir = Path(".").resolve()
    cfg = _load_config(base_dir)
    as_of_date = (
        datetime.strptime(args.as_of, "%Y-%m-%d").date()
        if args.as_of
        else datetime.now(IST).date()
    )
    refresh_univ = not args.no_refresh_universe

    if args.dry_run:
        return run_dry_run(base_dir, cfg, as_of_date, refresh_universe=refresh_univ)

    if args.init_paper:
        existing = load_state(base_dir / "data")
        if existing is not None:
            logger.info("data/state.json already exists; skipping --init-paper.")
            return 0
        _init_portfolio(base_dir, cfg, as_of_date, refresh_universe=refresh_univ)
        return 0

    phase = args.phase or "both"
    today_ist = datetime.now(IST).date()
    for ph in ("pre", "post"):
        if phase not in (ph, "both"):
            continue
        if args.skip_if_done_today and _phase_done_today(base_dir, ph, today_ist):
            logger.info("%s phase already completed today (%s) — skipping (same-day guard).", ph, today_ist.isoformat())
            continue
        if ph == "pre":
            rc = run_pre_phase(base_dir, cfg, as_of_date, force=args.force, refresh_universe=refresh_univ)
        else:
            rc = run_post_phase(base_dir, cfg, as_of_date, force=args.force, refresh_universe=refresh_univ)
        if rc != 0:
            return rc
        _mark_phase_done(base_dir, ph, today_ist)
    return 0


if __name__ == "__main__":
    sys.exit(main())
