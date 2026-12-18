"""S4 strategy engine: calendar, universe/M0 ranking, rebalance, gold band, and dividend capture."""

from __future__ import annotations

import copy
import math
from datetime import date, datetime, time, timedelta
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from s4.costs import (
    buy_charge_rate,
    calculate_trade,
    execution_price,
    max_affordable_qty,
)
from s4.data import is_etf_symbol


IST = ZoneInfo("Asia/Kolkata")
MARKET_CLOSE_CUTOFF = time(15, 45)


def parse_holidays(cfg: Mapping[str, Any]) -> set[date]:
    """Parse ISO YYYY-MM-DD holiday list from config."""
    out: set[date] = set()
    for item in cfg.get("nse_holidays", []):
        out.add(datetime.strptime(str(item), "%Y-%m-%d").date())
    return out


def is_trading_day(d: date, holidays: set[date]) -> bool:
    """Return True if weekday and not an NSE holiday."""
    return d.weekday() < 5 and d not in holidays


def is_first_trading_day_of_month(d: date, holidays: set[date]) -> bool:
    """Return True if `d` is the first NSE trading day in its calendar month."""
    if not is_trading_day(d, holidays):
        return False
    cur = d.replace(day=1)
    while cur < d:
        if is_trading_day(cur, holidays):
            return False
        cur += timedelta(days=1)
    return True


def is_last_trading_day_of_month(d: date, holidays: set[date]) -> bool:
    """Return True if `d` is the last NSE trading day in its calendar month."""
    if not is_trading_day(d, holidays):
        return False
    cur = d + timedelta(days=1)
    while cur.month == d.month:
        if is_trading_day(cur, holidays):
            return False
        cur += timedelta(days=1)
    return True


def shift_trading_days(d: date, n: int, holidays: set[date]) -> date:
    """Move forward (n > 0) or backward (n < 0) by |n| trading days."""
    if n == 0:
        return d
    step = 1 if n > 0 else -1
    remaining = abs(n)
    cur = d
    while remaining > 0:
        cur += timedelta(days=step)
        if is_trading_day(cur, holidays):
            remaining -= 1
    return cur


def latest_completed_trading_day(now_ist: datetime, holidays: set[date]) -> date:
    """Return latest completed NSE trading day relative to `now_ist` (15:45 IST cutoff)."""
    if now_ist.tzinfo is not None:
        now_ist = now_ist.astimezone(IST)
    today = now_ist.date()
    if is_trading_day(today, holidays) and now_ist.time() >= MARKET_CLOSE_CUTOFF:
        return today
    cur = today - timedelta(days=1)
    while not is_trading_day(cur, holidays):
        cur -= timedelta(days=1)
    return cur


def expected_trading_days(start_d: date, end_d: date, holidays: set[date]) -> list[date]:
    """Return sorted list of NSE trading days in [start_d, end_d] inclusive."""
    if start_d > end_d:
        return []
    days: list[date] = []
    cur = start_d
    while cur <= end_d:
        if is_trading_day(cur, holidays):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def replay_portfolio_as_of(
    trades_df: pd.DataFrame,
    start_capital: float,
    as_of: date,
) -> dict[str, Any]:
    """Replay trades.csv up to and including `as_of` to reconstruct cash and holdings."""
    cash = float(start_capital)
    positions: dict[tuple[str, str], int] = {}
    trade_count = 0

    if trades_df is not None and not trades_df.empty:
        as_of_str = as_of.isoformat()
        for _, row in trades_df.iterrows():
            trade_date = str(row["date"]).strip()[:10]
            if not trade_date or trade_date > as_of_str:
                continue
            sleeve = str(row["sleeve"]).strip()
            side = str(row["side"]).strip().upper()
            sym = str(row["symbol"]).strip().upper()
            qty = int(round(float(row["qty"])))
            net_val = float(row["net_val"])
            if side == "BUY":
                cash -= net_val
                positions[(sleeve, sym)] = positions.get((sleeve, sym), 0) + qty
                trade_count += 1
            elif side == "SELL":
                cash += net_val
                positions[(sleeve, sym)] = positions.get((sleeve, sym), 0) - qty
                trade_count += 1

    holdings = [
        {"sleeve": slv, "symbol": sym, "qty": qty}
        for (slv, sym), qty in positions.items()
        if qty > 0
    ]
    return {"cash": cash, "holdings": holdings, "trade_count": trade_count}


def compute_universe_and_ranks(
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply sanity filters, pick top-200 by 126d rupee turnover, and rank by 252d return M0."""
    mom_lb = int(cfg.get("lookback_momentum_days", 252))
    turn_lb = int(cfg.get("lookback_turnover_days", 126))
    min_valid = int(cfg.get("min_valid_days", 200))
    max_jump = float(cfg.get("max_daily_jump", 0.40))
    univ_size = int(cfg.get("universe_size", 200))

    if len(close_df) <= mom_lb:
        raise ValueError(
            f"Need at least {mom_lb + 1} trading days of history, got {len(close_df)}"
        )

    valid_cols = [c for c in close_df.columns if not is_etf_symbol(c) and c in volume_df.columns]
    c_df = close_df[valid_cols].sort_index()
    v_df = volume_df[valid_cols].reindex(c_df.index)

    # 1. Require >= min_valid valid positive closes in last 252 days and valid latest close
    win_252 = c_df.iloc[-mom_lb:]
    win_253 = c_df.iloc[-(mom_lb + 1):]
    valid_counts = (win_252 > 0).sum(axis=0)
    latest_close = c_df.iloc[-1]
    keep_mask = (valid_counts >= min_valid) & latest_close.notna() & (latest_close > 0)

    # 2. Drop any stock with a single-day close jump > +/-40% in the lookback window
    cf = win_253.ffill()
    daily_ret = cf.pct_change(fill_method=None)
    bad_jump = (daily_ret.abs() > max_jump).any(axis=0)
    keep_mask = keep_mask & (~bad_jump)

    eligible = [c for c in valid_cols if bool(keep_mask.get(c, False))]
    if not eligible:
        raise RuntimeError("No eligible stocks remained after sanity filters")

    # 3. Top-200 by 126-day average daily rupee turnover (Close * Volume)
    turnover = (c_df[eligible] * v_df[eligible]).iloc[-turn_lb:]
    min_turn_periods = min(100, len(turnover))
    turn_counts = turnover.notna().sum(axis=0)
    avg_turn = turnover.mean(axis=0, skipna=True)
    avg_turn = avg_turn[(turn_counts >= min_turn_periods) & avg_turn.notna() & (avg_turn > 0)]
    if avg_turn.empty:
        raise RuntimeError("No stocks with valid 126-day turnover")

    top_universe = list(avg_turn.nlargest(univ_size).index)

    # 4. Rank by M0 = Close[t] / Close[t-252] - 1 (same semantics as ref/box_engine.py)
    c_full_ffill = c_df[top_universe].ffill()
    p_now = c_df[top_universe].iloc[-1]
    p_prev = c_full_ffill.iloc[-(mom_lb + 1)]
    valid_m0 = p_now.notna() & (p_now > 0) & p_prev.notna() & (p_prev > 0)
    m0_series = (p_now[valid_m0] / p_prev[valid_m0]) - 1.0

    rows = [
        {
            "symbol": sym,
            "m0": float(m0_series[sym]),
            "close": float(p_now[sym]),
            "avg_turnover_126": float(avg_turn[sym]),
        }
        for sym in m0_series.index
    ]
    ranked_df = pd.DataFrame(rows)
    if ranked_df.empty:
        raise RuntimeError("No stocks had valid M0 momentum scores")

    ranked_df = ranked_df.sort_values(["m0", "symbol"], ascending=[False, True]).reset_index(drop=True)
    ranked_df["rank"] = ranked_df.index + 1
    ranked_df = ranked_df[["rank", "symbol", "m0", "close", "avg_turnover_126"]]

    rank_map = dict(zip(ranked_df["symbol"], ranked_df["rank"]))
    m0_map = dict(zip(ranked_df["symbol"], ranked_df["m0"]))
    close_map = dict(zip(ranked_df["symbol"], ranked_df["close"]))

    return {
        "ranked_df": ranked_df,
        "rank_map": rank_map,
        "m0_map": m0_map,
        "close_map": close_map,
        "universe_set": set(top_universe),
    }


def _resolve_price(
    symbol: str,
    prices: Mapping[str, float],
    state: Mapping[str, Any],
    fallback_avg_cost: float | None = None,
) -> float:
    """Resolve current close price with safe fallback to last known price or avg_cost."""
    if symbol in prices and np.isfinite(prices[symbol]) and prices[symbol] > 0:
        return float(prices[symbol])
    last_prices = state.get("last_prices", {})
    if symbol in last_prices and float(last_prices[symbol]) > 0:
        return float(last_prices[symbol])
    if fallback_avg_cost is not None and fallback_avg_cost > 0:
        return float(fallback_avg_cost)
    raise KeyError(f"No valid price available for {symbol}")


def compute_valuation(
    state: Mapping[str, Any],
    prices: Mapping[str, float],
    gold_symbol: str = "GOLDBEES",
) -> dict[str, float]:
    """Mark portfolio holdings to market and return sleeve totals and NAV."""
    mom_val = 0.0
    gold_val = 0.0
    div_val = 0.0
    for h in state.get("holdings", []):
        sym = h["symbol"]
        qty = int(h["qty"])
        px = _resolve_price(sym, prices, state, float(h.get("avg_cost", 0.0)))
        val = qty * px
        sleeve = h["sleeve"]
        if sleeve == "momentum":
            mom_val += val
        elif sleeve == "gold" or sym == gold_symbol:
            gold_val += val
        elif sleeve == "div":
            div_val += val
    cash = float(state["cash"])
    nav = cash + mom_val + gold_val + div_val
    return {
        "nav": nav,
        "cash": cash,
        "momentum_val": mom_val,
        "gold_val": gold_val,
        "div_val": div_val,
    }


def _execute_buy(
    state: dict[str, Any],
    trades_out: list[dict[str, Any]],
    orders_out: list[dict[str, Any]],
    trade_date: str,
    sleeve: str,
    symbol: str,
    qty: int,
    close_price: float,
    reason: str,
    cfg: Mapping[str, Any],
    ex_date: str | None = None,
    sell_date: str | None = None,
) -> None:
    """Apply a BUY trade to state, cash, holdings, trades_out, and orders_out."""
    calc = calculate_trade(
        "BUY",
        sleeve,
        qty,
        close_price,
        cfg["costs"],
        cfg["slippage"],
        apply_dp=False,
    )
    if calc["raw_net_val"] > state["cash"] + 1e-6:
        raise AssertionError(
            f"Negative cash prevented on BUY {symbol}: need {calc['raw_net_val']:.2f}, have {state['cash']:.2f}"
        )
    state["cash"] = max(0.0, float(state["cash"]) - calc["raw_net_val"])

    existing = next(
        (h for h in state["holdings"] if h["sleeve"] == sleeve and h["symbol"] == symbol),
        None,
    )
    if existing is None:
        state["holdings"].append(
            {
                "sleeve": sleeve,
                "symbol": symbol,
                "qty": int(qty),
                "entry_date": trade_date,
                "avg_cost": round(calc["raw_net_val"] / qty, 4),
            }
        )
    else:
        old_qty = int(existing["qty"])
        old_cost = float(existing["avg_cost"]) * old_qty
        new_qty = old_qty + int(qty)
        existing["qty"] = new_qty
        existing["avg_cost"] = round((old_cost + calc["raw_net_val"]) / new_qty, 4)

    if sleeve == "div" and ex_date and sell_date:
        state.setdefault("pending_div_trades", []).append(
            {
                "symbol": symbol,
                "qty": int(qty),
                "ex_date": ex_date,
                "buy_date": trade_date,
                "sell_date": sell_date,
            }
        )

    trades_out.append(
        {
            "date": trade_date,
            "sleeve": sleeve,
            "side": "BUY",
            "symbol": symbol,
            "qty": int(qty),
            "price": calc["price"],
            "gross_val": calc["gross_val"],
            "charges": calc["charges"],
            "dp_charge": 0.0,
            "net_val": calc["net_val"],
            "reason": reason,
        }
    )
    orders_out.append(
        {
            "side": "BUY",
            "symbol": symbol,
            "qty": int(qty),
            "approx_price": calc["price"],
            "sleeve": sleeve,
            "reason": reason,
        }
    )


def _execute_sell(
    state: dict[str, Any],
    trades_out: list[dict[str, Any]],
    orders_out: list[dict[str, Any]],
    dp_charged_today: set[str],
    trade_date: str,
    sleeve: str,
    symbol: str,
    qty: int,
    close_price: float,
    reason: str,
    cfg: Mapping[str, Any],
) -> None:
    """Apply a SELL trade (partial or full) to state, cash, holdings, and logs."""
    apply_dp = symbol not in dp_charged_today
    calc = calculate_trade(
        "SELL",
        sleeve,
        qty,
        close_price,
        cfg["costs"],
        cfg["slippage"],
        apply_dp=apply_dp,
    )
    if apply_dp:
        dp_charged_today.add(symbol)

    state["cash"] = float(state["cash"]) + calc["raw_net_val"]

    holding = next(
        (h for h in state["holdings"] if h["sleeve"] == sleeve and h["symbol"] == symbol),
        None,
    )
    if holding is None or int(holding["qty"]) < qty:
        raise ValueError(f"Insufficient holding to sell {qty} {symbol} ({sleeve})")
    if int(holding["qty"]) == qty:
        state["holdings"].remove(holding)
    else:
        holding["qty"] = int(holding["qty"]) - int(qty)

    if sleeve == "div":
        state["pending_div_trades"] = [
            p for p in state.get("pending_div_trades", []) if p.get("symbol") != symbol
        ]

    trades_out.append(
        {
            "date": trade_date,
            "sleeve": sleeve,
            "side": "SELL",
            "symbol": symbol,
            "qty": int(qty),
            "price": calc["price"],
            "gross_val": calc["gross_val"],
            "charges": calc["charges"],
            "dp_charge": calc["dp_charge"],
            "net_val": calc["net_val"],
            "reason": reason,
        }
    )
    orders_out.append(
        {
            "side": "SELL",
            "symbol": symbol,
            "qty": int(qty),
            "approx_price": calc["price"],
            "sleeve": sleeve,
            "reason": reason,
        }
    )


def process_dividend_exits(
    state: dict[str, Any],
    prices: Mapping[str, float],
    trade_date: str,
    cfg: Mapping[str, Any],
    dp_charged_today: set[str],
    trades_out: list[dict[str, Any]],
    orders_out: list[dict[str, Any]],
) -> None:
    """Exit any dividend holdings whose sell_date (T-1) is on or before trade_date."""
    processed = set(state.get("processed_div_events", []))
    div_holdings = [h for h in list(state.get("holdings", [])) if h["sleeve"] == "div"]
    pending_by_sym = {p["symbol"]: p for p in state.get("pending_div_trades", [])}

    for h in div_holdings:
        sym = h["symbol"]
        pend = pending_by_sym.get(sym)
        if pend is None:
            continue
        ex_date = str(pend["ex_date"])
        sell_date = str(pend["sell_date"])
        event_key = f"{sym}:{ex_date}:SELL"
        if sell_date <= trade_date and event_key not in processed:
            px = _resolve_price(sym, prices, state, float(h.get("avg_cost", 0.0)))
            _execute_sell(
                state,
                trades_out,
                orders_out,
                dp_charged_today,
                trade_date,
                "div",
                sym,
                int(h["qty"]),
                px,
                f"Dividend T-1 exit (ex-date {ex_date})",
                cfg,
            )
            processed.add(event_key)

    state["processed_div_events"] = sorted(processed)


def process_dividend_entries(
    state: dict[str, Any],
    dividend_events: list[dict[str, Any]],
    universe_set: set[str],
    prices: Mapping[str, float],
    trade_date: date,
    cfg: Mapping[str, Any],
    trades_out: list[dict[str, Any]],
    orders_out: list[dict[str, Any]],
) -> None:
    """Enter high-yield dividend positions at T-5 trading days if eligible."""
    if not dividend_events:
        return

    holidays = parse_holidays(cfg)
    buy_offset = int(cfg.get("div_buy_offset", 5))
    sell_offset = int(cfg.get("div_sell_offset", 1))
    min_yield = float(cfg.get("div_yield_min", 0.03))
    min_ticket = float(cfg.get("div_min_ticket", 5000.0))
    w_div = float(cfg["sleeve_weights"]["cash_div"])
    gold_sym = str(cfg.get("gold_symbol", "GOLDBEES"))

    trade_date_str = trade_date.isoformat()
    processed = set(state.get("processed_div_events", []))
    held_symbols = {h["symbol"] for h in state.get("holdings", []) if h["sleeve"] in ("momentum", "div")}

    # Sort deterministically by highest yield then symbol
    for ev in sorted(dividend_events, key=lambda x: (str(x["ex_date"]), str(x["symbol"]))):
        sym = str(ev["symbol"]).upper()
        ex_dt = ev["ex_date"]
        if isinstance(ex_dt, str):
            ex_dt = datetime.strptime(ex_dt, "%Y-%m-%d").date()
        ex_str = ex_dt.isoformat()
        amt = float(ev["amount"])

        buy_dt = shift_trading_days(ex_dt, -buy_offset, holidays)
        sell_dt = shift_trading_days(ex_dt, -sell_offset, holidays)
        event_key = f"{sym}:{ex_str}:BUY"

        if buy_dt != trade_date:
            continue
        if event_key in processed:
            continue
        if sym not in universe_set or sym in held_symbols:
            continue
        if sym not in prices or prices[sym] <= 0:
            continue

        close_px = float(prices[sym])
        div_yield = amt / close_px
        if div_yield < min_yield:
            continue

        val = compute_valuation(state, prices, gold_sym)
        nav = val["nav"]
        cash = float(state["cash"])
        target_budget = min(w_div * nav, cash)
        buy_px = execution_price(close_px, "BUY", "div", cfg["slippage"])
        qty_budget = int(math.floor(target_budget / (buy_px * (1.0 + buy_charge_rate(cfg["costs"])))))
        qty_cash = max_affordable_qty(cash, close_px, "div", cfg["costs"], cfg["slippage"])
        qty = min(qty_budget, qty_cash)
        if qty <= 0 or (qty * buy_px) < min_ticket:
            continue

        _execute_buy(
            state,
            trades_out,
            orders_out,
            trade_date_str,
            "div",
            sym,
            qty,
            close_px,
            f"Dividend T-{buy_offset} entry (Rs {amt:.2f}, yield {div_yield * 100:.1f}%, ex {ex_str})",
            cfg,
            ex_date=ex_str,
            sell_date=sell_dt.isoformat(),
        )
        held_symbols.add(sym)
        processed.add(event_key)

    state["processed_div_events"] = sorted(processed)


def execute_rebalance(
    state: dict[str, Any],
    ranking: dict[str, Any],
    prices: Mapping[str, float],
    gold_close: float,
    trade_date: str,
    cfg: Mapping[str, Any],
    is_init: bool = False,
    dp_charged_today: set[str] | None = None,
    trades_out: list[dict[str, Any]] | None = None,
    orders_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute initial setup or monthly S4 rebalance on `state` (sells before buys)."""
    if dp_charged_today is None:
        dp_charged_today = set()
    if trades_out is None:
        trades_out = []
    if orders_out is None:
        orders_out = []

    gold_sym = str(cfg.get("gold_symbol", "GOLDBEES"))
    n_stocks = int(cfg.get("n_stocks", 10))
    keep_rank = int(cfg.get("keep_rank", 20))
    w_mom = float(cfg["sleeve_weights"]["momentum"])
    w_gold = float(cfg["sleeve_weights"]["gold"])
    gold_low, gold_high = [float(x) for x in cfg.get("gold_band", [0.15, 0.25])]
    max_px_ratio = float(cfg.get("max_price_to_slot", 1.5))

    all_prices = dict(prices)
    all_prices[gold_sym] = float(gold_close)

    rank_map: dict[str, int] = ranking["rank_map"]
    ranked_symbols: list[str] = list(ranking["ranked_df"]["symbol"])

    val = compute_valuation(state, all_prices, gold_sym)
    nav = val["nav"]

    # 1. Momentum sells first (only exit stocks with rank > keep_rank; zero trims/top-ups on kept)
    mom_holdings = [h for h in list(state.get("holdings", [])) if h["sleeve"] == "momentum"]
    kept_holdings: list[dict[str, Any]] = []
    for h in mom_holdings:
        sym = h["symbol"]
        rk = rank_map.get(sym, 10**9)
        if rk <= keep_rank:
            kept_holdings.append(h)
        else:
            px = _resolve_price(sym, all_prices, state, float(h.get("avg_cost", 0.0)))
            rk_label = f"rank {rk}" if rk < 10**9 else "unranked"
            _execute_sell(
                state,
                trades_out,
                orders_out,
                dp_charged_today,
                trade_date,
                "momentum",
                sym,
                int(h["qty"]),
                px,
                f"Momentum exit ({rk_label} > {keep_rank})",
                cfg,
            )

    # 2. Gold band check & sell-first if above upper band
    gold_holding = next(
        (h for h in state.get("holdings", []) if h["sleeve"] == "gold" or h["symbol"] == gold_sym),
        None,
    )
    gold_qty = int(gold_holding["qty"]) if gold_holding else 0
    gold_weight = (gold_qty * gold_close / nav) if nav > 0 else 0.0
    gold_target: int | None = None
    if gold_qty == 0 or gold_weight < gold_low or gold_weight > gold_high:
        gold_buy_px = execution_price(gold_close, "BUY", "gold", cfg["slippage"])
        if gold_qty == 0 or gold_weight < gold_low:
            gold_target = int(math.floor((w_gold * nav) / gold_buy_px))
        else:
            gold_target = int(math.floor((w_gold * nav) / gold_close))

    if gold_target is not None and gold_qty > gold_target:
        sell_q = gold_qty - gold_target
        _execute_sell(
            state,
            trades_out,
            orders_out,
            dp_charged_today,
            trade_date,
            "gold",
            gold_sym,
            sell_q,
            gold_close,
            f"Gold rebalance above {gold_high*100:.0f}% band (weight {gold_weight*100:.1f}% -> {w_gold*100:.0f}%)",
            cfg,
        )
        gold_qty = gold_target

    # 3. Momentum buys to fill remaining slots up to n_stocks
    kept_syms = {h["symbol"] for h in kept_holdings}
    slots_needed = n_stocks - len(kept_holdings)
    kept_value = sum(
        int(h["qty"]) * _resolve_price(h["symbol"], all_prices, state, float(h.get("avg_cost", 0.0)))
        for h in kept_holdings
    )
    base_slot = (w_mom * nav) / n_stocks
    mom_budget = max(0.0, w_mom * nav - kept_value)
    slot = min(base_slot, mom_budget / slots_needed) if slots_needed > 0 else 0.0

    if slots_needed > 0 and slot > 0:
        bought = 0
        for sym in ranked_symbols:
            if bought >= slots_needed:
                break
            if sym in kept_syms:
                continue
            close_px = float(all_prices.get(sym, 0.0))
            if close_px <= 0:
                continue
            buy_px = execution_price(close_px, "BUY", "momentum", cfg["slippage"])
            if close_px > max_px_ratio * slot:
                continue

            # If held in dividend sleeve, force-exit dividend holding before buying into momentum
            div_h = next(
                (h for h in list(state.get("holdings", [])) if h["sleeve"] == "div" and h["symbol"] == sym),
                None,
            )
            if div_h is not None:
                _execute_sell(
                    state,
                    trades_out,
                    orders_out,
                    dp_charged_today,
                    trade_date,
                    "div",
                    sym,
                    int(div_h["qty"]),
                    close_px,
                    f"Dividend force-exit on momentum entry (rank {rank_map[sym]})",
                    cfg,
                )
                pend = [p for p in state.get("pending_div_trades", []) if p.get("symbol") == sym]
                if pend:
                    processed = set(state.get("processed_div_events", []))
                    for p in pend:
                        processed.add(f"{sym}:{p['ex_date']}:SELL")
                    state["processed_div_events"] = sorted(processed)

            qty = int(math.floor(slot / buy_px))
            if qty == 0 and buy_px <= max_px_ratio * slot:
                qty = 1
            afford = max_affordable_qty(state["cash"], close_px, "momentum", cfg["costs"], cfg["slippage"])
            qty = min(qty, afford)
            if qty <= 0:
                continue

            rk = rank_map[sym]
            m0_pct = ranking["m0_map"][sym] * 100.0
            reason = (
                f"Initial momentum buy (rank {rk}, M0 {m0_pct:+.1f}%)"
                if is_init
                else f"Monthly momentum buy (rank {rk}, M0 {m0_pct:+.1f}%)"
            )
            _execute_buy(
                state,
                trades_out,
                orders_out,
                trade_date,
                "momentum",
                sym,
                qty,
                close_px,
                reason,
                cfg,
            )
            kept_syms.add(sym)
            bought += 1

    # 4. Gold buy (if below band or initial setup)
    if gold_target is not None and gold_qty < gold_target:
        desired_q = gold_target - gold_qty
        afford_q = max_affordable_qty(state["cash"], gold_close, "gold", cfg["costs"], cfg["slippage"])
        buy_q = min(desired_q, afford_q)
        if buy_q > 0:
            reason = (
                f"Initial gold allocation ({w_gold*100:.0f}% target)"
                if is_init
                else f"Gold rebalance below {gold_low*100:.0f}% band (weight {gold_weight*100:.1f}% -> {w_gold*100:.0f}%)"
            )
            _execute_buy(
                state,
                trades_out,
                orders_out,
                trade_date,
                "gold",
                gold_sym,
                buy_q,
                gold_close,
                reason,
                cfg,
            )

    state["last_rebalance_month"] = trade_date[:7]
    assert state["cash"] >= -1e-6, f"Cash went negative: {state['cash']}"
    return {
        "trades": trades_out,
        "orders": orders_out,
    }


def create_initial_state(
    cfg: Mapping[str, Any],
    start_date: str,
    nifty_start: float,
) -> dict[str, Any]:
    """Create a fresh paper-trading state dict prior to initial portfolio deployment."""
    return {
        "mode": cfg.get("mode", "PAPER"),
        "start_date": start_date,
        "start_capital": float(cfg["starting_capital"]),
        "nifty_start": float(nifty_start),
        "cash": float(cfg["starting_capital"]),
        "holdings": [],
        "pending_div_trades": [],
        "processed_div_events": [],
        "last_rebalance_month": "",
        "last_prices": {},
        "last_updated_ist": "",
    }


def deep_copy_state(state: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(state))
