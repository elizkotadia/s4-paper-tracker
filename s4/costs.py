"""Execution pricing, slippage, and April 2026 India delivery transaction costs."""

from __future__ import annotations

import math
from typing import Mapping


def buy_charge_rate(costs_cfg: Mapping[str, float]) -> float:
    """Return total statutory buy-side charge rate as a fraction of gross trade value."""
    txn_sebi = float(costs_cfg["nse_txn"]) + float(costs_cfg["sebi"])
    gst = float(costs_cfg["gst_rate"]) * txn_sebi
    return float(costs_cfg["stt_buy"]) + float(costs_cfg["stamp_buy"]) + txn_sebi + gst


def sell_charge_rate(costs_cfg: Mapping[str, float]) -> float:
    """Return total statutory sell-side charge rate as a fraction of gross trade value."""
    txn_sebi = float(costs_cfg["nse_txn"]) + float(costs_cfg["sebi"])
    gst = float(costs_cfg["gst_rate"]) * txn_sebi
    return float(costs_cfg["stt_sell"]) + txn_sebi + gst


def execution_price(
    close_price: float,
    side: str,
    sleeve: str,
    slippage_cfg: Mapping[str, float],
) -> float:
    """Compute paper execution fill price by applying sleeve slippage to close price."""
    if close_price <= 0:
        raise ValueError(f"close_price must be positive, got {close_price}")
    side_u = side.upper()
    if sleeve not in slippage_cfg:
        raise KeyError(f"Unknown sleeve for slippage: {sleeve}")
    slip = float(slippage_cfg[sleeve])
    if side_u == "BUY":
        return float(close_price) * (1.0 + slip)
    if side_u == "SELL":
        return float(close_price) * (1.0 - slip)
    raise ValueError(f"Invalid side: {side}")


def calculate_trade(
    side: str,
    sleeve: str,
    qty: int,
    close_price: float,
    costs_cfg: Mapping[str, float],
    slippage_cfg: Mapping[str, float],
    apply_dp: bool = True,
) -> dict[str, float]:
    """Compute execution price, gross value, statutory charges, DP fee, and net cash impact."""
    if qty <= 0:
        raise ValueError(f"qty must be positive, got {qty}")
    side_u = side.upper()
    px = execution_price(close_price, side_u, sleeve, slippage_cfg)
    gross_val = float(qty) * px
    if side_u == "BUY":
        charges = gross_val * buy_charge_rate(costs_cfg)
        dp_charge = 0.0
        net_val = gross_val + charges
    elif side_u == "SELL":
        charges = gross_val * sell_charge_rate(costs_cfg)
        dp_charge = float(costs_cfg["dp_charge_per_sell"]) if apply_dp else 0.0
        net_val = gross_val - charges - dp_charge
    else:
        raise ValueError(f"Invalid side: {side}")

    return {
        "price": round(px, 4),
        "gross_val": round(gross_val, 2),
        "charges": round(charges, 2),
        "dp_charge": round(dp_charge, 2),
        "net_val": round(net_val, 2),
        # Unrounded cash delta helps avoid penny drift while logging clean 2-decimal ledger values
        "raw_price": px,
        "raw_gross_val": gross_val,
        "raw_charges": charges,
        "raw_dp_charge": dp_charge,
        "raw_net_val": net_val,
    }


def max_affordable_qty(
    cash: float,
    close_price: float,
    sleeve: str,
    costs_cfg: Mapping[str, float],
    slippage_cfg: Mapping[str, float],
) -> int:
    """Return the largest whole integer share quantity affordable without negative cash."""
    if cash <= 0 or close_price <= 0:
        return 0
    px = execution_price(close_price, "BUY", sleeve, slippage_cfg)
    unit_total = px * (1.0 + buy_charge_rate(costs_cfg))
    if unit_total <= 0:
        return 0
    return max(0, int(math.floor(cash / unit_total)))
