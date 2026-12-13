"""Offline unit tests for s4.costs."""

import json
from pathlib import Path

import pytest

from s4.costs import (
    buy_charge_rate,
    calculate_trade,
    execution_price,
    max_affordable_qty,
    sell_charge_rate,
)


@pytest.fixture
def cfg():
    return json.loads(Path("config.json").read_text(encoding="utf-8"))


def test_charge_rates_apr_2026(cfg):
    costs = cfg["costs"]
    expected_txn_sebi = 0.0000297 + 0.000001
    expected_gst = 0.18 * expected_txn_sebi
    expected_buy = 0.001 + 0.00015 + expected_txn_sebi + expected_gst
    expected_sell = 0.001 + expected_txn_sebi + expected_gst

    assert buy_charge_rate(costs) == pytest.approx(expected_buy, rel=1e-12)
    assert sell_charge_rate(costs) == pytest.approx(expected_sell, rel=1e-12)


def test_slippage_and_trade_math(cfg):
    costs = cfg["costs"]
    slip = cfg["slippage"]

    # Momentum BUY: 15 bps slippage, no DP
    px_buy = execution_price(1000.0, "BUY", "momentum", slip)
    assert px_buy == pytest.approx(1001.5)
    t_buy = calculate_trade("BUY", "momentum", 10, 1000.0, costs, slip)
    assert t_buy["gross_val"] == pytest.approx(10015.0)
    assert t_buy["dp_charge"] == 0.0
    expected_buy_charges = round(10015.0 * buy_charge_rate(costs), 2)
    assert t_buy["charges"] == expected_buy_charges
    assert t_buy["net_val"] == pytest.approx(round(10015.0 + 10015.0 * buy_charge_rate(costs), 2))

    # Dividend SELL: 30 bps slippage, DP Rs 15.93 applied
    px_sell = execution_price(500.0, "SELL", "div", slip)
    assert px_sell == pytest.approx(498.5)
    t_sell = calculate_trade("SELL", "div", 20, 500.0, costs, slip, apply_dp=True)
    assert t_sell["gross_val"] == pytest.approx(9970.0)
    assert t_sell["dp_charge"] == pytest.approx(15.93)
    expected_sell_charges = round(9970.0 * sell_charge_rate(costs), 2)
    assert t_sell["charges"] == expected_sell_charges
    assert t_sell["net_val"] == pytest.approx(
        round(9970.0 - 9970.0 * sell_charge_rate(costs) - 15.93, 2)
    )

    # Same-day second sell of same symbol has apply_dp=False
    t_sell_no_dp = calculate_trade("SELL", "div", 5, 500.0, costs, slip, apply_dp=False)
    assert t_sell_no_dp["dp_charge"] == 0.0


def test_max_affordable_qty_never_exceeds_cash(cfg):
    costs = cfg["costs"]
    slip = cfg["slippage"]
    cash = 10000.0
    q = max_affordable_qty(cash, 999.0, "momentum", costs, slip)
    assert isinstance(q, int) and q > 0
    trade = calculate_trade("BUY", "momentum", q, 999.0, costs, slip)
    assert trade["raw_net_val"] <= cash
    trade_plus_one = calculate_trade("BUY", "momentum", q + 1, 999.0, costs, slip)
    assert trade_plus_one["raw_net_val"] > cash
