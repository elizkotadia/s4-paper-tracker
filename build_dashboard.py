"""Generate self-contained static HTML dashboard in docs/index.html."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from s4.ledger import load_nav_history, load_next_orders, load_state, load_trades

IST = ZoneInfo("Asia/Kolkata")


def _compute_monthly_returns(nav_df: pd.DataFrame, start_capital: float) -> list[dict[str, Any]]:
    """Build Year x Jan..Dec percentage returns table from daily NAV history."""
    if nav_df.empty:
        return []
    df = nav_df.copy()
    df["dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("dt")
    df["ym"] = df["dt"].dt.to_period("M")

    month_end_nav = df.groupby("ym")["nav"].last().astype(float)
    periods = list(month_end_nav.index)
    monthly_ret: dict[tuple[int, int], float] = {}

    prev_nav = float(start_capital)
    for p in periods:
        cur_nav = float(month_end_nav[p])
        ret_pct = ((cur_nav / prev_nav) - 1.0) * 100.0 if prev_nav > 0 else 0.0
        monthly_ret[(p.year, p.month)] = round(ret_pct, 2)
        prev_nav = cur_nav

    years = sorted({yr for yr, _ in monthly_ret.keys()}, reverse=True)
    rows: list[dict[str, Any]] = []
    for yr in years:
        months_map: dict[str, float | None] = {}
        ytd_factor = 1.0
        has_any = False
        for m in range(1, 13):
            val = monthly_ret.get((yr, m))
            months_map[str(m)] = val
            if val is not None:
                ytd_factor *= 1.0 + val / 100.0
                has_any = True
        rows.append(
            {
                "year": yr,
                "months": months_map,
                "ytd": round((ytd_factor - 1.0) * 100.0, 2) if has_any else None,
            }
        )
    return rows


def build_dashboard_payload(base_dir: str | Path = ".") -> dict[str, Any]:
    """Collect state, NAV history, trades, and next orders into a dashboard JSON dict."""
    root = Path(base_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    data_dir = root / "data"

    state = load_state(data_dir) or {}
    nav_df = load_nav_history(data_dir)
    trades_df = load_trades(data_dir)
    next_orders = load_next_orders(data_dir) or {
        "generated_at_ist": "",
        "for_date": "",
        "orders": [],
        "notes": "No orders file generated yet.",
    }

    start_capital = float(state.get("start_capital") or cfg.get("starting_capital", 200000.0))
    last_prices = {str(k): float(v) for k, v in state.get("last_prices", {}).items()}

    if not nav_df.empty:
        latest_row = nav_df.iloc[-1]
        current_nav = float(latest_row["nav"])
        cash = float(latest_row["cash"])
        mom_val = float(latest_row["momentum_val"])
        gold_val = float(latest_row["gold_val"])
        div_val = float(latest_row["div_val"])
        latest_nifty = float(latest_row["nifty_norm"])
        max_dd = float(nav_df["drawdown_pct"].astype(float).min())
        as_of_date = str(latest_row["date"])
    else:
        cash = float(state.get("cash", start_capital))
        mom_val = 0.0
        gold_val = 0.0
        div_val = 0.0
        for h in state.get("holdings", []):
            px = float(last_prices.get(h["symbol"], h.get("avg_cost", 0.0)))
            v = int(h["qty"]) * px
            if h["sleeve"] == "momentum":
                mom_val += v
            elif h["sleeve"] == "gold":
                gold_val += v
            elif h["sleeve"] == "div":
                div_val += v
        current_nav = cash + mom_val + gold_val + div_val
        latest_nifty = start_capital
        max_dd = 0.0
        as_of_date = str(state.get("start_date") or cfg.get("start_date") or "")

    total_ret_rs = current_nav - start_capital
    total_ret_pct = ((current_nav / start_capital) - 1.0) * 100.0 if start_capital > 0 else 0.0
    nifty_ret_pct = ((latest_nifty / start_capital) - 1.0) * 100.0 if start_capital > 0 else 0.0

    total_charges = float(trades_df["charges"].astype(float).sum()) if not trades_df.empty else 0.0
    total_dp = float(trades_df["dp_charge"].astype(float).sum()) if not trades_df.empty else 0.0
    total_costs = total_charges + total_dp

    holdings_rows: list[dict[str, Any]] = []
    for h in state.get("holdings", []):
        sym = str(h["symbol"])
        qty = int(h["qty"])
        avg_cost = float(h.get("avg_cost", 0.0))
        last_px = float(last_prices.get(sym, avg_cost))
        val = qty * last_px
        cost_basis = qty * avg_cost
        pnl_rs = val - cost_basis
        pnl_pct = ((last_px / avg_cost) - 1.0) * 100.0 if avg_cost > 0 else 0.0
        wt_pct = (val / current_nav) * 100.0 if current_nav > 0 else 0.0
        holdings_rows.append(
            {
                "sleeve": str(h["sleeve"]),
                "symbol": sym,
                "qty": qty,
                "entry_date": str(h.get("entry_date", "")),
                "avg_cost": round(avg_cost, 2),
                "last_price": round(last_px, 2),
                "value": round(val, 2),
                "pnl_rs": round(pnl_rs, 2),
                "pnl_pct": round(pnl_pct, 2),
                "weight_pct": round(wt_pct, 2),
            }
        )
    sleeve_order = {"momentum": 0, "gold": 1, "div": 2}
    holdings_rows.sort(key=lambda r: (sleeve_order.get(r["sleeve"], 9), -r["value"], r["symbol"]))

    recent_trades: list[dict[str, Any]] = []
    if not trades_df.empty:
        tail = trades_df.tail(50).iloc[::-1]
        for _, r in tail.iterrows():
            recent_trades.append(
                {
                    "date": str(r["date"]),
                    "sleeve": str(r["sleeve"]),
                    "side": str(r["side"]),
                    "symbol": str(r["symbol"]),
                    "qty": int(r["qty"]),
                    "price": round(float(r["price"]), 2),
                    "gross_val": round(float(r["gross_val"]), 2),
                    "charges": round(float(r["charges"]), 2),
                    "dp_charge": round(float(r["dp_charge"]), 2),
                    "net_val": round(float(r["net_val"]), 2),
                    "reason": str(r["reason"]),
                }
            )

    equity_curve = {
        "dates": [str(x) for x in nav_df["date"].tolist()] if not nav_df.empty else ([as_of_date] if as_of_date else []),
        "s4_nav": [round(float(x), 2) for x in nav_df["nav"].tolist()] if not nav_df.empty else [round(current_nav, 2)],
        "nifty_norm": [round(float(x), 2) for x in nav_df["nifty_norm"].tolist()] if not nav_df.empty else [round(latest_nifty, 2)],
        "drawdown_pct": [round(float(x), 2) for x in nav_df["drawdown_pct"].tolist()] if not nav_df.empty else [0.0],
    }

    last_updated_ist = str(state.get("last_updated_ist") or "").strip()
    if not last_updated_ist:
        last_updated_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    return {
        "mode": str(cfg.get("mode", "PAPER")),
        "as_of_date": as_of_date,
        "last_updated_ist": last_updated_ist,
        "start_date": str(state.get("start_date") or cfg.get("start_date") or ""),
        "last_rebalance_month": str(state.get("last_rebalance_month") or ""),
        "nifty_start": float(state.get("nifty_start") or 0.0),
        "kpis": {
            "current_nav": round(current_nav, 2),
            "start_capital": round(start_capital, 2),
            "total_return_rs": round(total_ret_rs, 2),
            "total_return_pct": round(total_ret_pct, 2),
            "nifty_return_pct": round(nifty_ret_pct, 2),
            "alpha_pct": round(total_ret_pct - nifty_ret_pct, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "cash": round(cash, 2),
            "cash_pct": round((cash / current_nav) * 100.0 if current_nav > 0 else 0.0, 2),
            "total_charges": round(total_charges, 2),
            "total_dp": round(total_dp, 2),
            "total_costs_and_dp": round(total_costs, 2),
        },
        "sleeves": {
            "momentum_val": round(mom_val, 2),
            "momentum_pct": round((mom_val / current_nav) * 100.0 if current_nav > 0 else 0.0, 2),
            "gold_val": round(gold_val, 2),
            "gold_pct": round((gold_val / current_nav) * 100.0 if current_nav > 0 else 0.0, 2),
            "div_val": round(div_val, 2),
            "div_pct": round((div_val / current_nav) * 100.0 if current_nav > 0 else 0.0, 2),
            "cash_val": round(cash, 2),
            "cash_pct": round((cash / current_nav) * 100.0 if current_nav > 0 else 0.0, 2),
        },
        "equity_curve": equity_curve,
        "next_orders": next_orders,
        "holdings": holdings_rows,
        "monthly_returns": _compute_monthly_returns(nav_df, start_capital),
        "recent_trades": recent_trades,
        "config_summary": {
            "n_stocks": cfg.get("n_stocks", 10),
            "keep_rank": cfg.get("keep_rank", 20),
            "universe_size": cfg.get("universe_size", 200),
            "gold_band": cfg.get("gold_band", [0.15, 0.25]),
            "div_yield_min": cfg.get("div_yield_min", 0.03),
            "div_buy_offset": cfg.get("div_buy_offset", 5),
            "div_sell_offset": cfg.get("div_sell_offset", 1),
            "div_min_ticket": cfg.get("div_min_ticket", 5000),
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>S4 Paper-Trading Tracker</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #f4f6f9;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #1d4ed8;
      --accent-soft: #dbeafe;
      --green: #15803d;
      --green-bg: #dcfce7;
      --red: #b91c1c;
      --red-bg: #fee2e2;
      --amber: #b45309;
      --amber-bg: #fef3c7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }
    .wrap {
      max-width: 1200px;
      margin: 0 auto;
      padding: 20px 16px 48px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 20px;
    }
    .title-row {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    h1 {
      font-size: 1.45rem;
      margin: 0;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      background: var(--amber-bg);
      color: var(--amber);
      border: 1px solid #fcd34d;
    }
    .meta {
      font-size: 0.84rem;
      color: var(--muted);
    }
    .header-right {
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 6px;
    }
    .header-controls {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    .btn-refresh {
      background: var(--accent);
      color: #ffffff;
      border: 1px solid var(--accent);
      border-radius: 8px;
      padding: 7px 13px;
      font-size: 0.84rem;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
      transition: background 0.15s ease, opacity 0.15s ease;
    }
    .btn-refresh:hover:not(:disabled) {
      background: #1e40af;
      border-color: #1e40af;
    }
    .btn-refresh:disabled {
      opacity: 0.65;
      cursor: not-allowed;
    }
    .btn-refresh .spin-icon {
      width: 14px;
      height: 14px;
      flex-shrink: 0;
    }
    .btn-refresh.loading .spin-icon {
      animation: s4-spin 0.85s linear infinite;
    }
    @keyframes s4-spin {
      to { transform: rotate(360deg); }
    }
    .auto-toggle {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 0.78rem;
      color: var(--muted);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 9px;
      cursor: pointer;
      user-select: none;
    }
    .auto-toggle input {
      margin: 0;
      cursor: pointer;
    }
    .header-meta-row {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
      justify-content: flex-end;
      font-size: 0.82rem;
      color: var(--muted);
    }
    .eod-link {
      color: var(--accent);
      text-decoration: none;
      font-weight: 500;
    }
    .eod-link:hover {
      text-decoration: underline;
    }
    .live-status {
      font-size: 0.79rem;
      color: var(--muted);
      text-align: right;
      min-height: 1.1em;
    }
    .live-status.is-live { color: var(--green); }
    .live-status.is-warn { color: var(--amber); }
    .live-status.is-error { color: var(--red); }
    .badge-live {
      display: inline-block;
      margin-left: 6px;
      padding: 1px 6px;
      border-radius: 999px;
      font-size: 0.65rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      background: var(--green-bg);
      color: var(--green);
      border: 1px solid #86efac;
      vertical-align: middle;
    }
    .badge-closed {
      display: inline-block;
      margin-left: 6px;
      padding: 1px 6px;
      border-radius: 999px;
      font-size: 0.65rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      background: var(--amber-bg);
      color: var(--amber);
      border: 1px solid #fcd34d;
      vertical-align: middle;
    }
    .tag-saved {
      display: inline-block;
      margin-left: 5px;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.66rem;
      font-weight: 600;
      text-transform: uppercase;
      background: #f1f5f9;
      color: var(--muted);
      border: 1px solid var(--border);
      vertical-align: middle;
    }
    @media (max-width: 680px) {
      .header-right {
        width: 100%;
        align-items: flex-start;
      }
      .header-controls,
      .header-meta-row {
        justify-content: flex-start;
      }
      .live-status {
        text-align: left;
      }
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .kpi-val {
      font-size: 1.35rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
      font-size: 0.8rem;
      color: var(--muted);
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }
    .pos { color: var(--green); }
    .neg { color: var(--red); }
    .section { margin-bottom: 18px; }
    .section h2 {
      font-size: 1.02rem;
      margin: 0 0 12px;
      font-weight: 650;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .sleeve-bars {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 10px;
      margin-top: 10px;
    }
    .sleeve-pill {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 0.86rem;
    }
    .sleeve-pill strong { display: block; font-size: 1rem; margin-top: 2px; }
    .chart-box {
      position: relative;
      height: 300px;
      width: 100%;
    }
    .status-ok {
      padding: 12px 14px;
      border-radius: 8px;
      background: var(--green-bg);
      color: var(--green);
      font-weight: 600;
      font-size: 0.92rem;
      border: 1px solid #86efac;
    }
    .table-wrap {
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
      font-variant-numeric: tabular-nums;
    }
    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }
    th {
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      background: #f8fafc;
    }
    td.num, th.num { text-align: right; }
    tr:last-child td { border-bottom: none; }
    .tag {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 5px;
      font-size: 0.73rem;
      font-weight: 600;
      text-transform: uppercase;
    }
    .tag-momentum { background: var(--accent-soft); color: var(--accent); }
    .tag-gold { background: var(--amber-bg); color: var(--amber); }
    .tag-div { background: #ede9fe; color: #6d28d9; }
    .tag-buy { background: var(--green-bg); color: var(--green); }
    .tag-sell { background: var(--red-bg); color: var(--red); }
    details.rules summary {
      cursor: pointer;
      font-weight: 650;
      font-size: 1rem;
      list-style: none;
    }
    details.rules summary::-webkit-details-marker { display: none; }
    details.rules ul {
      margin: 12px 0 0;
      padding-left: 18px;
      font-size: 0.88rem;
      color: #334155;
    }
    details.rules li { margin-bottom: 6px; }
    footer {
      margin-top: 24px;
      text-align: center;
      font-size: 0.78rem;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <div class="title-row">
          <h1>S4 Paper-Trading Tracker</h1>
          <span class="badge" id="mode-badge">PAPER TRADING</span>
        </div>
        <div class="meta" id="meta-line">Loading...</div>
      </div>
      <div class="header-right">
        <div class="header-controls">
          <button type="button" class="btn-refresh" id="refresh-live-btn">
            <svg class="spin-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M21 12a9 9 0 1 1-2.64-6.36" />
              <polyline points="21 3 21 9 15 9" />
            </svg>
            <span id="refresh-btn-label">Refresh Live Prices</span>
          </button>
          <label class="auto-toggle" title="Auto-refresh every 60s while this tab is visible">
            <input type="checkbox" id="auto-refresh-toggle" />
            <span>Auto 60s</span>
          </label>
        </div>
        <div class="header-meta-row">
          <span class="meta" id="updated-line"></span>
          <span aria-hidden="true">·</span>
          <a class="eod-link" href="https://github.com/elizkotadia/s4-paper-tracker/actions/workflows/s4-tracker.yml" target="_blank" rel="noopener noreferrer">Run EOD snapshot (GitHub Actions)</a>
        </div>
        <div class="live-status" id="live-status" role="status" aria-live="polite"></div>
      </div>
    </header>

    <div class="kpi-grid" id="kpi-grid"></div>

    <div class="card section">
      <h2>Sleeve Allocation</h2>
      <div class="sleeve-bars" id="sleeve-bars"></div>
    </div>

    <div class="card section">
      <h2>
        <span>Equity Curve: S4 vs Nifty 50 (Normalized)</span>
        <span class="meta" id="curve-meta"></span>
      </h2>
      <div class="chart-box">
        <canvas id="equityChart"></canvas>
      </div>
    </div>

    <div class="card section">
      <h2>
        <span>Next Action / Latest Execution</span>
        <span class="meta" id="next-action-meta"></span>
      </h2>
      <div id="next-action-body"></div>
    </div>

    <div class="card section">
      <h2>
        <span>Current Holdings</span>
        <span class="meta" id="holdings-count"></span>
      </h2>
      <div class="table-wrap" id="holdings-wrap"></div>
    </div>

    <div class="card section">
      <h2>Monthly Returns (%)</h2>
      <div class="table-wrap" id="monthly-wrap"></div>
    </div>

    <div class="card section">
      <h2>
        <span>Recent Trades (Last 50)</span>
        <span class="meta" id="trades-count"></span>
      </h2>
      <div class="table-wrap" id="trades-wrap"></div>
    </div>

    <div class="card section">
      <details class="rules">
        <summary>Strategy Rules (Click to expand)</summary>
        <ul id="rules-list"></ul>
      </details>
    </div>

    <footer>
      Simulated paper-trading tracker for Strategy S4. Not investment advice.
    </footer>
  </div>

  <script id="s4-data" type="application/json">__S4_JSON_PAYLOAD__</script>
  <script>
    (function () {
      const data = JSON.parse(document.getElementById("s4-data").textContent);

      const RAW_STATE_URL = "https://raw.githubusercontent.com/elizkotadia/s4-paper-tracker/main/data/state.json";
      const RAW_NAV_URL = "https://raw.githubusercontent.com/elizkotadia/s4-paper-tracker/main/data/nav_history.csv";
      const MC_EQUITY_BASE = "https://priceapi.moneycontrol.com/pricefeed/nse/equitycash/";
      const MC_NIFTY_URL = "https://priceapi.moneycontrol.com/pricefeed/notapplicable/inidicesindia/in%3BNSX";
      const MC_SUGGEST_BASE = "https://www.moneycontrol.com/mccode/common/autosuggestion_solr.php?classic=true&type=1&format=json&query=";
      const SC_CACHE_KEY = "s4_mc_sc_ids_v1";
      const DEFAULT_SC_IDS = {
        CUPID: "CR02",
        ATHERENERG: "AEL10",
        MTARTECH: "MT14",
        LAURUSLABS: "LL06",
        WELCORP: "WGS",
        HFCL: "HFC",
        ACUTAAS: "AO05",
        SYRMA: "SST07",
        MCX: "MCE",
        DIVISLAB: "DL03",
        GOLDBEES: "GBE",
      };

      const escapeHtml = (val) => String(val ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
      const safeClass = (val) => String(val ?? "").toLowerCase().replace(/[^a-z0-9_-]/g, "");

      const inr = (v) => "Rs " + Number(v).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      const pct = (v, signed = true) => {
        const n = Number(v);
        const s = signed && n > 0 ? "+" : "";
        return s + n.toFixed(2) + "%";
      };
      const cls = (v) => (Number(v) > 0 ? "pos" : Number(v) < 0 ? "neg" : "");

      const parseNum = (val) => {
        if (val === null || val === undefined || val === "") return NaN;
        const n = Number(String(val).replace(/,/g, "").trim());
        return Number.isFinite(n) ? n : NaN;
      };

      const loadScIdCache = () => {
        const merged = Object.assign({}, DEFAULT_SC_IDS);
        try {
          const raw = localStorage.getItem(SC_CACHE_KEY);
          if (raw) {
            const parsed = JSON.parse(raw);
            if (parsed && typeof parsed === "object") {
              Object.keys(parsed).forEach((k) => {
                if (typeof parsed[k] === "string" && parsed[k]) {
                  merged[k.toUpperCase()] = parsed[k];
                }
              });
            }
          }
        } catch (_) {}
        return merged;
      };

      const saveScIdCache = (cache) => {
        try {
          localStorage.setItem(SC_CACHE_KEY, JSON.stringify(cache));
        } catch (_) {}
      };

      const renderMeta = (startDate, asOfDate, lastRebalance, lastUpdatedIst) => {
        document.getElementById("meta-line").textContent =
          "Start: " + (startDate || "-") +
          " | Market As-Of: " + (asOfDate || "-") +
          " | Last Rebalance: " + (lastRebalance || "-");
        document.getElementById("updated-line").textContent =
          "Last updated: " + (lastUpdatedIst || "-");
      };

      const renderKpis = (k, liveState) => {
        const isLive = Boolean(liveState && liveState.isLive);
        const marketOpen = Boolean(liveState && liveState.marketOpen);
        const navBadge = isLive
          ? (marketOpen ? ' <span class="badge-live">LIVE</span>' : ' <span class="badge-closed">CLOSED</span>')
          : "";
        const navSubSuffix = isLive ? (marketOpen ? " · Intraday" : " · Last traded") : "";
        const kpis = [
          {
            labelHtml: "Current NAV" + navBadge,
            val: inr(k.current_nav),
            sub: "Start: " + inr(k.start_capital) + navSubSuffix,
            c: "",
          },
          {
            labelHtml: "Total Return %",
            val: pct(k.total_return_pct),
            sub: inr(k.total_return_rs) + " | Nifty: " + pct(k.nifty_return_pct),
            c: cls(k.total_return_pct),
          },
          {
            labelHtml: "Max Drawdown %",
            val: pct(k.max_drawdown_pct, false),
            sub: "Peak-to-trough closing NAV",
            c: k.max_drawdown_pct < 0 ? "neg" : "",
          },
          {
            labelHtml: "Cash",
            val: inr(k.cash),
            sub: Number(k.cash_pct).toFixed(2) + "% of NAV (15% div reserve)",
            c: "",
          },
          {
            labelHtml: "Total Costs &amp; DP",
            val: inr(k.total_costs_and_dp),
            sub: "Statutory: " + inr(k.total_charges) + " | DP: " + inr(k.total_dp),
            c: "",
          },
        ];
        document.getElementById("kpi-grid").innerHTML = kpis.map((item) =>
          '<div class="card">' +
            '<div class="kpi-label">' + item.labelHtml + '</div>' +
            '<div class="kpi-val ' + safeClass(item.c) + '">' + escapeHtml(item.val) + '</div>' +
            '<div class="kpi-sub">' + escapeHtml(item.sub) + '</div>' +
          '</div>'
        ).join("");
      };

      const renderSleeves = (s) => {
        document.getElementById("sleeve-bars").innerHTML = [
          { name: "Momentum (Target 65%)", val: s.momentum_val, p: s.momentum_pct },
          { name: "Gold ETF (Target 20%)", val: s.gold_val, p: s.gold_pct },
          { name: "Dividend Sleeve", val: s.div_val, p: s.div_pct },
          { name: "Cash Reserve (Target 15%)", val: s.cash_val, p: s.cash_pct },
        ].map((x) =>
          '<div class="sleeve-pill">' +
            '<div class="meta">' + escapeHtml(x.name) + '</div>' +
            '<strong>' + escapeHtml(inr(x.val) + ' (' + Number(x.p).toFixed(1) + '%)') + '</strong>' +
          '</div>'
        ).join("");
      };

      const renderHoldings = (hRows, isLiveMode) => {
        document.getElementById("holdings-count").textContent =
          hRows.length + " position(s)" + (isLiveMode ? " · Live" : "");
        if (hRows.length === 0) {
          document.getElementById("holdings-wrap").innerHTML = '<div class="meta">No open holdings.</div>';
          return;
        }
        const priceHeader = isLiveMode ? "Live Price" : "Last Price";
        const dayHeader = isLiveMode ? '<th class="num">Day %</th>' : "";
        document.getElementById("holdings-wrap").innerHTML =
          '<table><thead><tr>' +
          '<th>Sleeve</th><th>Symbol</th><th class="num">Qty</th><th class="num">Avg Cost</th>' +
          '<th class="num">' + priceHeader + '</th>' + dayHeader +
          '<th class="num">Value</th><th class="num">P&amp;L (Rs)</th>' +
          '<th class="num">P&amp;L (%)</th><th class="num">Weight</th>' +
          '</tr></thead><tbody>' +
          hRows.map((r) => {
            const savedBadge = (isLiveMode && r.is_saved) ? '<span class="tag-saved">saved</span>' : "";
            const dayCell = isLiveMode
              ? (r.day_pct !== null && r.day_pct !== undefined && Number.isFinite(Number(r.day_pct))
                  ? '<td class="num ' + cls(r.day_pct) + '">' + escapeHtml(pct(r.day_pct)) + '</td>'
                  : '<td class="num meta">-</td>')
              : "";
            return '<tr>' +
              '<td><span class="tag tag-' + safeClass(r.sleeve) + '">' + escapeHtml(r.sleeve) + '</span></td>' +
              '<td><strong>' + escapeHtml(r.symbol) + '</strong></td>' +
              '<td class="num">' + escapeHtml(r.qty) + '</td>' +
              '<td class="num">' + escapeHtml(inr(r.avg_cost)) + '</td>' +
              '<td class="num">' + escapeHtml(inr(r.last_price)) + savedBadge + '</td>' +
              dayCell +
              '<td class="num">' + escapeHtml(inr(r.value)) + '</td>' +
              '<td class="num ' + cls(r.pnl_rs) + '">' + escapeHtml(inr(r.pnl_rs)) + '</td>' +
              '<td class="num ' + cls(r.pnl_pct) + '">' + escapeHtml(pct(r.pnl_pct)) + '</td>' +
              '<td class="num">' + escapeHtml(Number(r.weight_pct).toFixed(2) + '%') + '</td>' +
            '</tr>';
          }).join("") +
          '</tbody></table>';
      };

      const cloneRow = (r) => Object.assign({}, r);
      const buildEmbeddedOfficialView = () => ({
        meta: {
          startDate: String(data.start_date || ""),
          asOfDate: String(data.as_of_date || ""),
          lastRebalanceMonth: String(data.last_rebalance_month || ""),
          lastUpdatedIst: String(data.last_updated_ist || ""),
        },
        kpis: Object.assign({}, data.kpis),
        sleeves: Object.assign({}, data.sleeves),
        holdings: (data.holdings || []).map(cloneRow),
      });
      let officialSavedView = buildEmbeddedOfficialView();

      const renderOfficialSavedView = (view) => {
        renderMeta(view.meta.startDate, view.meta.asOfDate, view.meta.lastRebalanceMonth, view.meta.lastUpdatedIst);
        renderKpis(view.kpis, { isLive: false, marketOpen: false });
        renderSleeves(view.sleeves);
        renderHoldings(view.holdings, false);
      };

      document.getElementById("mode-badge").textContent = (data.mode || "PAPER") + " TRADING";
      const k = data.kpis;
      renderOfficialSavedView(officialSavedView);

      // Equity Curve
      const eq = data.equity_curve;
      document.getElementById("curve-meta").textContent =
        eq.dates.length + " trading day(s) · Equity curve shows official EOD closes";
      if (typeof Chart !== "undefined" && eq.dates.length > 0) {
        const allVals = eq.s4_nav.concat(eq.nifty_norm);
        const minV = Math.min(...allVals);
        const maxV = Math.max(...allVals);
        const pad = Math.max((maxV - minV) * 0.15, k.start_capital * 0.01);
        const ptRadius = eq.dates.length <= 5 ? 5 : 1.5;

        new Chart(document.getElementById("equityChart"), {
          type: "line",
          data: {
            labels: eq.dates,
            datasets: [
              {
                label: "S4 Portfolio NAV",
                data: eq.s4_nav,
                borderColor: "#1d4ed8",
                backgroundColor: "rgba(29, 78, 216, 0.08)",
                borderWidth: 2.4,
                pointRadius: ptRadius,
                tension: 0.15,
                fill: true,
              },
              {
                label: "Nifty 50 (Normalized)",
                data: eq.nifty_norm,
                borderColor: "#64748b",
                borderDash: [5, 4],
                borderWidth: 1.8,
                pointRadius: ptRadius,
                tension: 0.15,
                fill: false,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            scales: {
              y: {
                suggestedMin: Math.floor(minV - pad),
                suggestedMax: Math.ceil(maxV + pad),
                ticks: {
                  callback: (val) => "Rs " + Number(val).toLocaleString("en-IN"),
                },
              },
            },
            plugins: {
              tooltip: {
                callbacks: {
                  label: (ctx) => ctx.dataset.label + ": " + inr(ctx.parsed.y),
                },
              },
            },
          },
        });
      }

      // Next Action panel
      const no = data.next_orders || {};
      const orders = no.orders || [];
      document.getElementById("next-action-meta").textContent =
        (no.for_date ? "For " + no.for_date : "") +
        (no.generated_at_ist ? " | Generated " + no.generated_at_ist : "");
      if (orders.length === 0) {
        document.getElementById("next-action-body").innerHTML =
          '<div class="status-ok">No orders today' +
          (no.notes ? " — " + escapeHtml(no.notes) : "") +
          "</div>";
      } else {
        document.getElementById("next-action-body").innerHTML =
          '<div class="table-wrap"><table><thead><tr>' +
          '<th>Side</th><th>Sleeve</th><th>Symbol</th><th class="num">Qty</th><th class="num">Approx Price</th><th>Reason</th>' +
          '</tr></thead><tbody>' +
          orders.map((o) =>
            '<tr>' +
              '<td><span class="tag tag-' + safeClass(o.side) + '">' + escapeHtml(o.side) + '</span></td>' +
              '<td><span class="tag tag-' + safeClass(o.sleeve) + '">' + escapeHtml(o.sleeve) + '</span></td>' +
              '<td><strong>' + escapeHtml(o.symbol) + '</strong></td>' +
              '<td class="num">' + escapeHtml(o.qty) + '</td>' +
              '<td class="num">' + escapeHtml(inr(o.approx_price)) + '</td>' +
              '<td>' + escapeHtml(o.reason || "") + '</td>' +
            '</tr>'
          ).join("") +
          '</tbody></table></div>';
      }

      // Holdings Table rendered via renderOfficialSavedView(officialSavedView) above

      // Monthly Returns Table
      const mRows = data.monthly_returns || [];
      const mNames = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
      if (mRows.length === 0) {
        document.getElementById("monthly-wrap").innerHTML = '<div class="meta">No monthly return rows yet.</div>';
      } else {
        document.getElementById("monthly-wrap").innerHTML =
          '<table><thead><tr><th>Year</th>' +
          mNames.map((m) => '<th class="num">' + m + '</th>').join("") +
          '<th class="num">YTD</th></tr></thead><tbody>' +
          mRows.map((row) =>
            '<tr><td><strong>' + escapeHtml(row.year) + '</strong></td>' +
            mNames.map((_, idx) => {
              const v = row.months[String(idx + 1)];
              if (v === null || v === undefined) return '<td class="num meta">-</td>';
              return '<td class="num ' + cls(v) + '">' + escapeHtml(pct(v)) + '</td>';
            }).join("") +
            '<td class="num ' + cls(row.ytd) + '"><strong>' + escapeHtml(row.ytd !== null ? pct(row.ytd) : "-") + '</strong></td></tr>'
          ).join("") +
          '</tbody></table>';
      }

      // Recent Trades Table
      const tRows = data.recent_trades || [];
      document.getElementById("trades-count").textContent = tRows.length + " trade(s)";
      if (tRows.length === 0) {
        document.getElementById("trades-wrap").innerHTML = '<div class="meta">No trades recorded yet.</div>';
      } else {
        document.getElementById("trades-wrap").innerHTML =
          '<table><thead><tr>' +
          '<th>Date</th><th>Sleeve</th><th>Side</th><th>Symbol</th><th class="num">Qty</th>' +
          '<th class="num">Price</th><th class="num">Gross</th><th class="num">Charges</th>' +
          '<th class="num">DP</th><th class="num">Net</th><th>Reason</th>' +
          '</tr></thead><tbody>' +
          tRows.map((t) =>
            '<tr>' +
              '<td>' + escapeHtml(t.date) + '</td>' +
              '<td><span class="tag tag-' + safeClass(t.sleeve) + '">' + escapeHtml(t.sleeve) + '</span></td>' +
              '<td><span class="tag tag-' + safeClass(t.side) + '">' + escapeHtml(t.side) + '</span></td>' +
              '<td><strong>' + escapeHtml(t.symbol) + '</strong></td>' +
              '<td class="num">' + escapeHtml(t.qty) + '</td>' +
              '<td class="num">' + escapeHtml(inr(t.price)) + '</td>' +
              '<td class="num">' + escapeHtml(inr(t.gross_val)) + '</td>' +
              '<td class="num">' + escapeHtml(inr(t.charges)) + '</td>' +
              '<td class="num">' + escapeHtml(inr(t.dp_charge)) + '</td>' +
              '<td class="num">' + escapeHtml(inr(t.net_val)) + '</td>' +
              '<td>' + escapeHtml(t.reason) + '</td>' +
            '</tr>'
          ).join("") +
          '</tbody></table>';
      }

      // Rules list
      const cfg = data.config_summary || {};
      document.getElementById("rules-list").innerHTML = [
        "<strong>Momentum Sleeve (65%):</strong> Top-" + escapeHtml(cfg.universe_size) + " Nifty 500 stocks by 126-day rupee turnover (excluding ETFs and stocks with &lt;200 valid days or &gt;40% daily jump), ranked by 252-day return (M0). Rebalances only on the 1st trading day of each month: holds top " + escapeHtml(cfg.n_stocks) + ", keeps existing holdings up to rank " + escapeHtml(cfg.keep_rank) + " without trimming/topping up, exits rank &gt;" + escapeHtml(cfg.keep_rank) + ", and fills empty slots with unowned top-ranked stocks (15 bps slippage).",
        "<strong>Gold Sleeve (20%):</strong> Holds GOLDBEES.NS. On monthly rebalance, holds steady if weight is within " + escapeHtml(Math.round(cfg.gold_band[0] * 100)) + "%–" + escapeHtml(Math.round(cfg.gold_band[1] * 100)) + "%, otherwise rebalances back to 20% (15 bps slippage).",
        "<strong>Cash / Dividend Sleeve (15%):</strong> Keeps ~15% cash reserve and enters upcoming universe dividends with yield &ge; " + escapeHtml((cfg.div_yield_min * 100).toFixed(1)) + "% at T-" + escapeHtml(cfg.div_buy_offset) + " trading days (min ticket Rs " + escapeHtml(cfg.div_min_ticket) + "), exiting at T-" + escapeHtml(cfg.div_sell_offset) + " trading day (30 bps slippage).",
        "<strong>Transaction Costs (Apr 2026 India delivery):</strong> STT 0.10% buy &amp; sell, stamp duty 0.015% buy only, NSE txn 0.00297% each side, SEBI 0.0001% each side, 18% GST on (txn + SEBI), plus Rs 15.93 DP charge per sell symbol per day."
      ].map((x) => "<li>" + x + "</li>").join("");

      // Live Price Refresh
      const fetchWithTimeout = async (url, options, timeoutMs = 10000) => {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), timeoutMs);
        try {
          const resp = await fetch(url, Object.assign({}, options || {}, {
            cache: "no-store",
            signal: controller.signal,
          }));
          if (!resp.ok) throw new Error("HTTP " + resp.status);
          return resp;
        } finally {
          clearTimeout(timer);
        }
      };

      const parseNavCsv = (csvText) => {
        const lines = String(csvText || "").trim().split(/\r?\n/);
        if (lines.length < 2) return [];
        const headers = lines[0].split(",").map((h) => h.trim());
        const idx = (name) => headers.indexOf(name);
        const rows = [];
        for (let i = 1; i < lines.length; i++) {
          const line = lines[i].trim();
          if (!line) continue;
          const cols = line.split(",");
          const d = (cols[idx("date")] || "").trim();
          if (!d) continue;
          rows.push({
            date: d,
            nav: parseNum(cols[idx("nav")]),
            cash: parseNum(cols[idx("cash")]),
            momentum_val: parseNum(cols[idx("momentum_val")]),
            gold_val: parseNum(cols[idx("gold_val")]),
            div_val: parseNum(cols[idx("div_val")]),
            nifty_norm: parseNum(cols[idx("nifty_norm")]),
            drawdown_pct: parseNum(cols[idx("drawdown_pct")]),
          });
        }
        return rows;
      };

      const holdingsSignature = (list) => (list || []).map((h) => (
        String(h.symbol || "").trim().toUpperCase() + ":" +
        String(h.sleeve || "").trim().toLowerCase() + ":" +
        Math.round(Number(h.qty) || 0)
      )).sort().join("|");

      const buildOfficialViewFromBase = (base) => {
        let momVal = 0;
        let goldVal = 0;
        let divVal = 0;
        const rows = (base.holdings || []).map((h) => {
          const sym = String(h.symbol || "").toUpperCase();
          const qty = Number(h.qty) || 0;
          const avgCost = Number(h.avg_cost) || 0;
          const fallbackPx = base.lastPrices[sym];
          const px = (Number.isFinite(fallbackPx) && fallbackPx > 0)
            ? fallbackPx
            : (Number(h.last_price) || avgCost || 0);
          const val = qty * px;
          const pnlRs = val - qty * avgCost;
          const pnlPct = avgCost > 0 ? ((px / avgCost) - 1) * 100 : 0;
          if (h.sleeve === "momentum") momVal += val;
          else if (h.sleeve === "gold") goldVal += val;
          else if (h.sleeve === "div") divVal += val;
          return {
            sleeve: String(h.sleeve || ""),
            symbol: String(h.symbol || ""),
            qty,
            entry_date: String(h.entry_date || ""),
            avg_cost: avgCost,
            last_price: px,
            value: val,
            pnl_rs: pnlRs,
            pnl_pct: pnlPct,
            weight_pct: 0,
            is_saved: false,
          };
        });
        const nav = base.cash + momVal + goldVal + divVal;
        const sleeveOrder = { momentum: 0, gold: 1, div: 2 };
        rows.forEach((r) => {
          r.weight_pct = nav > 0 ? (r.value / nav) * 100 : 0;
        });
        rows.sort((a, b) => {
          const oa = sleeveOrder[a.sleeve] !== undefined ? sleeveOrder[a.sleeve] : 9;
          const ob = sleeveOrder[b.sleeve] !== undefined ? sleeveOrder[b.sleeve] : 9;
          if (oa !== ob) return oa - ob;
          if (b.value !== a.value) return b.value - a.value;
          return a.symbol.localeCompare(b.symbol);
        });
        const totalRetRs = nav - base.startCapital;
        const totalRetPct = base.startCapital > 0 ? ((nav / base.startCapital) - 1) * 100 : 0;
        const cashPct = nav > 0 ? (base.cash / nav) * 100 : 0;
        return {
          meta: {
            startDate: base.startDate,
            asOfDate: base.asOfDate,
            lastRebalanceMonth: base.lastRebalanceMonth,
            lastUpdatedIst: base.lastUpdatedIst,
          },
          kpis: {
            current_nav: nav,
            start_capital: base.startCapital,
            total_return_rs: totalRetRs,
            total_return_pct: totalRetPct,
            nifty_return_pct: base.eodNiftyRetPct,
            max_drawdown_pct: base.maxDrawdownPct,
            cash: base.cash,
            cash_pct: cashPct,
            total_charges: base.totalCharges,
            total_dp: base.totalDp,
            total_costs_and_dp: base.totalCostsAndDp,
          },
          sleeves: {
            momentum_val: momVal,
            momentum_pct: nav > 0 ? (momVal / nav) * 100 : 0,
            gold_val: goldVal,
            gold_pct: nav > 0 ? (goldVal / nav) * 100 : 0,
            div_val: divVal,
            div_pct: nav > 0 ? (divVal / nav) * 100 : 0,
            cash_val: base.cash,
            cash_pct: cashPct,
          },
          holdings: rows,
        };
      };

      const fetchBaseSnapshot = async () => {
        const embeddedLastPrices = {};
        (data.holdings || []).forEach((h) => {
          embeddedLastPrices[String(h.symbol || "").toUpperCase()] = Number(h.last_price);
        });
        const embeddedAsOfDate = String(data.as_of_date || "");
        const embeddedLastUpdatedIst = String(data.last_updated_ist || "");
        const embeddedCash = Number(k.cash);

        const base = {
          holdings: (data.holdings || []).map((h) => Object.assign({}, h)),
          cash: embeddedCash,
          startCapital: Number(k.start_capital) || 200000,
          niftyStart: Number(data.nifty_start) || 25921.80078125,
          lastPrices: Object.assign({}, embeddedLastPrices),
          lastUpdatedIst: embeddedLastUpdatedIst,
          asOfDate: embeddedAsOfDate,
          startDate: String(data.start_date || ""),
          lastRebalanceMonth: String(data.last_rebalance_month || ""),
          maxDrawdownPct: Number(k.max_drawdown_pct) || 0,
          eodNiftyRetPct: Number(k.nifty_return_pct) || 0,
          totalCharges: Number(k.total_charges) || 0,
          totalDp: Number(k.total_dp) || 0,
          totalCostsAndDp: Number(k.total_costs_and_dp) || 0,
        };
        let officialView = buildEmbeddedOfficialView();

        const bust = "?t=" + Date.now();
        const [stateRes, navRes] = await Promise.allSettled([
          fetchWithTimeout(RAW_STATE_URL + bust, {}, 10000).then((r) => r.json()),
          fetchWithTimeout(RAW_NAV_URL + bust, {}, 10000).then((r) => r.text()),
        ]);

        if (navRes.status === "fulfilled" && navRes.value) {
          const rows = parseNavCsv(navRes.value);
          if (rows.length > 0) {
            const latest = rows[rows.length - 1];
            const navNewer = Boolean(latest.date && (!embeddedAsOfDate || latest.date > embeddedAsOfDate));
            if (navNewer) {
              base.asOfDate = latest.date;
              const dds = rows.map((r) => r.drawdown_pct).filter((x) => Number.isFinite(x));
              if (dds.length > 0) base.maxDrawdownPct = Math.min(...dds);
              if (Number.isFinite(latest.nifty_norm) && base.startCapital > 0) {
                base.eodNiftyRetPct = ((latest.nifty_norm / base.startCapital) - 1) * 100;
              }
              officialView.meta.asOfDate = base.asOfDate;
              if (Number.isFinite(latest.nav) && latest.nav > 0) {
                const navVal = latest.nav;
                const cashVal = Number.isFinite(latest.cash) ? latest.cash : officialView.kpis.cash;
                const retRs = navVal - base.startCapital;
                const retPct = base.startCapital > 0 ? ((navVal / base.startCapital) - 1) * 100 : 0;
                const cashPct = navVal > 0 ? (cashVal / navVal) * 100 : 0;
                officialView.kpis = Object.assign({}, officialView.kpis, {
                  current_nav: navVal,
                  total_return_rs: retRs,
                  total_return_pct: retPct,
                  nifty_return_pct: base.eodNiftyRetPct,
                  max_drawdown_pct: base.maxDrawdownPct,
                  cash: cashVal,
                  cash_pct: cashPct,
                });
                if (
                  Number.isFinite(latest.momentum_val) &&
                  Number.isFinite(latest.gold_val) &&
                  Number.isFinite(latest.div_val)
                ) {
                  officialView.sleeves = {
                    momentum_val: latest.momentum_val,
                    momentum_pct: (latest.momentum_val / navVal) * 100,
                    gold_val: latest.gold_val,
                    gold_pct: (latest.gold_val / navVal) * 100,
                    div_val: latest.div_val,
                    div_pct: (latest.div_val / navVal) * 100,
                    cash_val: cashVal,
                    cash_pct: cashPct,
                  };
                }
              }
            }
          }
        }

        if (stateRes.status === "fulfilled" && stateRes.value && Array.isArray(stateRes.value.holdings)) {
          const rs = stateRes.value;
          const remoteCash = parseNum(rs.cash);
          const remoteTs = String(rs.last_updated_ist || "");
          const isNewerOrEqual = !embeddedLastUpdatedIst || (remoteTs && remoteTs >= embeddedLastUpdatedIst);
          if (Number.isFinite(remoteCash) && isNewerOrEqual) {
            const holdingsChanged = holdingsSignature(rs.holdings) !== holdingsSignature(data.holdings);
            const cashChanged = Math.abs(remoteCash - embeddedCash) > 0.01;
            if (holdingsChanged || cashChanged) {
              base.cash = remoteCash;
              if (Number.isFinite(parseNum(rs.start_capital)) && parseNum(rs.start_capital) > 0) {
                base.startCapital = parseNum(rs.start_capital);
              }
              if (Number.isFinite(parseNum(rs.nifty_start)) && parseNum(rs.nifty_start) > 0) {
                base.niftyStart = parseNum(rs.nifty_start);
              }
              const lp = {};
              if (rs.last_prices && typeof rs.last_prices === "object") {
                Object.keys(rs.last_prices).forEach((sym) => {
                  const v = parseNum(rs.last_prices[sym]);
                  if (Number.isFinite(v) && v > 0) lp[sym.toUpperCase()] = v;
                });
              }
              base.lastPrices = Object.assign({}, embeddedLastPrices, lp);
              base.holdings = rs.holdings.map((h) => ({
                sleeve: String(h.sleeve || ""),
                symbol: String(h.symbol || ""),
                qty: Number(h.qty) || 0,
                entry_date: String(h.entry_date || ""),
                avg_cost: Number(h.avg_cost) || 0,
                last_price: base.lastPrices[String(h.symbol || "").toUpperCase()] || Number(h.avg_cost) || 0,
              }));
              if (remoteTs) base.lastUpdatedIst = remoteTs;
              if (rs.last_rebalance_month) base.lastRebalanceMonth = String(rs.last_rebalance_month);
              if (rs.start_date) base.startDate = String(rs.start_date);
              officialView = buildOfficialViewFromBase(base);
            }
          }
        }

        return { base, officialView };
      };

      const lookupScIdViaSuggest = async (sym, excludeScId) => {
        try {
          const resp = await fetchWithTimeout(MC_SUGGEST_BASE + encodeURIComponent(sym), {}, 10000);
          const list = await resp.json();
          if (!Array.isArray(list)) return null;
          const escaped = sym.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          const re = new RegExp("[,>]\\s*" + escaped + "\\s*(?:,|</|$)", "i");
          const match = list.find((item) => {
            if (!item || !item.sc_id) return false;
            if (excludeScId && String(item.sc_id) === String(excludeScId)) return false;
            const disp = String(item.pdt_dis_nm || "");
            return disp.toUpperCase().includes(", " + sym + ",") || re.test(disp);
          });
          return match && match.sc_id ? String(match.sc_id) : null;
        } catch (_) {}
        return null;
      };

      const fetchMcEquityByScId = async (scId, reqSym) => {
        try {
          const resp = await fetchWithTimeout(MC_EQUITY_BASE + encodeURIComponent(scId), {}, 10000);
          const payload = await resp.json();
          const d = payload && payload.data;
          if (!d) return { ok: false, reason: "no_data" };
          const rawNseId = d.NSEID != null ? String(d.NSEID).trim() : "";
          if (rawNseId && rawNseId.toUpperCase() !== reqSym) {
            return { ok: false, reason: "nseid_mismatch" };
          }
          const price = parseNum(d.pricecurrent);
          if (!Number.isFinite(price) || price <= 0) return { ok: false, reason: "bad_price" };
          const prevClose = parseNum(d.priceprevclose);
          let dayPct = null;
          if (Number.isFinite(prevClose) && prevClose > 0) {
            dayPct = ((price / prevClose) - 1) * 100;
          } else {
            const apiChg = parseNum(d.pricepercentchange);
            if (Number.isFinite(apiChg)) dayPct = apiChg;
          }
          return {
            ok: true,
            quote: {
              price,
              prevClose,
              dayPct,
              lastupd: String(d.lastupd || ""),
              lastupdEpoch: parseNum(d.lastupd_epoch),
              marketState: String(d.market_state || "").toUpperCase(),
            },
          };
        } catch (_) {
          return { ok: false, reason: "fetch_error" };
        }
      };

      const fetchMcEquity = async (symbol, scCache) => {
        const reqSym = String(symbol || "").trim().toUpperCase().replace(/\.NS$/, "");
        const cameFromCache = Boolean(scCache[reqSym]);
        const scId = cameFromCache ? scCache[reqSym] : await lookupScIdViaSuggest(reqSym, null);
        if (!scId) return null;

        const res = await fetchMcEquityByScId(scId, reqSym);
        if (res.ok) {
          if (!cameFromCache) {
            scCache[reqSym] = scId;
            saveScIdCache(scCache);
          }
          return res.quote;
        }
        if (res.reason === "nseid_mismatch" && cameFromCache) {
          const freshScId = await lookupScIdViaSuggest(reqSym, scId);
          if (freshScId && freshScId !== scId) {
            const retryRes = await fetchMcEquityByScId(freshScId, reqSym);
            if (retryRes.ok) {
              scCache[reqSym] = freshScId;
              saveScIdCache(scCache);
              return retryRes.quote;
            }
          }
        }
        return null;
      };

      const fetchMcNifty = async () => {
        try {
          const resp = await fetchWithTimeout(MC_NIFTY_URL, {}, 10000);
          const payload = await resp.json();
          const d = payload && payload.data;
          if (!d) return null;
          const price = parseNum(d.pricecurrent);
          if (!Number.isFinite(price) || price <= 0) return null;
          return {
            price,
            prevClose: parseNum(d.priceprevclose),
            lastupd: String(d.lastupd || ""),
            lastupdEpoch: parseNum(d.lastupd_epoch),
            marketState: String(d.market_state || "").toUpperCase(),
          };
        } catch (_) {
          return null;
        }
      };

      const getTodayIstParts = () => {
        try {
          const parts = new Intl.DateTimeFormat("en-CA", {
            timeZone: "Asia/Kolkata",
            year: "numeric",
            month: "2-digit",
            day: "2-digit",
          }).formatToParts(new Date());
          const y = (parts.find((p) => p.type === "year") || {}).value;
          const m = (parts.find((p) => p.type === "month") || {}).value;
          const d = (parts.find((p) => p.type === "day") || {}).value;
          if (y && m && d) return { ymd: y + "-" + m + "-" + d, year: y };
        } catch (_) {}
        const ist = new Date(Date.now() + 5.5 * 3600 * 1000);
        const y = String(ist.getUTCFullYear());
        const m = String(ist.getUTCMonth() + 1).padStart(2, "0");
        const d = String(ist.getUTCDate()).padStart(2, "0");
        return { ymd: y + "-" + m + "-" + d, year: y };
      };

      const formatIstTime = (quotes) => {
        let bestStr = "";
        let bestEpoch = -1;
        quotes.forEach((q) => {
          if (!q) return;
          const ep = Number.isFinite(q.lastupdEpoch) ? q.lastupdEpoch : -1;
          const str = String(q.lastupd || "");
          if (!str && ep < 0) return;
          if (ep > bestEpoch || (ep === bestEpoch && str > bestStr)) {
            bestEpoch = ep;
            bestStr = str;
          }
        });

        let quoteYmd = "";
        let h24 = NaN;
        let min = "";

        const dm = bestStr.match(/\b(\d{4})-(\d{2})-(\d{2})\b/);
        if (dm) quoteYmd = dm[1] + "-" + dm[2] + "-" + dm[3];
        const tm = bestStr.match(/\b(\d{2}):(\d{2})(?::\d{2})?\b/);
        if (tm) {
          h24 = parseInt(tm[1], 10);
          min = tm[2];
        }

        if ((!quoteYmd || !Number.isFinite(h24)) && bestEpoch > 0) {
          try {
            const dt = new Date(bestEpoch > 1e12 ? bestEpoch : bestEpoch * 1000);
            const parts = new Intl.DateTimeFormat("en-GB", {
              timeZone: "Asia/Kolkata",
              year: "numeric",
              month: "2-digit",
              day: "2-digit",
              hour: "2-digit",
              minute: "2-digit",
              hour12: false,
            }).formatToParts(dt);
            const y = (parts.find((p) => p.type === "year") || {}).value;
            const mo = (parts.find((p) => p.type === "month") || {}).value;
            const da = (parts.find((p) => p.type === "day") || {}).value;
            const hr = (parts.find((p) => p.type === "hour") || {}).value;
            const mi = (parts.find((p) => p.type === "minute") || {}).value;
            if (!quoteYmd && y && mo && da) quoteYmd = y + "-" + mo + "-" + da;
            if (!Number.isFinite(h24) && hr && mi) {
              h24 = parseInt(hr, 10) % 24;
              min = mi;
            }
          } catch (_) {}
        }

        let timePart = "";
        if (Number.isFinite(h24) && min) {
          const ampm = h24 >= 12 ? "PM" : "AM";
          const h12 = h24 % 12 || 12;
          timePart = h12 + ":" + min + " " + ampm;
        } else {
          try {
            timePart = new Intl.DateTimeFormat("en-US", {
              timeZone: "Asia/Kolkata",
              hour: "numeric",
              minute: "2-digit",
              hour12: true,
            }).format(new Date());
          } catch (_) {
            timePart = new Date().toTimeString().slice(0, 5);
          }
        }

        const today = getTodayIstParts();
        if (quoteYmd && quoteYmd !== today.ymd) {
          const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
          const parts = quoteYmd.split("-");
          const qy = parts[0];
          const qm = parseInt(parts[1], 10);
          const qd = parseInt(parts[2], 10);
          const monName = months[qm - 1] || parts[1];
          const datePart = qd + " " + monName + (qy !== today.year ? " " + qy : "");
          return datePart + ", " + timePart;
        }
        return timePart;
      };

      const refreshBtn = document.getElementById("refresh-live-btn");
      const refreshLabel = document.getElementById("refresh-btn-label");
      const liveStatusEl = document.getElementById("live-status");
      const autoToggle = document.getElementById("auto-refresh-toggle");

      const setStatus = (text, tone) => {
        liveStatusEl.textContent = text;
        liveStatusEl.className = "live-status" + (tone ? " " + tone : "");
      };

      let isRefreshing = false;
      let autoTimer = null;
      let lastRefreshAt = 0;

      const refreshLivePrices = async () => {
        if (isRefreshing) return;
        isRefreshing = true;
        refreshBtn.disabled = true;
        refreshBtn.classList.add("loading");
        refreshLabel.textContent = "Refreshing...";
        setStatus("Fetching latest snapshot & live quotes...", "");

        try {
          const snap = await fetchBaseSnapshot();
          officialSavedView = snap.officialView;
          const base = snap.base;
          const scCache = loadScIdCache();
          const symbols = base.holdings.map((h) => String(h.symbol || "").toUpperCase());

          const [niftyQuote, ...stockQuotes] = await Promise.all([
            fetchMcNifty(),
            ...symbols.map((sym) => fetchMcEquity(sym, scCache)),
          ]);

          let liveCount = 0;
          const failedSyms = [];
          const states = [];
          const acceptedQuotes = [];
          if (niftyQuote) {
            acceptedQuotes.push(niftyQuote);
            if (niftyQuote.marketState) states.push(niftyQuote.marketState);
          }

          let momVal = 0;
          let goldVal = 0;
          let divVal = 0;

          const computedRows = base.holdings.map((h, i) => {
            const sym = String(h.symbol || "").toUpperCase();
            const q = stockQuotes[i];
            const fallbackPx = base.lastPrices[sym];
            const savedClose = (Number.isFinite(fallbackPx) && fallbackPx > 0)
              ? fallbackPx
              : (Number(h.last_price) || Number(h.avg_cost) || 0);
            let px;
            let isSaved = false;
            let dayPct = null;

            const hasValidQuote = Boolean(q && Number.isFinite(q.price) && q.price > 0);
            const isOutlier = hasValidQuote && Number.isFinite(savedClose) && savedClose > 0
              && (Math.abs(q.price - savedClose) / savedClose) > 0.40;

            if (hasValidQuote && !isOutlier) {
              px = q.price;
              dayPct = q.dayPct;
              liveCount += 1;
              acceptedQuotes.push(q);
              if (q.marketState) states.push(q.marketState);
            } else {
              px = savedClose;
              isSaved = true;
              failedSyms.push(sym);
            }

            const qty = Number(h.qty) || 0;
            const avgCost = Number(h.avg_cost) || 0;
            const val = qty * px;
            const pnlRs = val - qty * avgCost;
            const pnlPct = avgCost > 0 ? ((px / avgCost) - 1) * 100 : 0;

            if (h.sleeve === "momentum") momVal += val;
            else if (h.sleeve === "gold") goldVal += val;
            else if (h.sleeve === "div") divVal += val;

            return {
              sleeve: String(h.sleeve || ""),
              symbol: String(h.symbol || ""),
              qty,
              avg_cost: avgCost,
              last_price: px,
              value: val,
              pnl_rs: pnlRs,
              pnl_pct: pnlPct,
              weight_pct: 0,
              day_pct: dayPct,
              is_saved: isSaved,
            };
          });

          const totalCount = base.holdings.length;
          const allFailed = (totalCount > 0 && liveCount === 0) || (totalCount === 0 && !niftyQuote);

          if (allFailed) {
            renderOfficialSavedView(officialSavedView);
            setStatus(
              "Live quotes unavailable right now — showing latest saved snapshot (" + (officialSavedView.meta.lastUpdatedIst || "-") + ")",
              "is-error"
            );
            return;
          }

          const liveNav = base.cash + momVal + goldVal + divVal;
          const sleeveOrder = { momentum: 0, gold: 1, div: 2 };
          computedRows.forEach((r) => {
            r.weight_pct = liveNav > 0 ? (r.value / liveNav) * 100 : 0;
          });
          computedRows.sort((a, b) => {
            const oa = sleeveOrder[a.sleeve] !== undefined ? sleeveOrder[a.sleeve] : 9;
            const ob = sleeveOrder[b.sleeve] !== undefined ? sleeveOrder[b.sleeve] : 9;
            if (oa !== ob) return oa - ob;
            if (b.value !== a.value) return b.value - a.value;
            return a.symbol.localeCompare(b.symbol);
          });

          const totalRetRs = liveNav - base.startCapital;
          const totalRetPct = base.startCapital > 0 ? ((liveNav / base.startCapital) - 1) * 100 : 0;
          const cashPct = liveNav > 0 ? (base.cash / liveNav) * 100 : 0;
          const niftyRetPct = (niftyQuote && base.niftyStart > 0)
            ? ((niftyQuote.price / base.niftyStart) - 1) * 100
            : base.eodNiftyRetPct;

          const updatedKpis = {
            current_nav: liveNav,
            start_capital: base.startCapital,
            total_return_rs: totalRetRs,
            total_return_pct: totalRetPct,
            nifty_return_pct: niftyRetPct,
            max_drawdown_pct: base.maxDrawdownPct,
            cash: base.cash,
            cash_pct: cashPct,
            total_charges: base.totalCharges,
            total_dp: base.totalDp,
            total_costs_and_dp: base.totalCostsAndDp,
          };

          const updatedSleeves = {
            momentum_val: momVal,
            momentum_pct: liveNav > 0 ? (momVal / liveNav) * 100 : 0,
            gold_val: goldVal,
            gold_pct: liveNav > 0 ? (goldVal / liveNav) * 100 : 0,
            div_val: divVal,
            div_pct: liveNav > 0 ? (divVal / liveNav) * 100 : 0,
            cash_val: base.cash,
            cash_pct: cashPct,
          };

          const marketOpen = states.includes("OPEN");
          const timeStr = formatIstTime(acceptedQuotes);

          renderMeta(base.startDate, base.asOfDate, base.lastRebalanceMonth, base.lastUpdatedIst);
          renderKpis(updatedKpis, { isLive: true, marketOpen });
          renderSleeves(updatedSleeves);
          renderHoldings(computedRows, true);

          if (!marketOpen) {
            const suffix = failedSyms.length > 0
              ? " (" + liveCount + "/" + totalCount + " updated; " + failedSyms.join(", ") + " saved)"
              : " · " + liveCount + "/" + totalCount + " quotes (Moneycontrol)";
            setStatus("Market closed — showing last traded prices as of " + timeStr + " IST" + suffix, "is-warn");
          } else if (failedSyms.length > 0) {
            setStatus(
              liveCount + "/" + totalCount + " live quotes as of " + timeStr + " IST — " + failedSyms.join(", ") + " showing last saved close",
              "is-warn"
            );
          } else {
            setStatus(
              "Live quotes as of " + timeStr + " IST · " + liveCount + "/" + totalCount + " live quotes updated (Moneycontrol)",
              "is-live"
            );
          }
        } catch (err) {
          renderOfficialSavedView(officialSavedView);
          setStatus(
            "Live quotes unavailable right now — showing latest saved snapshot (" + (officialSavedView.meta.lastUpdatedIst || "-") + ")",
            "is-error"
          );
        } finally {
          isRefreshing = false;
          lastRefreshAt = Date.now();
          refreshBtn.disabled = false;
          refreshBtn.classList.remove("loading");
          refreshLabel.textContent = "Refresh Live Prices";
        }
      };

      refreshBtn.addEventListener("click", refreshLivePrices);

      autoToggle.addEventListener("change", () => {
        if (autoTimer) {
          clearInterval(autoTimer);
          autoTimer = null;
        }
        if (autoToggle.checked) {
          autoTimer = setInterval(() => {
            if (!document.hidden && !isRefreshing) refreshLivePrices();
          }, 60000);
          if (!isRefreshing && lastRefreshAt === 0) refreshLivePrices();
        }
      });

      document.addEventListener("visibilitychange", () => {
        if (!document.hidden && autoToggle.checked && !isRefreshing && (Date.now() - lastRefreshAt >= 60000)) {
          refreshLivePrices();
        }
      });
    })();
  </script>
</body>
</html>
"""


def build_dashboard(base_dir: str | Path = ".") -> Path:
    """Build docs/index.html and docs/.nojekyll from current data/ files."""
    root = Path(base_dir)
    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    payload = build_dashboard_payload(root)
    json_str = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__S4_JSON_PAYLOAD__", json_str)

    out_html = docs_dir / "index.html"
    tmp_html = docs_dir / "index.html.tmp"
    tmp_html.write_text(html, encoding="utf-8")
    tmp_html.replace(out_html)

    nojekyll = docs_dir / ".nojekyll"
    if not nojekyll.exists():
        nojekyll.write_text("", encoding="utf-8")
    return out_html


if __name__ == "__main__":
    out = build_dashboard(".")
    print(f"Dashboard written to {out}")
