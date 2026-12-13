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
      <div class="meta" id="updated-line"></div>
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
      const inr = (v) => "Rs " + Number(v).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      const pct = (v, signed = true) => {
        const n = Number(v);
        const s = signed && n > 0 ? "+" : "";
        return s + n.toFixed(2) + "%";
      };
      const cls = (v) => (Number(v) > 0 ? "pos" : Number(v) < 0 ? "neg" : "");

      document.getElementById("mode-badge").textContent = (data.mode || "PAPER") + " TRADING";
      document.getElementById("meta-line").textContent =
        "Start: " + (data.start_date || "-") +
        " | Market As-Of: " + (data.as_of_date || "-") +
        " | Last Rebalance: " + (data.last_rebalance_month || "-");
      document.getElementById("updated-line").textContent = "Last updated: " + (data.last_updated_ist || "-");

      const k = data.kpis;
      const kpis = [
        {
          label: "Current NAV",
          val: inr(k.current_nav),
          sub: "Start: " + inr(k.start_capital),
          c: "",
        },
        {
          label: "Total Return %",
          val: pct(k.total_return_pct),
          sub: inr(k.total_return_rs) + " | Nifty: " + pct(k.nifty_return_pct),
          c: cls(k.total_return_pct),
        },
        {
          label: "Max Drawdown %",
          val: pct(k.max_drawdown_pct, false),
          sub: "Peak-to-trough closing NAV",
          c: k.max_drawdown_pct < 0 ? "neg" : "",
        },
        {
          label: "Cash",
          val: inr(k.cash),
          sub: k.cash_pct.toFixed(2) + "% of NAV (15% div reserve)",
          c: "",
        },
        {
          label: "Total Costs & DP",
          val: inr(k.total_costs_and_dp),
          sub: "Statutory: " + inr(k.total_charges) + " | DP: " + inr(k.total_dp),
          c: "",
        },
      ];
      document.getElementById("kpi-grid").innerHTML = kpis.map((item) =>
        '<div class="card">' +
          '<div class="kpi-label">' + item.label + '</div>' +
          '<div class="kpi-val ' + item.c + '">' + item.val + '</div>' +
          '<div class="kpi-sub">' + item.sub + '</div>' +
        '</div>'
      ).join("");

      const s = data.sleeves;
      document.getElementById("sleeve-bars").innerHTML = [
        { name: "Momentum (Target 65%)", val: s.momentum_val, p: s.momentum_pct },
        { name: "Gold ETF (Target 20%)", val: s.gold_val, p: s.gold_pct },
        { name: "Dividend Sleeve", val: s.div_val, p: s.div_pct },
        { name: "Cash Reserve (Target 15%)", val: s.cash_val, p: s.cash_pct },
      ].map((x) =>
        '<div class="sleeve-pill">' +
          '<div class="meta">' + x.name + '</div>' +
          '<strong>' + inr(x.val) + ' (' + x.p.toFixed(1) + '%)</strong>' +
        '</div>'
      ).join("");

      // Equity Curve
      const eq = data.equity_curve;
      document.getElementById("curve-meta").textContent = eq.dates.length + " trading day(s)";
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
          (no.notes ? " — " + no.notes : "") +
          "</div>";
      } else {
        document.getElementById("next-action-body").innerHTML =
          '<div class="table-wrap"><table><thead><tr>' +
          '<th>Side</th><th>Sleeve</th><th>Symbol</th><th class="num">Qty</th><th class="num">Approx Price</th><th>Reason</th>' +
          '</tr></thead><tbody>' +
          orders.map((o) =>
            '<tr>' +
              '<td><span class="tag tag-' + o.side.toLowerCase() + '">' + o.side + '</span></td>' +
              '<td><span class="tag tag-' + o.sleeve + '">' + o.sleeve + '</span></td>' +
              '<td><strong>' + o.symbol + '</strong></td>' +
              '<td class="num">' + o.qty + '</td>' +
              '<td class="num">' + inr(o.approx_price) + '</td>' +
              '<td>' + (o.reason || "") + '</td>' +
            '</tr>'
          ).join("") +
          '</tbody></table></div>';
      }

      // Holdings Table
      const hRows = data.holdings || [];
      document.getElementById("holdings-count").textContent = hRows.length + " position(s)";
      if (hRows.length === 0) {
        document.getElementById("holdings-wrap").innerHTML = '<div class="meta">No open holdings.</div>';
      } else {
        document.getElementById("holdings-wrap").innerHTML =
          '<table><thead><tr>' +
          '<th>Sleeve</th><th>Symbol</th><th class="num">Qty</th><th class="num">Avg Cost</th>' +
          '<th class="num">Last Price</th><th class="num">Value</th><th class="num">P&amp;L (Rs)</th>' +
          '<th class="num">P&amp;L (%)</th><th class="num">Weight</th>' +
          '</tr></thead><tbody>' +
          hRows.map((r) =>
            '<tr>' +
              '<td><span class="tag tag-' + r.sleeve + '">' + r.sleeve + '</span></td>' +
              '<td><strong>' + r.symbol + '</strong></td>' +
              '<td class="num">' + r.qty + '</td>' +
              '<td class="num">' + inr(r.avg_cost) + '</td>' +
              '<td class="num">' + inr(r.last_price) + '</td>' +
              '<td class="num">' + inr(r.value) + '</td>' +
              '<td class="num ' + cls(r.pnl_rs) + '">' + inr(r.pnl_rs) + '</td>' +
              '<td class="num ' + cls(r.pnl_pct) + '">' + pct(r.pnl_pct) + '</td>' +
              '<td class="num">' + r.weight_pct.toFixed(2) + '%</td>' +
            '</tr>'
          ).join("") +
          '</tbody></table>';
      }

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
            '<tr><td><strong>' + row.year + '</strong></td>' +
            mNames.map((_, idx) => {
              const v = row.months[String(idx + 1)];
              if (v === null || v === undefined) return '<td class="num meta">-</td>';
              return '<td class="num ' + cls(v) + '">' + pct(v) + '</td>';
            }).join("") +
            '<td class="num ' + cls(row.ytd) + '"><strong>' + (row.ytd !== null ? pct(row.ytd) : "-") + '</strong></td></tr>'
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
              '<td>' + t.date + '</td>' +
              '<td><span class="tag tag-' + t.sleeve + '">' + t.sleeve + '</span></td>' +
              '<td><span class="tag tag-' + t.side.toLowerCase() + '">' + t.side + '</span></td>' +
              '<td><strong>' + t.symbol + '</strong></td>' +
              '<td class="num">' + t.qty + '</td>' +
              '<td class="num">' + inr(t.price) + '</td>' +
              '<td class="num">' + inr(t.gross_val) + '</td>' +
              '<td class="num">' + inr(t.charges) + '</td>' +
              '<td class="num">' + inr(t.dp_charge) + '</td>' +
              '<td class="num">' + inr(t.net_val) + '</td>' +
              '<td>' + t.reason + '</td>' +
            '</tr>'
          ).join("") +
          '</tbody></table>';
      }

      // Rules list
      const cfg = data.config_summary || {};
      document.getElementById("rules-list").innerHTML = [
        "<strong>Momentum Sleeve (65%):</strong> Top-" + cfg.universe_size + " Nifty 500 stocks by 126-day rupee turnover (excluding ETFs and stocks with &lt;200 valid days or &gt;40% daily jump), ranked by 252-day return (M0). Rebalances only on the 1st trading day of each month: holds top " + cfg.n_stocks + ", keeps existing holdings up to rank " + cfg.keep_rank + " without trimming/topping up, exits rank &gt;" + cfg.keep_rank + ", and fills empty slots with unowned top-ranked stocks (15 bps slippage).",
        "<strong>Gold Sleeve (20%):</strong> Holds GOLDBEES.NS. On monthly rebalance, holds steady if weight is within " + Math.round(cfg.gold_band[0]*100) + "%–" + Math.round(cfg.gold_band[1]*100) + "%, otherwise rebalances back to 20% (15 bps slippage).",
        "<strong>Cash / Dividend Sleeve (15%):</strong> Keeps ~15% cash reserve and enters upcoming universe dividends with yield &ge; " + (cfg.div_yield_min*100).toFixed(1) + "% at T-" + cfg.div_buy_offset + " trading days (min ticket Rs " + cfg.div_min_ticket + "), exiting at T-" + cfg.div_sell_offset + " trading day (30 bps slippage).",
        "<strong>Transaction Costs (Apr 2026 India delivery):</strong> STT 0.10% buy &amp; sell, stamp duty 0.015% buy only, NSE txn 0.00297% each side, SEBI 0.0001% each side, 18% GST on (txn + SEBI), plus Rs 15.93 DP charge per sell symbol per day."
      ].map((x) => "<li>" + x + "</li>").join("");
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
