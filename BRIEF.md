# BUILD BRIEF: S4 Paper-Trading Tracker (build everything in THIS folder: ~/s4-paper-tracker)

Goal: 100% independent, simple, reliable paper-trading tracker for strategy "S4", runnable locally on macOS (python3) AND on GitHub Actions (ubuntu, Python 3.11). Reference engine from the verified backtest is in ref/box_engine.py (read it for exact rule semantics; do NOT copy its file paths/data loading).

## Files to create
- config.json (starting_capital 200000, sleeve weights 0.65/0.20/0.15, n_stocks 10, keep_rank 20, universe_size 200, gold band 0.15-0.25, div_yield_min 0.03, div_buy_offset 5, div_sell_offset 1, div_min_ticket 5000, costs, slippage, start_date, mode "PAPER")
- requirements.txt: yfinance, pandas, numpy, requests (pin loose lower bounds only)
- s4/ package: data.py, strategy.py, costs.py, ledger.py; run_s4.py CLI; build_dashboard.py; notify.py
- nse_universe.csv: bundled seed list of Nifty 500 symbols (columns symbol,company,industry). Try to download https://archives.nseindia.com/content/indices/ind_nifty500list.csv (or niftyindices.com) with browser headers to seed it NOW; at runtime try to refresh it, and on ANY failure fall back silently to bundled file (log it). GitHub Actions must never fail due to NSE anti-bot.
- tests/ with pytest unit tests (cost math, integer shares, hold-to-rank-20 logic, gold band, div trade dates) that run offline with synthetic data.
- .github/workflows/s4-tracker.yml, README.md, .gitignore, docs/index.html (generated), data/ (generated)

## Data
- Prices: yfinance batch download of ".NS" tickers, auto_adjust=True, ~400 calendar-day+ history (need 252 trading days + 126-day turnover). Also GOLDBEES.NS and ^NSEI (benchmark). Batch in chunks, retry, threads ok. Exclude ETFs (symbols ending BEES, ETF, etc.) from universe.
- Sanity: drop stocks with <200 valid days in last 252; drop any stock with a single-day close jump > ±40% in the lookback (unconfirmed split etc.).
- Universe: top 200 by 126-day avg daily rupee turnover (Close*Volume).
- Dividends: try NSE corporate actions API (https://www.nseindia.com/api/corporates-corporateActions?index=equities, with homepage cookie warmup + browser headers) to find upcoming dividend ex-dates; parse amount from "subject" (e.g. "Dividend - Rs 5 Per Share"). Fallback: yfinance Ticker(...).calendar / info exDividendDate for universe stocks (best effort). If all fail: log "DIVIDEND FEED SKIPPED" and continue. Never crash the main run.

## Strategy rules (exact)
- Momentum sleeve (65%, 10 stocks): rank top-200 universe by M0 = Close[t]/Close[t-252]-1. Rebalance ONLY on the 1st trading day of each month (and on initial setup). Keep held stocks with rank <= 20 (zero trims/top-ups). Sell held stocks with rank > 20 (full exit). Fill empty slots to 10 with highest-ranked unowned stocks: slot = min(0.65*NAV/10, max(0, 0.65*NAV - kept_value)/slots_needed); whole integer shares = floor(slot/price_with_slippage); skip stock if price > 1.5*slot. Sells execute before buys.
- Gold sleeve: GOLDBEES.NS integer shares to 20% of NAV on setup. On monthly rebalance do nothing if weight in [15%,25%]; else rebalance (buy/sell integer shares) back to 20%.
- Cash/dividend sleeve (15% reserve): for upcoming dividend with dividend/price >= 3.0% and ex-date T: buy at T-5 trading days (only if not already held in momentum/div; ticket = min(15% NAV, available cash), must be >= 5000, integer shares), sell at T-1 trading days full exit. Use NSE trading calendar approximated by weekdays minus known holidays list (bundle NSE 2026/2027 holiday list in config if available, else weekdays).
- Execution prices for paper trades: use the latest available close (paper fill) +/- slippage: 15 bps momentum/gold, 30 bps dividend (buy price*(1+s), sell price*(1-s)).
- Costs (Apr 2026 India delivery), per trade on gross value: STT 0.10% buy & sell; stamp 0.015% buy only; NSE txn 0.00297% each side; SEBI 0.0001% each side; GST 18% on (txn+SEBI); DP Rs 15.93 flat per sell transaction (per symbol per day). Log charges separately in trades.csv.
- Never let cash go negative (reduce qty if needed).

## Run modes (run_s4.py)
- --dry-run: fetch data, compute everything, print the planned initial portfolio/orders, write nothing to data/ (or write to a temp dir).
- --init-paper: if data/state.json missing, form initial portfolio with starting capital using latest close; write state/trades/nav/next_orders; build dashboard.
- default (scheduled): --phase pre (8:45 IST: determine if today is 1st trading day of month -> compute rebalance orders; check dividend buys/sells due today; write next_orders.json; execute paper fills at latest close for simplicity and log) and --phase post (EOD: mark-to-market, append nav_history row (dedupe by date), rebuild dashboard). Idempotent: running twice on same day must not double-trade (track last_rebalance_month, processed div events).
- Auto-init: if state.json missing in scheduled run, do init.
- Skip weekends/holidays gracefully.

## Data files (data/)
- state.json: cash, holdings [{sleeve,symbol,qty,entry_date,avg_cost}], pending_div_trades, last_rebalance_month, start_date, start_capital, nifty_start
- nav_history.csv: date,nav,cash,momentum_val,gold_val,div_val,nifty_norm,drawdown_pct
- trades.csv: date,sleeve,side,symbol,qty,price,gross_val,charges,dp_charge,net_val,reason
- next_orders.json: {generated_at_ist, for_date, orders:[{side,symbol,qty,approx_price,sleeve,reason}], notes}

## Dashboard (build_dashboard.py -> docs/index.html)
Single self-contained static HTML, Chart.js via CDN, mobile-friendly, clean. Data embedded as JSON in the page. KPI cards: Current NAV, Total Return %, Max Drawdown %, Cash, Total Costs & DP, "PAPER TRADING" badge. Equity curve S4 vs Nifty 50 normalized to starting capital. Next Action panel (green "No orders today" or order table). Holdings table (Sleeve, Symbol, Qty, Avg Cost, Last Price, Value, P&L Rs/%, Weight %). Monthly returns table. Recent trades (last 50). Last updated timestamp in IST. Also a short "Strategy rules" collapsible section. Must render with only 1 nav row too. Add docs/.nojekyll.

## notify.py
If env SMTP_USER, SMTP_PASS, ALERT_EMAIL set: send short HTML/plain summary via smtp.gmail.com:465 when orders were generated today or it is the last trading day of the month. Else print "email skipped (secrets not set)" and exit 0.

## Workflow (.github/workflows/s4-tracker.yml)
cron "15 3 * * 1-5" (phase pre) and "0 11 * * 1-5" (phase post) + workflow_dispatch (input phase: pre|post|both, default both). permissions: contents: write. concurrency group. Python 3.11, pip cache, pip install -r requirements.txt, run python run_s4.py --phase ..., python notify.py (env from secrets), then git add data docs nav; commit "S4 update <date> [skip ci]" only if changes; push. Determine phase from github.event.schedule.

## README.md
What S4 is (simple words), local usage (python3 -m venv .venv; pip install -r requirements.txt; python run_s4.py --dry-run / --init-paper / --phase post; open docs/index.html), how GitHub Actions runs it, how to enable GitHub Pages (main /docs), optional Gmail alerts: 3 steps (enable 2FA + create App Password; add repo secrets SMTP_USER, SMTP_PASS, ALERT_EMAIL; done). Disclaimer: paper trading, not investment advice. NO personal info, emails, or secrets in repo.

## Verification you MUST do before finishing
1. python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest
2. .venv/bin/python -m pytest -q  (all pass)
3. .venv/bin/python run_s4.py --dry-run (real yfinance data; must show 10 momentum stocks + GOLDBEES ~20% + ~15% cash)
4. .venv/bin/python run_s4.py --init-paper then --phase post ; confirm data files exist and docs/index.html contains real data.
5. Run --phase pre twice and confirm no double trades.
6. git init -b main, commit everything except .venv (add .gitignore). Do NOT create GitHub repos or push.
Write a final report to REPORT.md: files, test results, the initial portfolio (symbol, qty, price, value, M0 rank), cash, gold weight, total charges, and any caveats.

