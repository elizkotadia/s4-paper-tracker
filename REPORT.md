# S4 Paper-Trading Tracker — Verification & Build Report

**Generated:** 2026-12-13 (IST) | **Initial Market Close Date:** 2026-12-11 | **Mode:** `PAPER`

---

## 1. Files Created

| File | Purpose |
| :--- | :--- |
| `config.json` | Strategy parameters (`starting_capital: 200000`, `0.65/0.20/0.15` sleeve weights, `n_stocks: 10`, `keep_rank: 20`, `universe_size: 200`, gold band `0.15–0.25`, dividend rules, Apr 2026 India delivery costs, slippage, 2026–2027 NSE holidays) |
| `requirements.txt` | Loose lower-bound dependencies (`yfinance>=0.2.40`, `pandas>=2.0.0`, `numpy>=1.24.0`, `requests>=2.31.0`) |
| `nse_universe.csv` | Seeded Nifty 500 equity universe (`496` EQ symbols from `niftyindices.com`, columns `symbol,company,industry`) |
| `s4/__init__.py` | Package exports |
| `s4/costs.py` | Slippage (`15 bps` momentum/gold, `30 bps` dividend), Apr 2026 delivery charges (`0.10%` STT each side, `0.015%` buy stamp, `0.00297%` NSE txn, `0.0001%` SEBI, `18%` GST on txn+SEBI, `Rs 15.93` DP per sell symbol/day), and `max_affordable_qty` |
| `s4/data.py` | Live Nifty 500 refresh with silent fallback to `nse_universe.csv`, chunked `yfinance` download (`auto_adjust=True`, ETF exclusion, `GOLDBEES.NS`, `^NSEI`), NSE corporate actions dividend parser + bounded `yfinance` fallback |
| `s4/strategy.py` | Trading calendar, `<200` day & `> ±40%` jump sanity filters, 126-day turnover top-200 selection, `M0` ranking, initial & monthly hold-to-rank-20 rebalance (sells before buys, integer shares, `1.5*slot` skip, no negative cash), gold 15–25% band, and `T-5`/`T-1` dividend sleeve |
| `s4/ledger.py` | Atomic JSON/CSV persistence for `state.json`, `trades.csv`, `nav_history.csv` (with date deduplication & running `drawdown_pct`), and `next_orders.json` |
| `run_s4.py` | CLI supporting `--dry-run`, `--init-paper`, `--phase pre|post|both`, `--as-of`, `--force`, weekend/holiday skip, auto-init, and idempotency |
| `build_dashboard.py` | Static dashboard generator writing `docs/index.html` (Chart.js CDN, embedded JSON, `PAPER TRADING` badge, KPIs, equity curve, Next Action panel, holdings, monthly returns, recent trades, collapsible rules) + `docs/.nojekyll` |
| `notify.py` | Optional Gmail SMTP (`smtp.gmail.com:465`) alerts on orders or month-end; skips cleanly (`email skipped (secrets not set)`) when secrets are unset |
| `.github/workflows/s4-tracker.yml` | Scheduled weekday workflow (`15 3 * * 1-5` `pre`, `0 11 * * 1-5` `post`, plus `workflow_dispatch`) on Python 3.11 |
| `tests/test_costs.py`, `tests/test_strategy.py`, `tests/test_dashboard_and_notify.py` | Offline pytest suite with synthetic data |
| `README.md`, `.gitignore` | Documentation, setup/Pages/Gmail instructions, and git ignore rules |
| `data/state.json`, `data/trades.csv`, `data/nav_history.csv`, `data/next_orders.json` | Initialized live paper-trading state and ledger |
| `docs/index.html`, `docs/.nojekyll` | Generated static dashboard ready for GitHub Pages |

---

## 2. Verification Results

1. **Virtualenv & Dependencies:** `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest` succeeded cleanly on Python 3.15.2.
2. **Offline Unit Tests (`.venv/bin/python -m pytest -q`):** **`12 passed in 0.49s`**, covering:
   - Apr 2026 buy/sell charge rates, GST on `(txn+SEBI)`, DP Rs 15.93 once per sell symbol/day, 15 bps vs 30 bps slippage, and `max_affordable_qty`.
   - Sanity filters (ETF exclusion, `<200` valid days, `> ±40%` daily jump).
   - Integer shares, `price > 1.5 * slot` skip, and non-negative cash invariant.
   - Monthly hold-to-rank-20 logic (zero trims/top-ups on kept holdings, rank `> 20` sells before buys, refill to 10).
   - Gold 15–25% band (no-op inside band, rebalance to 20% outside band).
   - Dividend calendar (`T-5` buy, `T-1` sell skipping weekends and NSE holidays, `>= 3%` yield, `>= Rs 5,000` ticket, momentum exclusion, idempotency).
   - `nav_history.csv` same-date deduplication, `run_pre_phase` monthly rebalance idempotency, 1-row & multi-row dashboard rendering, and `notify.py` secret-skip behavior.
3. **Dry Run (`.venv/bin/python run_s4.py --dry-run`):** Fetched live `yfinance` history for 496 Nifty 500 equities + `GOLDBEES.NS` + `^NSEI`, produced the 10-stock momentum + 20% gold + cash portfolio, and wrote zero files to `data/` or `docs/`.
4. **Paper Initialization & Post Phase (`--init-paper`, then `--phase post`):** Created `data/state.json`, `data/trades.csv` (11 BUY rows), `data/nav_history.csv` (1 row for `2026-12-11`), `data/next_orders.json`, `docs/index.html`, and `docs/.nojekyll`.
5. **Pre Phase Idempotency (`.venv/bin/python run_s4.py --phase pre` run twice):** Both runs exited 0 with `"Market closed on 2026-12-13 (weekend/holiday) — skipping pre phase."` and left `data/trades.csv` unchanged at 12 lines (header + 11 initial trades). Active-day double-run idempotency is verified in `tests/test_strategy.py::test_run_pre_phase_idempotent_on_rebalance_day`.
6. **Notifier Check (`.venv/bin/python notify.py`):** Printed `email skipped (secrets not set)` and exited 0.

---

## 3. Initial Paper Portfolio (`2026-12-11` Close)

- **Starting Capital:** Rs 200,000.00
- **Initial Marked-to-Market NAV:** Rs 199,581.20 (`-0.21%` from initial 15 bps buy slippage + statutory charges)
- **Nifty 50 (`^NSEI`) Start:** 25,921.80
- **Cash Balance:** **Rs 43,777.91** (**21.93%** of NAV — includes the 15% dividend/cash reserve plus integer-share rounding remainder)
- **Momentum Sleeve Value:** **Rs 115,933.95** (**58.09%** of NAV)
- **Gold Sleeve (`GOLDBEES`) Value:** **Rs 39,869.34** (**19.98%** of NAV, `382` shares @ Rs 104.37, fill @ Rs 104.53)
- **Total Statutory Charges:** **Rs 185.09** | **Total DP Charges:** **Rs 0.00** (buy-only initial setup)

| Sleeve | Rank | Symbol | M0 (252d Return) | Qty | Close Price (Rs) | Paper Fill (Rs) | Market Value (Rs) | Charges (Rs) | Weight |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Momentum | 1 | `CUPID` | +558.8% | 27 | 465.20 | 465.90 | 12,560.40 | 14.92 | 6.29% |
| Momentum | 2 | `ATHERENERG` | +195.1% | 6 | 2,022.00 | 2,025.03 | 12,132.00 | 14.41 | 6.08% |
| Momentum | 3 | `MTARTECH` | +181.6% | 1 | 7,118.50 | 7,129.18 | 7,118.50 | 8.46 | 3.57% |
| Momentum | 4 | `LAURUSLABS` | +167.4% | 4 | 2,724.00 | 2,728.09 | 10,896.00 | 12.94 | 5.46% |
| Momentum | 5 | `WELCORP` | +161.4% | 5 | 2,202.60 | 2,205.90 | 11,013.00 | 13.08 | 5.52% |
| Momentum | 6 | `HFCL` | +158.4% | 71 | 182.55 | 182.82 | 12,961.05 | 15.40 | 6.49% |
| Momentum | 7 | `ACUTAAS` | +144.0% | 3 | 4,250.00 | 4,256.38 | 12,750.00 | 15.15 | 6.39% |
| Momentum | 8 | `SYRMA` | +106.1% | 7 | 1,637.50 | 1,639.96 | 11,462.50 | 13.62 | 5.74% |
| Momentum | 9 | `MCX` | +101.4% | 3 | 4,106.50 | 4,112.66 | 12,319.50 | 14.64 | 6.17% |
| Momentum | 10 | `DIVISLAB` | +99.0% | 1 | 12,721.00 | 12,740.08 | 12,721.00 | 15.11 | 6.37% |
| Gold | — | `GOLDBEES` | — | 382 | 104.37 | 104.53 | 39,869.34 | 47.36 | 19.98% |

---

## 4. Caveats & Operational Notes

- **Integer-Share Rounding at Rs 2L Capital:** With a momentum slot of ~Rs 13,000, higher-priced stocks (such as `MTARTECH` at Rs 7,118.50 -> 1 share, `DIVISLAB` at Rs 12,721.00 -> 1 share) leave uninvested fractional slot cash in the cash balance (`21.93%` cash vs `15.0%` target reserve).
- **Ticker Coverage on Yahoo Finance:** During live fetch, `SUMICHEM.NS` had a transient SSL disconnect and `CONCOR.NS` returned no data from Yahoo Finance; `s4/data.py` handles individual ticker failures gracefully without aborting the run.
- **NSE Corporate Actions Anti-Bot:** NSE's JSON API (`corporates-corporateActions`) frequently returns empty/blocked responses outside Indian residential IPs or headless sessions (observed empty in initial `curl` test). In those cases `fetch_upcoming_dividends()` falls back to a time-bounded `yfinance` scan and, if unavailable, logs `DIVIDEND FEED SKIPPED` without crashing the pipeline.
- **2027 NSE Holiday List:** `config.json` includes full 2026 NSE holidays and major 2027 Indian market holidays; once NSE publishes the official 2027 holiday circular, `nse_holidays` in `config.json` can be updated in place.
