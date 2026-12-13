# S4 Paper-Trading Tracker

An independent, automated paper-trading tracker for **Strategy S4** on Indian equities (NSE Nifty 500 + GOLDBEES). It runs locally on macOS or automatically in GitHub Actions and publishes a self-contained static dashboard to `docs/index.html`.

## What Strategy S4 Is (In Simple Words)

Strategy S4 splits capital across three sleeves starting with **Rs 2,00,000** in paper money:

1. **Momentum Sleeve (65%, 10 stocks):**
   - Filters the Nifty 500 down to the **top 200** stocks by 126-day average daily rupee turnover (excluding ETFs, thinly traded stocks with `<200` valid days, or stocks with `> ±40%` single-day price jumps).
   - Ranks those 200 stocks by 1-year price return (`M0 = Close[t] / Close[t-252] - 1`).
   - Rebalances **only on the 1st trading day of each month**: keeps any held stock still ranked `<= 20` (with zero trims or top-ups), exits stocks ranked `> 20`, and fills open slots up to 10 with the highest-ranked unowned stocks.
2. **Gold Sleeve (20%, `GOLDBEES.NS`):**
   - Allocates 20% to Gold ETF on setup. On monthly rebalance, it does nothing if gold's weight stays inside **15%–25%**, and rebalances back to 20% only when it drifts outside that band.
3. **Cash / Dividend Capture Sleeve (15% reserve):**
   - Holds ~15% cash reserve and opportunistically captures high-yield upcoming dividends (`>= 3.0%` yield, minimum Rs 5,000 ticket) by buying at `T-5` trading days before ex-date and exiting at `T-1` trading days.
4. **Realistic Paper Fills & Costs:**
   - Uses latest available close with slippage (`15 bps` momentum/gold, `30 bps` dividend) and April 2026 Indian delivery charges (STT `0.10%` each side, stamp duty `0.015%` buy, NSE txn `0.00297%`, SEBI `0.0001%`, 18% GST on txn+SEBI, and `Rs 15.93` DP fee per sell symbol per day).

## Local Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Preview initial portfolio without writing files
python run_s4.py --dry-run

# 2. Initialize paper-trading ledger and build dashboard
python run_s4.py --init-paper

# 3. Run EOD mark-to-market & rebuild dashboard
python run_s4.py --phase post

# 4. Open the dashboard locally (macOS)
open docs/index.html
```

Scheduled modes:
- `python run_s4.py --phase pre` — checks dividend exits/entries and 1st-of-month rebalance (skips weekends/holidays, idempotent if run multiple times on the same day).
- `python run_s4.py --phase post` — updates end-of-day NAV vs Nifty 50 in `data/nav_history.csv` and rebuilds `docs/index.html`.
- `python run_s4.py --phase both` — runs `pre` followed by `post`.

Run unit tests (offline, synthetic data):
```bash
pip install pytest
python -m pytest -q
```

## How GitHub Actions Runs It

The workflow [`.github/workflows/s4-tracker.yml`](.github/workflows/s4-tracker.yml) runs on `ubuntu-latest` (Python 3.11) on weekdays:
- **08:45 IST (`15 3 * * 1-5` UTC)** → `python run_s4.py --phase pre`
- **16:30 IST (`0 11 * * 1-5` UTC)** → `python run_s4.py --phase post`
- **Manual (`workflow_dispatch`)** → lets you pick `both`, `pre`, or `post`.

After each run, it executes `python notify.py` and commits updated `data/` and `docs/` files back to `main` only when changes exist.

## Enable GitHub Pages

1. Push this repository to GitHub.
2. Open **Settings → Pages** in your GitHub repository.
3. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select branch **`main`** and folder **`/docs`**, then click **Save**.

## Optional Gmail Alerts (3 Steps)

If you want email alerts whenever paper orders are generated or on the last trading day of the month:
1. Enable **2-Factor Authentication (2FA)** on your Google account and create a **Gmail App Password**.
2. In your GitHub repository (**Settings → Secrets and variables → Actions**), add three repository secrets: `SMTP_USER`, `SMTP_PASS`, and `ALERT_EMAIL`.
3. Done — `notify.py` will automatically send emails when triggered and silently skip if secrets are not configured.

## Disclaimer

This project is strictly for **paper trading, education, and strategy tracking**. It is **not investment advice**. No real orders are placed and no brokerage account is connected.
