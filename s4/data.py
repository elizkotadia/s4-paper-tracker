"""Market data fetching: Nifty 500 universe, yfinance prices, and dividend feeds."""

from __future__ import annotations

import atexit
import concurrent.futures
import csv
import io
import logging
import os
import re
import shutil
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

NIFTY500_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
]

NSE_HOMEPAGE_URL = "https://www.nseindia.com"
NSE_CORP_ACTIONS_URL = "https://www.nseindia.com/api/corporates-corporateActions?index=equities"
NSE_BHAVCOPY_URL_TMPL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
NSE_INDEX_CLOSE_URL_TMPL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{ddmmyyyy}.csv"
_YF_CACHE_CONFIGURED = False

ETF_SUFFIXES = ("BEES", "ETF", "IETF", "LIQUID", "CASE")
DIV_AMOUNT_RE = re.compile(
    r"(?:interim|final|special)?\s*dividend[^0-9]*?(?:rs\.?|re\.?|inr)?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def is_etf_symbol(symbol: str) -> bool:
    """Return True if symbol looks like an ETF / liquid fund rather than a stock."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return True
    if sym == "GOLDBEES":
        return True
    if "ETF" in sym:
        return True
    return sym.endswith(ETF_SUFFIXES)


def _parse_universe_csv(text: str) -> pd.DataFrame:
    """Parse raw Nifty 500 CSV text (remote or bundled) into standard columns."""
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in reader:
        sym = (row.get("symbol") or row.get("Symbol") or "").strip().upper()
        series = (row.get("Series") or row.get("series") or "EQ").strip().upper()
        company = (row.get("company") or row.get("Company Name") or "").strip()
        industry = (row.get("industry") or row.get("Industry") or "").strip()
        if not sym or sym in seen:
            continue
        if series and series != "EQ":
            continue
        if is_etf_symbol(sym):
            continue
        seen.add(sym)
        rows.append({"symbol": sym, "company": company, "industry": industry})
    return pd.DataFrame(rows, columns=["symbol", "company", "industry"])


def load_universe(
    csv_path: str | Path,
    refresh: bool = True,
    persist_refresh: bool = False,
) -> pd.DataFrame:
    """Load Nifty 500 universe, attempting a live refresh and falling back silently to csv_path."""
    path = Path(csv_path)
    if refresh:
        for url in NIFTY500_URLS:
            try:
                resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12)
                resp.raise_for_status()
                df = _parse_universe_csv(resp.text)
                if len(df) >= 400:
                    logger.info("Refreshed Nifty 500 universe (%d symbols) from %s", len(df), url)
                    if persist_refresh:
                        df.to_csv(path, index=False)
                    return df
                logger.warning("Universe response from %s had only %d rows; ignoring", url, len(df))
            except Exception as exc:
                logger.warning("Universe refresh failed from %s (%s); trying next/fallback", url, exc)

    if not path.exists():
        raise FileNotFoundError(f"Bundled universe file not found: {path}")
    df = _parse_universe_csv(path.read_text(encoding="utf-8"))
    logger.info("Loaded bundled universe (%d symbols) from %s", len(df), path)
    return df


def _extract_ticker_series(
    raw: pd.DataFrame,
    yf_ticker: str,
    field: str,
    single_ticker: bool,
) -> pd.Series | None:
    """Extract Close or Volume Series from yfinance output across MultiIndex layouts."""
    if raw is None or raw.empty:
        return None
    if not isinstance(raw.columns, pd.MultiIndex):
        if single_ticker and field in raw.columns:
            return pd.to_numeric(raw[field], errors="coerce")
        return None

    lvl0 = raw.columns.get_level_values(0)
    lvl1 = raw.columns.get_level_values(1)
    if yf_ticker in lvl0:
        sub = raw[yf_ticker]
        if isinstance(sub, pd.DataFrame) and field in sub.columns:
            return pd.to_numeric(sub[field], errors="coerce")
    if field in lvl0 and yf_ticker in lvl1:
        sub = raw[field]
        if isinstance(sub, pd.DataFrame) and yf_ticker in sub.columns:
            return pd.to_numeric(sub[yf_ticker], errors="coerce")
    return None


def _normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Convert DatetimeIndex to tz-naive normalized midnight timestamps."""
    dt = pd.to_datetime(idx)
    if getattr(dt, "tz", None) is not None:
        dt = dt.tz_localize(None)
    return dt.normalize()


def _configure_yf_cache() -> None:
    """Use a per-process yfinance cache directory to avoid sqlite 'database is locked' errors."""
    global _YF_CACHE_CONFIGURED
    if _YF_CACHE_CONFIGURED:
        return
    try:
        cache_dir = tempfile.mkdtemp(prefix=f"s4_yf_cache_{os.getpid()}_")
        atexit.register(shutil.rmtree, cache_dir, True)
        if hasattr(yf, "set_tz_cache_location"):
            yf.set_tz_cache_location(cache_dir)
        elif hasattr(yf, "cache") and hasattr(yf.cache, "set_cache_location"):
            yf.cache.set_cache_location(cache_dir)
        _YF_CACHE_CONFIGURED = True
    except Exception as exc:
        logger.debug("Unable to configure per-process yfinance cache dir: %s", exc)


def _store_ticker_series(
    raw: pd.DataFrame,
    yf_ticker: str,
    single: bool,
    close_cols: dict[str, pd.Series],
    vol_cols: dict[str, pd.Series],
) -> None:
    """Extract Close and Volume series for `yf_ticker` into `close_cols`/`vol_cols`."""
    c_ser = _extract_ticker_series(raw, yf_ticker, "Close", single)
    if c_ser is not None:
        c_ser = c_ser.dropna()
        if not c_ser.empty:
            close_cols[yf_ticker] = c_ser
    v_ser = _extract_ticker_series(raw, yf_ticker, "Volume", single)
    if v_ser is not None:
        v_ser = v_ser.dropna()
        if not v_ser.empty:
            vol_cols[yf_ticker] = v_ser


def fetch_prices(
    symbols: Iterable[str],
    gold_symbol: str = "GOLDBEES",
    benchmark_symbol: str = "^NSEI",
    lookback_calendar_days: int = 450,
    chunk_size: int = 60,
    max_retries: int = 3,
    as_of_date: date | None = None,
    threads: bool = False,
    drop_incomplete_trailing: bool = True,
    ffill_gold: bool = True,
    strict: bool = True,
) -> dict:
    """Batch-download adjusted daily close and volume data via yfinance."""
    _configure_yf_cache()

    eq_syms = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    yf_to_sym: dict[str, str] = {f"{s}.NS": s for s in eq_syms}
    gold_yf = f"{gold_symbol}.NS"
    all_yf = list(yf_to_sym.keys()) + [gold_yf, benchmark_symbol]

    ref_date = as_of_date or date.today()
    start_dt = ref_date - timedelta(days=lookback_calendar_days)
    # yfinance `end` is exclusive, so add 1 day to include ref_date if trading has closed
    end_dt = ref_date + timedelta(days=1)

    close_cols: dict[str, pd.Series] = {}
    vol_cols: dict[str, pd.Series] = {}

    chunks = [all_yf[i : i + chunk_size] for i in range(0, len(all_yf), chunk_size)]
    for idx, chunk in enumerate(chunks, start=1):
        raw = pd.DataFrame()
        for attempt in range(1, max_retries + 1):
            try:
                raw = yf.download(
                    tickers=chunk,
                    start=start_dt.isoformat(),
                    end=end_dt.isoformat(),
                    auto_adjust=True,
                    threads=threads,
                    progress=False,
                    group_by="ticker",
                )
                if raw is not None and not raw.empty:
                    break
            except Exception as exc:
                logger.warning(
                    "yfinance chunk %d/%d attempt %d failed: %s",
                    idx,
                    len(chunks),
                    attempt,
                    exc,
                )
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

        if raw is not None and not raw.empty:
            raw = raw.copy()
            raw.index = _normalize_date_index(raw.index)
            raw = raw[~raw.index.duplicated(keep="last")].sort_index()
            single = len(chunk) == 1
            for yf_ticker in chunk:
                _store_ticker_series(raw, yf_ticker, single, close_cols, vol_cols)
        else:
            logger.warning("Empty yfinance chunk %d/%d", idx, len(chunks))

        missing_in_chunk = [t for t in chunk if t not in close_cols]
        if missing_in_chunk and (len(chunk) <= 25 or len(missing_in_chunk) <= 25):
            for yf_ticker in missing_in_chunk:
                for retry_idx in range(1, 3):
                    try:
                        s_raw = yf.download(
                            tickers=yf_ticker,
                            start=start_dt.isoformat(),
                            end=end_dt.isoformat(),
                            auto_adjust=True,
                            threads=False,
                            progress=False,
                        )
                        if s_raw is not None and not s_raw.empty:
                            s_raw = s_raw.copy()
                            s_raw.index = _normalize_date_index(s_raw.index)
                            s_raw = s_raw[~s_raw.index.duplicated(keep="last")].sort_index()
                            _store_ticker_series(s_raw, yf_ticker, True, close_cols, vol_cols)
                            if yf_ticker in close_cols:
                                break
                    except Exception as exc:
                        logger.warning(
                            "yfinance single-ticker retry %d for %s failed: %s",
                            retry_idx,
                            yf_ticker,
                            exc,
                        )
                    if retry_idx < 2:
                        time.sleep(0.5)

    if strict:
        if benchmark_symbol not in close_cols:
            raise RuntimeError(f"Missing benchmark data for {benchmark_symbol}")
        if gold_yf not in close_cols:
            raise RuntimeError(f"Missing gold ETF data for {gold_yf}")

    if benchmark_symbol in close_cols:
        nifty_close = close_cols[benchmark_symbol].sort_index()
        nifty_close = nifty_close[nifty_close.index.date <= ref_date]
        if strict and nifty_close.empty:
            raise RuntimeError(f"No benchmark rows on or before {ref_date}")
        market_dates = nifty_close.index
    else:
        all_ts = sorted({ts for ser in close_cols.values() for ts in ser.index if ts.date() <= ref_date})
        market_dates = pd.DatetimeIndex(all_ts)
        nifty_close = pd.Series(np.nan, index=market_dates, dtype="float64")

    if market_dates.empty:
        return {
            "close": pd.DataFrame(dtype="float64"),
            "volume": pd.DataFrame(dtype="float64"),
            "gold_close": pd.Series(dtype="float64"),
            "nifty_close": pd.Series(dtype="float64"),
            "latest_date": None,
        }

    eq_close_dict = {
        sym: close_cols[yf_t].reindex(market_dates)
        for yf_t, sym in yf_to_sym.items()
        if yf_t in close_cols
    }
    eq_vol_dict = {
        sym: vol_cols[yf_t].reindex(market_dates)
        for yf_t, sym in yf_to_sym.items()
        if yf_t in vol_cols
    }

    close_df = pd.DataFrame(eq_close_dict, index=market_dates).astype("float64")
    volume_df = pd.DataFrame(eq_vol_dict, index=market_dates).astype("float64")
    if gold_yf in close_cols:
        gold_ser = close_cols[gold_yf].reindex(market_dates)
        gold_close = (gold_ser.ffill() if ffill_gold else gold_ser).astype("float64")
    else:
        gold_close = pd.Series(np.nan, index=market_dates, dtype="float64")

    # Drop trailing date if virtually no equity tickers have data yet (e.g., partial intraday)
    if drop_incomplete_trailing and len(close_df) > 1:
        n_cols = max(1, close_df.shape[1])
        min_valid = max(1, int(0.1 * n_cols)) if n_cols < 100 else max(10, int(0.1 * n_cols))
        last_valid = int(close_df.iloc[-1].notna().sum())
        if last_valid < min_valid:
            logger.warning(
                "Dropping incomplete trailing market date %s (%d valid equities)",
                market_dates[-1].date(),
                last_valid,
            )
            market_dates = market_dates[:-1]
            close_df = close_df.iloc[:-1]
            volume_df = volume_df.iloc[:-1]
            gold_close = gold_close.iloc[:-1]
            nifty_close = nifty_close.iloc[:-1]

    latest_date = market_dates[-1].date()
    return {
        "close": close_df,
        "volume": volume_df,
        "gold_close": gold_close,
        "nifty_close": nifty_close,
        "latest_date": latest_date,
    }


def parse_nse_bhavcopy_csv(text: str) -> dict[str, float]:
    """Parse NSE sec_bhavdata_full_DDMMYYYY.csv into {SYMBOL: CLOSE_PRICE}."""
    eq_prices: dict[str, float] = {}
    be_prices: dict[str, float] = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        clean = {str(k).strip().upper(): str(v).strip() for k, v in row.items() if k is not None}
        sym = clean.get("SYMBOL", "").upper()
        series = clean.get("SERIES", "").upper()
        close_raw = clean.get("CLOSE_PRICE", "")
        if not sym or not close_raw or close_raw == "-":
            continue
        try:
            px = float(close_raw)
        except ValueError:
            continue
        if not np.isfinite(px) or px <= 0:
            continue
        if series == "EQ":
            eq_prices[sym] = px
        elif series == "BE":
            be_prices[sym] = px

    for sym, px in be_prices.items():
        eq_prices.setdefault(sym, px)
    return eq_prices


def fetch_nse_bhavcopy_closes(target_date: date, timeout: int = 15) -> dict[str, float]:
    """Fetch official NSE EOD equity/ETF close prices for `target_date`."""
    url = NSE_BHAVCOPY_URL_TMPL.format(ddmmyyyy=target_date.strftime("%d%m%Y"))
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=timeout)
        resp.raise_for_status()
        prices = parse_nse_bhavcopy_csv(resp.text)
        logger.info("Fetched %d NSE bhavcopy closes for %s", len(prices), target_date.isoformat())
        return prices
    except Exception as exc:
        logger.warning("NSE bhavcopy fetch failed for %s (%s): %s", target_date.isoformat(), url, exc)
        return {}


def parse_nse_index_close_csv(text: str, index_name: str = "Nifty 50") -> float | None:
    """Parse NSE ind_close_all_DDMMYYYY.csv and return Closing Index Value for `index_name`."""
    target = index_name.strip().lower()
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        clean = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k is not None}
        if clean.get("index name", "").lower() != target:
            continue
        raw_val = clean.get("closing index value", "")
        if not raw_val or raw_val == "-":
            return None
        try:
            val = float(raw_val)
        except ValueError:
            return None
        return val if np.isfinite(val) and val > 0 else None
    return None


def fetch_nse_index_close(
    target_date: date,
    index_name: str = "Nifty 50",
    timeout: int = 15,
) -> float | None:
    """Fetch official NSE EOD index close value for `target_date`."""
    url = NSE_INDEX_CLOSE_URL_TMPL.format(ddmmyyyy=target_date.strftime("%d%m%Y"))
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=timeout)
        resp.raise_for_status()
        val = parse_nse_index_close_csv(resp.text, index_name=index_name)
        if val is not None:
            logger.info("Fetched NSE %s close %.2f for %s", index_name, val, target_date.isoformat())
        return val
    except Exception as exc:
        logger.warning("NSE index close fetch failed for %s (%s): %s", target_date.isoformat(), url, exc)
        return None


def parse_dividend_amount(subject: str) -> float | None:
    """Extract rupee dividend amount from an NSE corporate action subject string."""
    if not subject:
        return None
    text = str(subject)
    if "dividend" not in text.lower():
        return None
    match = DIV_AMOUNT_RE.search(text)
    if not match:
        return None
    try:
        amt = float(match.group(1))
        return amt if amt > 0 else None
    except ValueError:
        return None


def _fetch_nse_dividends(universe_set: set[str], as_of_date: date) -> list[dict] | None:
    """Attempt to read upcoming dividends from NSE corporate actions JSON API."""
    headers = dict(BROWSER_HEADERS)
    headers["Accept"] = "application/json,text/plain,*/*"
    headers["Referer"] = "https://www.nseindia.com/companies-listing/corporate-filings-actions"

    session = requests.Session()
    session.get(NSE_HOMEPAGE_URL, headers=BROWSER_HEADERS, timeout=8)
    resp = session.get(NSE_CORP_ACTIONS_URL, headers=headers, timeout=10)
    resp.raise_for_status()
    if not resp.text.strip().startswith("["):
        return None
    items = resp.json()
    if not isinstance(items, list):
        return None

    events: list[dict] = []
    for item in items:
        sym = str(item.get("symbol") or "").strip().upper()
        if sym not in universe_set:
            continue
        amt = parse_dividend_amount(str(item.get("subject") or ""))
        if amt is None:
            continue
        ex_raw = str(item.get("exDate") or "").strip()
        if not ex_raw or ex_raw == "-":
            continue
        ex_dt: date | None = None
        for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                ex_dt = datetime.strptime(ex_raw, fmt).date()
                break
            except ValueError:
                continue
        if ex_dt is None or ex_dt < as_of_date:
            continue
        events.append({"symbol": sym, "ex_date": ex_dt, "amount": amt, "source": "nse"})
    return events


def _check_yf_single_dividend(sym: str, as_of_date: date, max_horizon: date) -> dict | None:
    """Best-effort check of one ticker's upcoming ex-dividend date via yfinance."""
    try:
        tk = yf.Ticker(f"{sym}.NS")
        cal = tk.calendar
        ex_dt: date | None = None
        amt: float | None = None

        if isinstance(cal, dict):
            raw_ex = cal.get("Ex-Dividend Date") or cal.get("exDividendDate")
            if isinstance(raw_ex, (datetime, pd.Timestamp)):
                ex_dt = raw_ex.date()
            elif isinstance(raw_ex, date):
                ex_dt = raw_ex
            raw_amt = cal.get("Dividend Rate") or cal.get("dividendRate")
            if raw_amt is not None and np.isfinite(float(raw_amt)):
                amt = float(raw_amt)

        if ex_dt is None or ex_dt < as_of_date or ex_dt > max_horizon:
            return None
        if amt is None or amt <= 0:
            info = tk.fast_info if hasattr(tk, "fast_info") else None
            _ = info
            return None
        return {"symbol": sym, "ex_date": ex_dt, "amount": amt, "source": "yfinance"}
    except Exception:
        return None


def fetch_upcoming_dividends(
    universe_symbols: Iterable[str],
    as_of_date: date,
    max_yf_seconds: float = 20.0,
) -> list[dict]:
    """Fetch upcoming dividend events with NSE primary feed and bounded yfinance fallback."""
    universe_set = {str(s).strip().upper() for s in universe_symbols if str(s).strip()}
    if not universe_set:
        return []

    try:
        nse_events = _fetch_nse_dividends(universe_set, as_of_date)
        if nse_events is not None:
            logger.info("Fetched %d upcoming dividend events from NSE API", len(nse_events))
            return nse_events
    except Exception as exc:
        logger.warning("NSE dividend API unavailable (%s); trying yfinance fallback", exc)

    # Best-effort bounded yfinance fallback
    events: list[dict] = []
    max_horizon = as_of_date + timedelta(days=20)
    try:
        deadline = time.monotonic() + max_yf_seconds
        syms = sorted(universe_set)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(_check_yf_single_dividend, s, as_of_date, max_horizon): s for s in syms}
            for fut in concurrent.futures.as_completed(futures, timeout=max_yf_seconds):
                if time.monotonic() > deadline:
                    break
                try:
                    res = fut.result(timeout=1.0)
                    if res is not None:
                        events.append(res)
                except Exception:
                    continue
        if events:
            logger.info("Fetched %d upcoming dividend events from yfinance fallback", len(events))
            return events
    except Exception as exc:
        logger.warning("yfinance dividend fallback failed (%s)", exc)

    logger.warning("DIVIDEND FEED SKIPPED")
    return []
