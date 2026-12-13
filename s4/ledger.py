"""Persistence helpers for S4 state.json, nav_history.csv, trades.csv, and next_orders.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

NAV_COLUMNS = [
    "date",
    "nav",
    "cash",
    "momentum_val",
    "gold_val",
    "div_val",
    "nifty_norm",
    "drawdown_pct",
]

TRADE_COLUMNS = [
    "date",
    "sleeve",
    "side",
    "symbol",
    "qty",
    "price",
    "gross_val",
    "charges",
    "dp_charge",
    "net_val",
    "reason",
]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def state_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "state.json"


def nav_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "nav_history.csv"


def trades_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "trades.csv"


def next_orders_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "next_orders.json"


def load_state(data_dir: str | Path) -> dict[str, Any] | None:
    p = state_path(data_dir)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_state(data_dir: str | Path, state: dict[str, Any]) -> Path:
    p = state_path(data_dir)
    _atomic_write_text(p, json.dumps(state, indent=2, sort_keys=False) + "\n")
    return p


def load_trades(data_dir: str | Path) -> pd.DataFrame:
    p = trades_path(data_dir)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    df = pd.read_csv(p)
    for col in TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0 if col in ("qty", "price", "gross_val", "charges", "dp_charge", "net_val") else ""
    return df[TRADE_COLUMNS]


def ensure_trades_file(data_dir: str | Path) -> Path:
    p = trades_path(data_dir)
    if not p.exists():
        df = pd.DataFrame(columns=TRADE_COLUMNS)
        _atomic_write_text(p, df.to_csv(index=False))
    return p


def append_trades(data_dir: str | Path, trades: list[dict[str, Any]]) -> Path:
    p = trades_path(data_dir)
    existing = load_trades(data_dir)
    if not trades:
        if not p.exists():
            _atomic_write_text(p, existing.to_csv(index=False))
        return p
    new_df = pd.DataFrame(trades)
    for col in TRADE_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = ""
    new_df = new_df[TRADE_COLUMNS]
    combined = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df
    _atomic_write_text(p, combined.to_csv(index=False))
    return p


def load_nav_history(data_dir: str | Path) -> pd.DataFrame:
    p = nav_path(data_dir)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=NAV_COLUMNS)
    df = pd.read_csv(p)
    for col in NAV_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0 if col != "date" else ""
    return df[NAV_COLUMNS]


def upsert_nav_row(data_dir: str | Path, row: dict[str, Any]) -> pd.DataFrame:
    """Insert or replace NAV row for `row['date']`, sort by date, and recompute drawdown_pct."""
    p = nav_path(data_dir)
    df = load_nav_history(data_dir)
    row_date = str(row["date"])
    if not df.empty:
        df = df[df["date"].astype(str) != row_date].copy()

    new_row = {
        "date": row_date,
        "nav": round(float(row["nav"]), 2),
        "cash": round(float(row["cash"]), 2),
        "momentum_val": round(float(row["momentum_val"]), 2),
        "gold_val": round(float(row["gold_val"]), 2),
        "div_val": round(float(row["div_val"]), 2),
        "nifty_norm": round(float(row["nifty_norm"]), 2),
        "drawdown_pct": 0.0,
    }
    combined = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True) if not df.empty else pd.DataFrame([new_row])
    combined["date"] = combined["date"].astype(str)
    combined = combined.sort_values("date").reset_index(drop=True)
    peak = combined["nav"].astype(float).cummax()
    combined["drawdown_pct"] = ((combined["nav"].astype(float) / peak - 1.0) * 100.0).round(2)
    combined = combined[NAV_COLUMNS]
    _atomic_write_text(p, combined.to_csv(index=False))
    return combined


def load_next_orders(data_dir: str | Path) -> dict[str, Any] | None:
    p = next_orders_path(data_dir)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_next_orders(data_dir: str | Path, payload: dict[str, Any]) -> Path:
    p = next_orders_path(data_dir)
    _atomic_write_text(p, json.dumps(payload, indent=2) + "\n")
    return p
