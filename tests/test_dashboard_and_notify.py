"""Offline unit tests for build_dashboard.py and notify.py."""

import json
import shutil
from pathlib import Path

from build_dashboard import build_dashboard
from notify import send_notification
from s4.ledger import append_trades, save_next_orders, save_state, upsert_nav_row


def _setup_sample_workspace(tmp_path: Path, n_nav_rows: int = 1) -> Path:
    shutil.copy("config.json", tmp_path / "config.json")
    data_dir = tmp_path / "data"
    state = {
        "mode": "PAPER",
        "start_date": "2026-12-11",
        "start_capital": 200000.0,
        "nifty_start": 24000.0,
        "cash": 30500.0,
        "holdings": [
            {"sleeve": "momentum", "symbol": "TCS", "qty": 3, "entry_date": "2026-12-11", "avg_cost": 4000.0},
            {"sleeve": "gold", "symbol": "GOLDBEES", "qty": 400, "entry_date": "2026-12-11", "avg_cost": 100.0},
        ],
        "pending_div_trades": [],
        "processed_div_events": [],
        "last_rebalance_month": "2026-12",
        "last_prices": {"TCS": 4100.0, "GOLDBEES": 101.0},
        "last_updated_ist": "2026-12-11 16:30:00 IST",
    }
    save_state(data_dir, state)
    append_trades(
        data_dir,
        [
            {
                "date": "2026-12-11",
                "sleeve": "momentum",
                "side": "BUY",
                "symbol": "TCS",
                "qty": 3,
                "price": 4006.0,
                "gross_val": 12018.0,
                "charges": 14.26,
                "dp_charge": 0.0,
                "net_val": 12032.26,
                "reason": "Initial momentum buy",
            }
        ],
    )
    upsert_nav_row(
        data_dir,
        {
            "date": "2026-12-11",
            "nav": 200100.0,
            "cash": 30500.0,
            "momentum_val": 129600.0,
            "gold_val": 40000.0,
            "div_val": 0.0,
            "nifty_norm": 200000.0,
        },
    )
    if n_nav_rows > 1:
        upsert_nav_row(
            data_dir,
            {
                "date": "2026-12-14",
                "nav": 199500.0,
                "cash": 30500.0,
                "momentum_val": 128600.0,
                "gold_val": 40400.0,
                "div_val": 0.0,
                "nifty_norm": 199200.0,
            },
        )
    save_next_orders(
        data_dir,
        {
            "generated_at_ist": "2026-12-11 16:30:00 IST",
            "for_date": "2026-12-11",
            "orders": [],
            "notes": "No orders today.",
        },
    )
    return tmp_path


def test_dashboard_renders_with_single_and_multiple_nav_rows(tmp_path):
    for rows in (1, 2):
        ws = tmp_path / f"ws_{rows}"
        ws.mkdir()
        _setup_sample_workspace(ws, n_nav_rows=rows)
        out = build_dashboard(ws)
        assert out.exists()
        assert (ws / "docs" / ".nojekyll").exists()
        html = out.read_text(encoding="utf-8")
        assert "PAPER TRADING" in html
        assert "Chart.js" in html or "chart.js" in html
        assert "TCS" in html
        assert "GOLDBEES" in html
        # Verify embedded JSON parses cleanly
        marker_start = html.index('<script id="s4-data" type="application/json">') + len(
            '<script id="s4-data" type="application/json">'
        )
        marker_end = html.index("</script>", marker_start)
        payload = json.loads(html[marker_start:marker_end])
        assert len(payload["equity_curve"]["dates"]) == rows


def test_notify_skips_when_secrets_unset(tmp_path, monkeypatch, capsys):
    _setup_sample_workspace(tmp_path, n_nav_rows=1)
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASS", raising=False)
    monkeypatch.delenv("ALERT_EMAIL", raising=False)

    rc = send_notification(tmp_path)
    out = capsys.readouterr().out
    assert rc == 0
    assert "email skipped (secrets not set)" in out
