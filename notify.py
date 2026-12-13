"""Optional Gmail SMTP alert script for S4 paper-trading tracker."""

from __future__ import annotations

import argparse
import json
import os
import smtplib
import sys
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

from s4.ledger import load_nav_history, load_next_orders, load_state
from s4.strategy import is_last_trading_day_of_month, parse_holidays

IST = ZoneInfo("Asia/Kolkata")


def send_notification(base_dir: str | Path = ".", force: bool = False) -> int:
    """Send summary alert if SMTP secrets are set and orders or month-end triggered."""
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_pass = os.environ.get("SMTP_PASS", "").strip()
    alert_email = os.environ.get("ALERT_EMAIL", "").strip()

    if not (smtp_user and smtp_pass and alert_email):
        print("email skipped (secrets not set)")
        return 0

    root = Path(base_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    holidays = parse_holidays(cfg)
    today_ist = datetime.now(IST).date()
    today_str = today_ist.isoformat()

    data_dir = root / "data"
    state = load_state(data_dir) or {}
    nav_df = load_nav_history(data_dir)
    next_orders = load_next_orders(data_dir) or {}

    orders = next_orders.get("orders") or []
    has_orders_today = next_orders.get("for_date") == today_str and len(orders) > 0
    is_month_end = is_last_trading_day_of_month(today_ist, holidays)

    if not (force or has_orders_today or is_month_end):
        print("email skipped (no orders today and not month-end)")
        return 0

    start_cap = float(state.get("start_capital") or cfg.get("starting_capital", 200000.0))
    if not nav_df.empty:
        last_row = nav_df.iloc[-1]
        nav = float(last_row["nav"])
        cash = float(last_row["cash"])
        as_of = str(last_row["date"])
    else:
        nav = float(state.get("cash", start_cap))
        cash = nav
        as_of = today_str

    ret_pct = ((nav / start_cap) - 1.0) * 100.0 if start_cap > 0 else 0.0
    trigger_label = "Orders Generated" if has_orders_today else "Month-End Summary"
    subject = f"[S4 PAPER] {trigger_label} ({today_str}) | NAV Rs {nav:,.0f} ({ret_pct:+.2f}%)"

    plain_lines = [
        f"S4 Paper-Trading Tracker ({trigger_label})",
        f"Date (IST): {today_str} | Market As-Of: {as_of}",
        f"Current NAV: Rs {nav:,.2f} ({ret_pct:+.2f}%)",
        f"Cash: Rs {cash:,.2f}",
        "",
        f"Orders ({len(orders)}):",
    ]
    if orders:
        for o in orders:
            plain_lines.append(
                f"  - {o['side']} {o['qty']} {o['symbol']} ({o['sleeve']}) @ ~Rs {o['approx_price']:,.2f} | {o.get('reason', '')}"
            )
    else:
        plain_lines.append("  No orders today.")

    order_rows_html = "".join(
        f"<tr><td>{o['side']}</td><td>{o['sleeve']}</td><td><b>{o['symbol']}</b></td>"
        f"<td>{o['qty']}</td><td>Rs {o['approx_price']:,.2f}</td><td>{o.get('reason', '')}</td></tr>"
        for o in orders
    )
    orders_html = (
        f"<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse'>"
        f"<tr><th>Side</th><th>Sleeve</th><th>Symbol</th><th>Qty</th><th>Approx Price</th><th>Reason</th></tr>"
        f"{order_rows_html}</table>"
        if orders
        else "<p>No orders today.</p>"
    )
    html_body = (
        f"<html><body>"
        f"<h3>S4 Paper-Trading Tracker — {trigger_label}</h3>"
        f"<p><b>Date (IST):</b> {today_str} | <b>Market As-Of:</b> {as_of}<br>"
        f"<b>NAV:</b> Rs {nav:,.2f} ({ret_pct:+.2f}%) | <b>Cash:</b> Rs {cash:,.2f}</p>"
        f"{orders_html}"
        f"<p style='color:#666;font-size:12px'>Simulated paper trading only. Not investment advice.</p>"
        f"</body></html>"
    )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = alert_email
    msg.set_content("\n".join(plain_lines))
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as smtp:
        smtp.login(smtp_user, smtp_pass)
        smtp.send_message(msg)

    print(f"email sent ({trigger_label}, {len(orders)} orders)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Send optional S4 paper-trading email alerts.")
    parser.add_argument("--force", action="store_true", help="Send even without orders or month-end")
    args = parser.parse_args()
    return send_notification(".", force=args.force)


if __name__ == "__main__":
    sys.exit(main())
