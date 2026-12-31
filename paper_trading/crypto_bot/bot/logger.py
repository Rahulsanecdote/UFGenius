"""Append-only CSV trade & event logger."""
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from . import config

TRADE_FIELDS = [
    "datetime", "asset", "entry", "exit", "position_size",
    "stop_loss", "take_profit", "fees_slippage_est", "pnl",
    "approved_by", "mode", "strategy",
]
EVENT_FIELDS = ["datetime", "kind", "asset", "detail", "mode"]


def _trades_file() -> Path:
    return config.LOG_DIR / "trades.csv"


def _events_file() -> Path:
    return config.LOG_DIR / "events.csv"


def _append(path: Path, fields: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def log_trade(row: Dict[str, Any]) -> None:
    row = dict(row)
    row.setdefault("datetime", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    row.setdefault("approved_by", "RiskManager")
    row.setdefault("strategy", "EMA_CROSS")
    _append(_trades_file(), TRADE_FIELDS, row)


def log_event(kind: str, asset: str, detail: str, mode: str) -> None:
    _append(_events_file(), EVENT_FIELDS, {
        "datetime": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind, "asset": asset, "detail": detail, "mode": mode,
    })


def read_trades() -> List[Dict[str, str]]:
    tf = _trades_file()
    if not tf.exists():
        return []
    with tf.open() as f:
        return list(csv.DictReader(f))


def read_events() -> List[Dict[str, str]]:
    ef = _events_file()
    if not ef.exists():
        return []
    with ef.open() as f:
        return list(csv.DictReader(f))
