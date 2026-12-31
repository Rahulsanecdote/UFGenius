"""Multi-tier crypto books ($100, $200, and $500) tracked alongside the primary Alpaca paper account."""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from . import config

CRYPTO_TIERS: Dict[str, Dict[str, Any]] = {
    "TIER_100": {
        "key": "TIER_100",
        "label": "$100",
        "tag": "100",
        "account": 100.0,
        "max_risk": 2.00,
        "daily_loss_cap": 4.00,
        "max_position_pct": 0.40,
    },
    "TIER_200": {
        "key": "TIER_200",
        "label": "$200",
        "tag": "200",
        "account": 200.0,
        "max_risk": 4.00,
        "daily_loss_cap": 8.00,
        "max_position_pct": 0.40,
    },
    "TIER_500": {
        "key": "TIER_500",
        "label": "$500",
        "tag": "500",
        "account": 500.0,
        "max_risk": 10.00,
        "daily_loss_cap": 20.00,
        "max_position_pct": 0.40,
    },
}

ACTIVE_CRYPTO_TIERS = ("TIER_100", "TIER_200", "TIER_500")


def compute_crypto_tier_sizing(entry: float, stop: float) -> Dict[str, Dict[str, Any]]:
    """Compute fractional crypto sizing for $100 ($2 risk), $200 ($4 risk), and $500 ($10 risk) books."""
    out: Dict[str, Dict[str, Any]] = {}
    e = float(entry or 0.0)
    s = float(stop or 0.0)
    stop_dist = e - s
    for t_key in ACTIVE_CRYPTO_TIERS:
        cfg = CRYPTO_TIERS[t_key]
        lbl = cfg["label"]
        if e <= 0 or s <= 0 or stop_dist <= 0:
            out[lbl] = {"qty": 0.0, "notional_usd": 0.0, "risk_usd": 0.0, "qualifies": False}
            continue
        per_unit_risk = stop_dist + 2.0 * e * (config.FEE_RATE + config.SLIPPAGE_RATE)
        qty_by_risk = float(cfg["max_risk"]) / per_unit_risk
        max_notional = float(cfg["account"]) * float(cfg["max_position_pct"])
        qty_by_cap = max_notional / e
        qty = math.floor(min(qty_by_risk, qty_by_cap) * 1_000_000) / 1_000_000
        notional = round(qty * e, 2)
        risk_usd = round(qty * per_unit_risk, 2)
        out[lbl] = {
            "qty": qty,
            "notional_usd": notional,
            "risk_usd": risk_usd,
            "qualifies": bool(qty > 0 and notional >= 1.0),
        }
    return out


def default_crypto_tier_books() -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    today_s = now_iso[:10]
    tiers_map: Dict[str, Any] = {}
    for t_key in ACTIVE_CRYPTO_TIERS:
        cfg = CRYPTO_TIERS[t_key]
        tiers_map[t_key] = {
            "key": t_key,
            "label": cfg["label"],
            "tag": cfg["tag"],
            "starting_equity": cfg["account"],
            "equity": cfg["account"],
            "max_risk": cfg["max_risk"],
            "daily_loss_cap": cfg["daily_loss_cap"],
            "realized_pnl": 0.0,
            "daily_realized_pnl": 0.0,
            "daily_date": today_s,
            "positions": {},
            "closed_positions": [],
        }
    return {
        "updated_at": now_iso,
        "tiers": tiers_map,
    }


CRYPTO_TIER_TRADE_FIELDS = [
    "datetime",
    "tier",
    "strategy",
    "asset",
    "event",
    "qty",
    "entry",
    "exit",
    "stop_loss",
    "take_profit",
    "fees_slippage_est",
    "pnl",
    "tier_equity",
    "reason",
]


def ensure_crypto_tier_trades_file(path: Optional[Path] = None) -> Path:
    """Ensure logs/tier_trades.csv exists on disk with its header row even before the first tier trade."""
    target = path or (config.LOG_DIR / "tier_trades.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size == 0:
        with target.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CRYPTO_TIER_TRADE_FIELDS)
            w.writeheader()
    return target


def load_crypto_tier_books(path: Optional[Path] = None) -> Dict[str, Any]:
    target = path or (config.LOG_DIR / "tier_books.json")
    ensure_crypto_tier_trades_file(target.parent / "tier_trades.csv")
    today_s = datetime.now(timezone.utc).date().isoformat()
    if target.exists():
        try:
            data = json.loads(target.read_text())
            if isinstance(data, dict) and "tiers" in data:
                defaults = default_crypto_tier_books()["tiers"]
                for t_key in ACTIVE_CRYPTO_TIERS:
                    if t_key not in data["tiers"]:
                        data["tiers"][t_key] = defaults[t_key]
                    else:
                        tb = data["tiers"][t_key]
                        if tb.get("daily_date") != today_s:
                            tb["daily_date"] = today_s
                            tb["daily_realized_pnl"] = 0.0
                return data
        except Exception:
            pass
    data = default_crypto_tier_books()
    save_crypto_tier_books(data, target)
    return data


def save_crypto_tier_books(state: Dict[str, Any], path: Optional[Path] = None) -> None:
    target = path or (config.LOG_DIR / "tier_books.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    target.write_text(json.dumps(state, indent=2))


def append_crypto_tier_trade(row: Dict[str, Any], path: Optional[Path] = None) -> None:
    target = ensure_crypto_tier_trades_file(path)
    with target.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CRYPTO_TIER_TRADE_FIELDS)
        w.writerow({k: row.get(k, "") for k in CRYPTO_TIER_TRADE_FIELDS})


def open_tier_positions(
    sym: str,
    fill_price: float,
    stop_px: float,
    take_px: float,
    strategy: str,
    books_path: Optional[Path] = None,
    trades_path: Optional[Path] = None,
) -> Dict[str, Any]:
    state = load_crypto_tier_books(books_path)
    sizing = compute_crypto_tier_sizing(fill_price, stop_px)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    opened: Dict[str, Any] = {}

    for t_key in ACTIVE_CRYPTO_TIERS:
        cfg = CRYPTO_TIERS[t_key]
        lbl = cfg["label"]
        tb = state["tiers"][t_key]
        if float(tb.get("daily_realized_pnl", 0.0)) <= -float(cfg["daily_loss_cap"]) + 1e-6:
            continue
        pos_map = tb.setdefault("positions", {})
        if sym in pos_map:
            continue

        used_notional = sum(float(p.get("qty", 0.0)) * float(p.get("entry", 0.0)) for p in pos_map.values())
        avail_cash = max(0.0, float(tb.get("equity", cfg["account"])) - used_notional)
        sz = sizing[lbl]
        qty = float(sz["qty"])
        if qty * fill_price > avail_cash * config.BUYING_POWER_BUFFER:
            qty = math.floor((avail_cash * config.BUYING_POWER_BUFFER / fill_price) * 1_000_000) / 1_000_000
        if qty <= 0 or qty * fill_price < 1.0:
            continue

        strat_lbl = f"{strategy}_{cfg['tag']}"
        pos_obj = {
            "symbol": sym,
            "entry": round(fill_price, 6),
            "qty": qty,
            "notional_usd": round(qty * fill_price, 2),
            "risk_usd": round(qty * max(fill_price - stop_px, 0.0), 2),
            "stop": round(stop_px, 6),
            "initial_stop": round(stop_px, 6),
            "take": round(take_px, 6),
            "strategy": strat_lbl,
            "be_armed": False,
            "opened_at": now_iso,
        }
        pos_map[sym] = pos_obj
        opened[lbl] = pos_obj

        fee_est = round(fill_price * qty * (config.FEE_RATE + config.SLIPPAGE_RATE), 4)
        append_crypto_tier_trade({
            "datetime": now_iso,
            "tier": t_key,
            "strategy": strat_lbl,
            "asset": sym,
            "event": "OPEN",
            "qty": qty,
            "entry": round(fill_price, 6),
            "exit": "",
            "stop_loss": round(stop_px, 6),
            "take_profit": round(take_px, 6),
            "fees_slippage_est": fee_est,
            "pnl": 0.0,
            "tier_equity": round(float(tb.get("equity", cfg["account"])), 4),
            "reason": f"OPEN {strat_lbl} ({lbl} book: notional ${qty*fill_price:.2f}, risk ${pos_obj['risk_usd']:.2f})",
        }, path=trades_path)

    save_crypto_tier_books(state, books_path)
    return opened


def update_tier_stops(
    sym: str,
    new_stop: float,
    be_armed: bool = True,
    books_path: Optional[Path] = None,
    trades_path: Optional[Path] = None,
) -> None:
    state = load_crypto_tier_books(books_path)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    changed = False
    for t_key in ACTIVE_CRYPTO_TIERS:
        tb = state["tiers"][t_key]
        pos_map = tb.get("positions", {})
        if sym in pos_map:
            pos = pos_map[sym]
            pos["stop"] = round(float(new_stop), 6)
            pos["be_armed"] = bool(be_armed)
            changed = True
            append_crypto_tier_trade({
                "datetime": now_iso,
                "tier": t_key,
                "strategy": pos.get("strategy", f"LAB_{CRYPTO_TIERS[t_key]['tag']}"),
                "asset": sym,
                "event": "STOP_UPDATE",
                "qty": pos.get("qty", 0.0),
                "entry": pos.get("entry", 0.0),
                "exit": "",
                "stop_loss": round(float(new_stop), 6),
                "take_profit": pos.get("take", 0.0),
                "fees_slippage_est": 0.0,
                "pnl": 0.0,
                "tier_equity": round(float(tb.get("equity", CRYPTO_TIERS[t_key]["account"])), 4),
                "reason": f"stop updated to {new_stop:.6f} (be_armed={be_armed})",
            }, path=trades_path)
    if changed:
        save_crypto_tier_books(state, books_path)


def close_tier_positions(
    sym: str,
    fill_exit: float,
    reason: str,
    books_path: Optional[Path] = None,
    trades_path: Optional[Path] = None,
) -> Dict[str, float]:
    state = load_crypto_tier_books(books_path)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pnls: Dict[str, float] = {}
    changed = False

    for t_key in ACTIVE_CRYPTO_TIERS:
        cfg = CRYPTO_TIERS[t_key]
        lbl = cfg["label"]
        tb = state["tiers"][t_key]
        pos_map = tb.get("positions", {})
        if sym not in pos_map:
            continue
        pos = pos_map.pop(sym)
        entry = float(pos["entry"])
        qty = float(pos["qty"])
        gross = (fill_exit - entry) * qty
        fees = (entry + fill_exit) * qty * (config.FEE_RATE + config.SLIPPAGE_RATE)
        pnl = round(gross - fees, 4)

        tb["realized_pnl"] = round(float(tb.get("realized_pnl", 0.0)) + pnl, 4)
        tb["daily_realized_pnl"] = round(float(tb.get("daily_realized_pnl", 0.0)) + pnl, 4)
        tb["equity"] = round(float(cfg["account"]) + float(tb["realized_pnl"]), 4)

        closed_rec = dict(pos)
        closed_rec.update({
            "exit": round(fill_exit, 6),
            "closed_at": now_iso,
            "fees_slippage_est": round(fees, 4),
            "pnl": pnl,
            "reason": reason,
        })
        tb.setdefault("closed_positions", []).append(closed_rec)
        pnls[lbl] = pnl
        changed = True

        append_crypto_tier_trade({
            "datetime": now_iso,
            "tier": t_key,
            "strategy": pos.get("strategy", f"LAB_{cfg['tag']}"),
            "asset": sym,
            "event": "CLOSE",
            "qty": qty,
            "entry": round(entry, 6),
            "exit": round(fill_exit, 6),
            "stop_loss": pos.get("stop", 0.0),
            "take_profit": pos.get("take", 0.0),
            "fees_slippage_est": round(fees, 4),
            "pnl": pnl,
            "tier_equity": tb["equity"],
            "reason": reason,
        }, path=trades_path)

    if changed:
        save_crypto_tier_books(state, books_path)
    return pnls


def summarize_crypto_tiers(books_path: Optional[Path] = None) -> Dict[str, Any]:
    state = load_crypto_tier_books(books_path)
    out: Dict[str, Any] = {}
    for t_key in ACTIVE_CRYPTO_TIERS:
        cfg = CRYPTO_TIERS[t_key]
        tb = state["tiers"][t_key]
        pos_map = tb.get("positions", {})
        used_notional = round(sum(float(p.get("qty", 0.0)) * float(p.get("entry", 0.0)) for p in pos_map.values()), 2)
        eq = round(float(tb.get("equity", cfg["account"])), 2)
        out[cfg["label"]] = {
            "tier": t_key,
            "starting_equity": cfg["account"],
            "equity": eq,
            "realized_pnl": round(float(tb.get("realized_pnl", 0.0)), 4),
            "daily_realized_pnl": round(float(tb.get("daily_realized_pnl", 0.0)), 4),
            "max_risk_per_trade": cfg["max_risk"],
            "daily_loss_cap": cfg["daily_loss_cap"],
            "deployed_notional": used_notional,
            "available_cash": round(max(0.0, eq - used_notional), 2),
            "open_positions": pos_map,
            "closed_count": len(tb.get("closed_positions", [])),
        }
    return out
