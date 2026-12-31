"""Scanner loop: pulls 15m bars + live Alpaca quotes, evaluates Strategy Lab setups, enforces RiskManager, executes."""
from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List
from . import config, analyst, risk, logger
from .data import fetch_bars, fetch_quotes, validate_quote_vs_bar, format_crypto_price
from .executor import Executor
from .tiers import compute_crypto_tier_sizing


def write_last_cycle(summary: Dict[str, Any]) -> None:
    """Atomically write logs/last_cycle.json so routines can read the cycle result without console output."""
    import os, tempfile
    sigs = summary.get("signals", {}) or {}
    out = {
        "timestamp": summary.get("timestamp"),
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": summary.get("mode"),
        "action": summary.get("action"),
        "events": summary.get("events", []),
        "error": summary.get("error"),
        "sync_error": summary.get("sync_error"),
        "alpaca_crypto_orders_disabled": summary.get("alpaca_crypto_orders_disabled"),
        "equity": summary.get("equity"),
        "open_positions_count": len(summary.get("open_positions") or {}),
        "open_positions": summary.get("open_positions", {}),
        "signals_summary": {
            "scanned": len(sigs),
            "buy_signals": sorted(k for k, v in sigs.items() if v.get("signal") == "BUY"),
            "by_symbol": {k: {"signal": v.get("signal"), "strategy": v.get("strategy"), "price": v.get("price")} for k, v in sigs.items()},
        },
        "tier_books": summary.get("tier_books"),
    }
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(config.LOG_DIR), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(out, f, indent=2, default=str)
    os.replace(tmp, config.LOG_DIR / "last_cycle.json")


def cycle(ex: Executor) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    try:
        summary = _cycle(ex)
    except Exception as e:
        summary.setdefault("timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        summary.update({"mode": ex.mode, "action": "ERROR", "error": f"{type(e).__name__}: {e}"})
        logger.log_event("ERROR", "CYCLE", summary["error"], ex.mode)
    try:
        write_last_cycle(summary)
    except Exception as e:
        logger.log_event("ERROR", "LAST_CYCLE", f"{type(e).__name__}: {e}", ex.mode)
    return summary


def _cycle(ex: Executor) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": ex.mode,
        "action": "HOLD",
        "actions": [],
        "events": [],
        "open_positions": {},
        "tier_books": ex.tier_summary(),
        "signals": {},
    }
    if hasattr(ex, "begin_cycle"):
        ex.begin_cycle()
    ex.sync_positions()
    summary["sync_error"] = getattr(ex, "last_sync_error", None)
    summary["alpaca_crypto_orders_disabled"] = ex.state.get("alpaca_crypto_orders_disabled")
    try:
        bars = fetch_bars(config.SYMBOLS)
    except Exception as e:
        logger.log_event("ERROR", "ALL", f"fetch_bars failed: {e}", ex.mode)
        summary["error"] = str(e)
        try:
            summary["equity"] = round(ex.equity(), 2)
        except Exception:
            pass
        return summary

    try:
        quotes = fetch_quotes(config.SYMBOLS)
    except Exception:
        quotes = {}

    for sym in config.SYMBOLS:
        try:
            b = bars.get(sym, [])
            if not b:
                logger.log_event("MISSED", sym, "no bars returned", ex.mode)
                continue
            last = b[-1]
            raw_q = quotes.get(sym)
            q = validate_quote_vs_bar(raw_q, float(last["c"]))
            info = analyst.analyze_bars(b, symbol=sym)
            q_bid = float(q["bid"])
            q_ask = float(q["ask"])
            entry_ref = q_ask if q_ask > 0 else float(last["c"])
            stop_ref = float(info.get("stop") or (entry_ref * (1.0 - config.STOP_PCT)))
            summary["signals"][sym] = {
                "signal": info.get("signal"),
                "strategy": info.get("strategy"),
                "price": round(entry_ref, 6),
                "price_fmt": format_crypto_price(entry_ref),
                "quote_source": q.get("source", "live_quote"),
                "stop": round(stop_ref, 6),
                "take": round(float(info.get("take") or 0.0), 6),
                "tier_sizing": compute_crypto_tier_sizing(entry_ref, stop_ref),
            }
            bar_low = min(float(last["l"]), q_bid)
            bar_high = max(float(last["h"]), q_bid)

            # 1) Manage open position (stop / take / +1R breakeven & trailing stop / optional signal exit)
            if sym in ex.positions():
                pos = ex.positions()[sym]
                entry = float(pos["entry"])
                init_stop = float(pos.get("initial_stop", pos["stop"]))
                cur_stop = float(pos["stop"])
                take_px = float(pos["take"])
                risk_unit = max(entry - init_stop, entry * 0.01)

                if bar_low <= cur_stop:
                    reason = "trailing-stop" if pos.get("be_armed") else "stop-loss"
                    exit_ref = q_bid if (q and q_bid <= cur_stop) else cur_stop
                    pnl = ex.close(sym, exit_ref, reason, quote=q)
                    summary["action"] = "CLOSE"
                    summary["actions"].append((sym, f"CLOSE({reason})", round(pnl, 4)))
                    summary["events"].append({
                        "action": "CLOSE",
                        "symbol": sym,
                        "reason": reason,
                        "strategy": pos.get("strategy", "LAB"),
                        "exit_price": round(exit_ref, 6),
                        "pnl": round(pnl, 4),
                        "mode": pos.get("mode", ex.mode),
                    })
                    continue

                if bar_high >= take_px:
                    exit_ref = q_bid if (q and q_bid >= take_px) else take_px
                    pnl = ex.close(sym, exit_ref, "take-profit", quote=q)
                    summary["action"] = "CLOSE"
                    summary["actions"].append((sym, "CLOSE(TP)", round(pnl, 4)))
                    summary["events"].append({
                        "action": "CLOSE",
                        "symbol": sym,
                        "reason": "take-profit",
                        "strategy": pos.get("strategy", "LAB"),
                        "exit_price": round(exit_ref, 6),
                        "pnl": round(pnl, 4),
                        "mode": pos.get("mode", ex.mode),
                    })
                    continue

                if pos.get("exit_on_ema_cross") and info.get("ema_fast") and info.get("ema_slow"):
                    if info["ema_fast"] < info["ema_slow"]:
                        exit_ref = q_bid if q else float(last["c"])
                        pnl = ex.close(sym, exit_ref, "signal-exit", quote=q)
                        summary["action"] = "CLOSE"
                        summary["actions"].append((sym, "CLOSE(EXIT)", round(pnl, 4)))
                        summary["events"].append({
                            "action": "CLOSE",
                            "symbol": sym,
                            "reason": "signal-exit",
                            "strategy": pos.get("strategy", "LAB"),
                            "exit_price": round(exit_ref, 6),
                            "pnl": round(pnl, 4),
                            "mode": pos.get("mode", ex.mode),
                        })
                        continue

                # Adaptive breakeven (+1R or configured be_r) and trailing stop update
                be_r = float(pos.get("be_r") or 1.0)
                be_lock = float(pos.get("be_lock", 0.5))
                new_stop = cur_stop
                be_armed = bool(pos.get("be_armed", False))
                if not be_armed and bar_high >= entry + be_r * risk_unit:
                    new_stop = max(new_stop, entry + be_lock * risk_unit)
                    be_armed = True
                trail_r = pos.get("trail_ema9_r")
                if trail_r and info.get("ema_fast") and bar_high >= entry + float(trail_r) * risk_unit:
                    new_stop = max(new_stop, float(info["ema_fast"]))
                elif be_armed and info.get("ema_fast") and bar_high >= entry + 1.5 * risk_unit:
                    new_stop = max(new_stop, min(float(info["ema_fast"]), float(last["l"])))
                if new_stop > cur_stop:
                    ex.update_stop(sym, new_stop, be_armed=be_armed)
                continue

            # 2) Consider new entry from active Strategy Lab ensemble
            if info["signal"] == "BUY":
                plan = risk.plan_strategy_trade(
                    ex.equity(),
                    info,
                    buying_power=ex.buying_power(),
                )
                if plan["approved"]:
                    ref_px = q_ask if q else float(last["c"])
                    opened = ex.open(sym, ref_px, plan, quote=q)
                    if opened:
                        strat_name = opened.get("strategy", plan.get("strategy", "LAB"))
                        fill_px = float(opened.get("entry", ref_px))
                        summary["action"] = "OPEN"
                        summary["actions"].append((sym, f"OPEN({strat_name})", round(fill_px, 6)))
                        summary["events"].append({
                            "action": "OPEN",
                            "symbol": sym,
                            "strategy": strat_name,
                            "entry": round(fill_px, 6),
                            "qty": opened.get("qty"),
                            "stop": opened.get("stop"),
                            "take": opened.get("take"),
                            "mode": opened.get("mode", ex.mode),
                        })
                else:
                    logger.log_event("REJECTED", sym, plan["reason"], ex.mode)
        except Exception as e:
            logger.log_event("ERROR", sym, f"{type(e).__name__}: {e}", ex.mode)

    summary["equity"] = round(ex.equity(), 2)
    summary["open_positions"] = ex.positions()
    summary["tier_books"] = ex.tier_summary()
    return summary


def run_forever(max_cycles: int = 0) -> None:
    ex = Executor()
    i = 0
    while True:
        cycle(ex)
        i += 1
        if max_cycles and i >= max_cycles:
            break
        time.sleep(config.SCAN_INTERVAL_SEC)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true", help="Run a single scan cycle and exit")
    p.add_argument("--mode", default=None, help="Override BOT_MODE (SIMULATED|PAPER)")
    args = p.parse_args()
    ex = Executor(mode=args.mode)
    if args.once:
        print(json.dumps(cycle(ex), indent=2, default=str))
    else:
        run_forever()


if __name__ == "__main__":
    main()
