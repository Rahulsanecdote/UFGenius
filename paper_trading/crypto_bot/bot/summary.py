"""Daily summary from logs/trades.csv, compared with buy-and-hold of the same coins (real prices).
Run:  python -m bot.summary [YYYY-MM-DD]"""
import sys
from datetime import datetime, timezone, timedelta
import requests
from . import config
from .tiers import summarize_crypto_tiers
from .logger import read_trades


def stats(pnls):
    wins, losses = [p for p in pnls if p > 0], [p for p in pnls if p <= 0]
    eq = peak = mdd = 0.0
    for p in pnls:
        eq += p
        peak = max(peak, eq)
        mdd = max(mdd, peak - eq)
    return {
        "total_trades": len(pnls),
        "win_rate": (len(wins) / len(pnls) * 100) if pnls else 0,
        "avg_win": sum(wins) / len(wins) if wins else 0,
        "avg_loss": sum(losses) / len(losses) if losses else 0,
        "pnl": sum(pnls),
        "max_drawdown": mdd,
    }


def buy_hold(symbols, day):
    start = f"{day}T00:00:00Z"
    end = (datetime.fromisoformat(day) + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    r = requests.get(
        config.DATA_URL,
        params={"symbols": ",".join(symbols), "timeframe": "15Min", "start": start, "end": end, "limit": 10000},
        timeout=20,
    )
    r.raise_for_status()
    rets = [(b[-1]["c"] / b[0]["o"] - 1) for b in r.json().get("bars", {}).values() if b]
    return sum(rets) / len(rets) * 100 if rets else None


def main():
    day = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).date().isoformat()
    trades = [t for t in read_trades() if t.get("datetime", "").startswith(day)]
    closed = [t for t in trades if str(t.get("exit", "")).strip() != ""]
    s = stats([float(t.get("pnl") or 0.0) for t in closed])
    print(f"Daily summary {day} (UTC) -- modes: {sorted({t['mode'] for t in trades}) or 'none'}")
    for k, v in s.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    pct = s["pnl"] / config.STARTING_EQUITY * 100
    syms = sorted({t["asset"] for t in trades}) or config.SYMBOLS
    try:
        bh = buy_hold(syms, day)
        print(
            f"  bot return: {pct:.2f}%  vs equal-weight buy-and-hold of {len(syms)} coins: "
            + (f"{bh:.2f}%" if bh is not None else "no data")
        )
    except Exception as e:
        print(f"  buy-and-hold comparison unavailable: {e}")
    tier_sum = summarize_crypto_tiers()
    print("  Crypto Tier Books ($100 / $200 / $500):")
    for lbl, info in tier_sum.items():
        print(
            f"    {lbl}: equity=${info['equity']:.2f} | realized_pnl=${info['realized_pnl']:+.2f} | "
            f"open={list(info['open_positions'].keys())} | risk/trade=${info['max_risk_per_trade']:.2f}"
        )


if __name__ == "__main__":
    main()
