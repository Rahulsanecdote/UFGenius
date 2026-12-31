"""RiskGuard rules for the $30 Robinhood account (adapted from UFGenius executor.RiskGuard).
Reads /workspace/trading/robinhood_trades.csv (time,symbol,side,qty,price,stop,lane,reason,realized_pnl,running_pnl)."""
from __future__ import annotations
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
from .bars import ET

TRADES_CSV = "/workspace/trading/robinhood_trades.csv"


@dataclass
class RiskParams:
    account: float = 30.0
    max_risk_per_trade: float = 0.60
    daily_loss_cap: float = 1.20
    cooldown_min: int = 30
    pdt_limit: int = 3          # max day trades in rolling 5 business days
    whole_shares: bool = True   # broker rejects stops on fractional shares


def load_trades(path: str = TRADES_CSV) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=["time", "symbol", "side", "qty", "price", "realized_pnl"])
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["realized_pnl"] = pd.to_numeric(df.get("realized_pnl"), errors="coerce").fillna(0.0)
    return df.dropna(subset=["time"])


def day_trades(trades: pd.DataFrame, now: datetime) -> list[tuple]:
    """(date, symbol) pairs with a buy and a sell on the same day within the last 5 business days."""
    if trades.empty:
        return []
    start = (pd.Timestamp(now.date()) - pd.offsets.BDay(4)).date()
    t = trades[trades["time"].dt.date >= start]
    out = []
    for (d, s), g in t.groupby([t["time"].dt.date, "symbol"]):
        sides = set(g["side"].str.lower())
        if "buy" in sides and "sell" in sides:
            buys = g[g.side.str.lower() == "buy"]["time"].min()
            sells = g[g.side.str.lower() == "sell"]["time"].max()
            if sells >= buys:
                out.append((str(d), s))
    return sorted(out)


def size(entry: float, stop: float, p: RiskParams = RiskParams(), cash: Optional[float] = None) -> dict:
    cash = p.account if cash is None else cash
    rps = entry - stop
    if entry <= 0 or rps <= 0:
        return {"shares": 0, "reason": "invalid entry/stop"}
    by_risk = p.max_risk_per_trade / rps
    by_cash = cash / entry
    sh = min(by_risk, by_cash)
    sh = math.floor(sh + 1e-9) if p.whole_shares else round(sh, 4)
    if sh < 1 and p.whole_shares:
        why = (f"1 share risks ${rps:.2f} > ${p.max_risk_per_trade:.2f}" if by_risk < 1
               else f"1 share costs ${entry:.2f} > cash ${cash:.2f}")
        return {"shares": 0, "reason": why}
    return {"shares": sh, "risk_usd": round(sh * rps, 2), "cost_usd": round(sh * entry, 2),
            "risk_per_share": round(rps, 4), "reason": "ok"}


def guard(trades: pd.DataFrame, now: Optional[datetime] = None, p: RiskParams = RiskParams(),
          holding_overnight_ok: bool = False) -> dict:
    """Account-level gate. `holding_overnight_ok`: if True, an entry that would only be a day trade
    on exit is still allowed at the PDT limit (caller commits to hold overnight)."""
    now = now or datetime.now(ET).replace(tzinfo=None)
    now = now.replace(tzinfo=None)
    today = trades[trades["time"].dt.date == now.date()] if not trades.empty else trades
    realized = float(today["realized_pnl"].sum()) if not today.empty else 0.0
    dts = day_trades(trades, now)
    reasons = []
    if realized <= -p.daily_loss_cap:
        reasons.append(f"daily loss cap hit: ${realized:.2f} <= -${p.daily_loss_cap:.2f}")
    losses = today[(today["side"].str.lower() == "sell") & (today["realized_pnl"] < 0)] if not today.empty else today
    cooldown_until = None
    if not losses.empty:
        cu = losses["time"].max() + timedelta(minutes=p.cooldown_min)
        if now < cu:
            cooldown_until = cu.strftime("%H:%M")
            reasons.append(f"cooldown after loss until {cooldown_until}")
    if len(dts) >= p.pdt_limit and not holding_overnight_ok:
        reasons.append(f"PDT: {len(dts)} day trades in rolling 5 days (limit {p.pdt_limit}); no same-day round trips")
    return {"allowed": not reasons, "reasons": reasons, "realized_today": round(realized, 2),
            "day_trades_5d": len(dts), "day_trade_list": dts, "cooldown_until": cooldown_until}
