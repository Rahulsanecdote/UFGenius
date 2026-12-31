"""Risk Manager agent: enforces 2% max risk, 20% max notional per coin, and >= 2:1 R:R."""
from typing import Any, Dict, Optional
from . import config


def review(
    equity: float,
    entry: float,
    stop: Optional[float],
    take: Optional[float],
    max_position_pct: Optional[float] = None,
    buying_power: Optional[float] = None,
) -> Dict[str, Any]:
    if equity <= 0 or entry <= 0:
        return {"approved": False, "reason": "invalid equity or entry price"}
    if stop is None or stop <= 0 or stop >= entry:
        return {"approved": False, "reason": "missing or invalid stop-loss (must be < entry)"}
    if take is None or take <= entry:
        return {"approved": False, "reason": "missing or invalid take-profit (must be > entry)"}

    risk_per_unit = entry - stop
    reward_per_unit = take - entry
    rr = reward_per_unit / risk_per_unit
    if rr + 1e-9 < config.MIN_REWARD_RISK:
        return {"approved": False, "reason": f"R:R {rr:.2f} below minimum {config.MIN_REWARD_RISK}"}

    risk_budget_usd = equity * config.RISK_PER_TRADE
    qty_by_risk = risk_budget_usd / risk_per_unit

    # Cap per-position notional to MAX_POSITION_PCT of equity (default 20%)
    # and available non_marginable_buying_power (with 5% collar/fee buffer)
    pos_pct = config.MAX_POSITION_PCT if max_position_pct is None else float(max_position_pct)
    max_notional_usd = equity * pos_pct
    if buying_power is not None:
        bp_cap = max(0.0, float(buying_power) * config.BUYING_POWER_BUFFER)
        max_notional_usd = min(max_notional_usd, bp_cap)

    qty = min(qty_by_risk, max_notional_usd / entry)
    if qty <= 0 or (qty * entry) < 1.0:
        return {"approved": False, "reason": "insufficient buying power for minimum $1.00 crypto order"}

    notional = qty * entry
    effective_risk_usd = qty * risk_per_unit
    rt_cost_rate = 2.0 * (config.FEE_RATE + config.SLIPPAGE_RATE)
    fees_est = notional * rt_cost_rate

    return {
        "approved": True,
        "reason": f"approved (R:R={rr:.2f}, notional=${notional:.2f} <= ${max_notional_usd:.2f}, max_risk=${risk_budget_usd:.2f})",
        "qty": qty,
        "stop": stop,
        "take": take,
        "rr": rr,
        "risk_usd": qty_by_risk * risk_per_unit,
        "effective_risk_usd": effective_risk_usd,
        "notional_usd": notional,
        "max_notional_usd": max_notional_usd,
        "fees_slippage_est": fees_est,
    }


def plan_trade(
    equity: float,
    entry: float,
    stop_pct: float = config.STOP_PCT,
    max_position_pct: Optional[float] = None,
    buying_power: Optional[float] = None,
) -> Dict[str, Any]:
    stop = entry * (1.0 - stop_pct)
    take = entry + (entry - stop) * config.MIN_REWARD_RISK
    return review(
        equity,
        entry,
        stop,
        take,
        max_position_pct=max_position_pct,
        buying_power=buying_power,
    )


def plan_strategy_trade(
    equity: float,
    signal_info: Dict[str, Any],
    buying_power: Optional[float] = None,
) -> Dict[str, Any]:
    """Review and size a strategy signal (with custom stop/take/trail metadata)."""
    entry = float(signal_info.get("entry") or signal_info.get("price") or 0.0)
    stop = signal_info.get("stop")
    take = signal_info.get("take")
    if stop is None or take is None:
        plan = plan_trade(equity, entry, buying_power=buying_power)
    else:
        plan = review(equity, entry, float(stop), float(take), buying_power=buying_power)
    plan["strategy"] = signal_info.get("strategy", "EMA_CROSS")
    plan["be_r"] = signal_info.get("be_r")
    plan["be_lock"] = signal_info.get("be_lock", 0.5)
    plan["trail_ema9_r"] = signal_info.get("trail_ema9_r")
    plan["exit_on_ema_cross"] = bool(signal_info.get("exit_on_ema_cross", False))
    return plan
