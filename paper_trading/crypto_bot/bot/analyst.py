"""Technical Analyst agent: EMA(9)/EMA(21), RSI(14), and Adaptive Strategy Lab."""
from typing import Any, Dict, List, Optional, Sequence, Union
from . import config


def ema(values: Sequence[float], period: int) -> List[float]:
    if not values or period <= 0:
        return []
    k = 2.0 / (period + 1)
    out = [float(values[0])]
    for v in values[1:]:
        out.append(float(v) * k + out[-1] * (1 - k))
    return out


def rsi(values: Sequence[float], period: int = 14) -> Optional[float]:
    if len(values) < period + 1:
        return None
    gains, losses = [], []
    for i in range(1, len(values)):
        d = float(values[i]) - float(values[i - 1])
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    for g, l in zip(gains[period:], losses[period:]):
        avg_g = (avg_g * (period - 1) + g) / period
        avg_l = (avg_l * (period - 1) + l) / period
    if avg_l == 0:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def analyze(closes_or_bars: Sequence[Union[float, Dict[str, Any]]]) -> Dict[str, Any]:
    """Analyze either a 1D sequence of close prices (legacy/unit-test mode)
    or a sequence of 15m OHLCV bar dicts (Strategy Lab mode)."""
    if closes_or_bars and isinstance(closes_or_bars[0], dict):
        return analyze_bars(closes_or_bars)  # type: ignore[arg-type]

    closes = [float(x) for x in closes_or_bars]  # type: ignore[arg-type]
    need = max(config.EMA_SLOW + 2, config.RSI_PERIOD + 2)
    if len(closes) < need:
        return {"signal": "HOLD", "strategy": "EMA_CROSS", "reason": f"need >={need} bars, got {len(closes)}"}
    ef = ema(closes, config.EMA_FAST)
    es = ema(closes, config.EMA_SLOW)
    r = rsi(closes, config.RSI_PERIOD)
    price = float(closes[-1])
    cross_up = ef[-2] <= es[-2] and ef[-1] > es[-1]
    cross_dn = ef[-2] >= es[-2] and ef[-1] < es[-1]
    info = {
        "price": price,
        "ema_fast": ef[-1],
        "ema_slow": es[-1],
        "rsi": r,
        "strategy": "EMA_CROSS",
    }
    if cross_up and r is not None and config.RSI_MIN <= r <= config.RSI_MAX:
        return {**info, "signal": "BUY", "reason": f"EMA{config.EMA_FAST}>{config.EMA_SLOW} cross + RSI={r:.1f}"}
    if cross_dn or (r is not None and r > 75):
        return {**info, "signal": "EXIT", "reason": f"EMA cross-down or RSI={r:.1f}>75"}
    return {**info, "signal": "HOLD", "reason": "no setup"}


def analyze_bars(
    bars: List[Dict[str, Any]],
    active_strategies: Optional[List[str]] = None,
    symbol: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate the Strategy Lab's active positive-EV strategies on 15m OHLCV bars."""
    from . import strategy_lab
    return strategy_lab.evaluate_bars(bars, active_strategies=active_strategies, symbol=symbol)
