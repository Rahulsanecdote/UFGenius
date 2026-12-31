"""Execution Agent: SIMULATED (local state file), PAPER (Alpaca paper + automatic PAPER_LOCAL_FALLBACK on HTTP 403), LIVE (Alpaca live)."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse
import requests
from . import config, logger
from .tiers import (
    close_tier_positions,
    ensure_crypto_tier_trades_file,
    load_crypto_tier_books,
    open_tier_positions,
    summarize_crypto_tiers,
    update_tier_stops,
)
from .data import fetch_quotes


class SafetyError(RuntimeError):
    """Raised when PAPER mode is misconfigured to point at a non-paper endpoint or non-PK key."""


def check_paper_safety(url: str, key: str, secret: str) -> None:
    host = urlparse(url).hostname
    if host != "paper-api.alpaca.markets":
        raise SafetyError(f"PAPER mode requires host paper-api.alpaca.markets, got {host!r}")
    if not key or not key.startswith("PK"):
        raise SafetyError(f"PAPER mode requires paper key starting with 'PK', got {key[:2]!r}")
    if not secret:
        raise SafetyError("PAPER mode requires non-empty secret")


def _alpaca_headers() -> Dict[str, str]:
    if config.MODE == "PAPER":
        check_paper_safety(config.ALPACA_TRADING_URL, config.ALPACA_KEY, config.ALPACA_SECRET)
    if not (config.ALPACA_KEY and config.ALPACA_SECRET):
        raise RuntimeError(
            f"MODE={config.MODE} requires ALPACA_API_KEY and ALPACA_SECRET_KEY in .env"
        )
    return {
        "APCA-API-KEY-ID": config.ALPACA_KEY,
        "APCA-API-SECRET-KEY": config.ALPACA_SECRET,
    }


def _alpaca_symbol(sym: str) -> str:
    return sym.replace("/", "")


def _from_alpaca_symbol(sym: str) -> str:
    if "/" in sym:
        return sym
    for s in config.SYMBOLS:
        if s.replace("/", "") == sym:
            return s
    if sym.endswith("USD") and len(sym) > 3:
        return f"{sym[:-3]}/USD"
    return sym


def _is_crypto_permission_rejection(status_code: int, text: str) -> bool:
    """Return True if Alpaca rejected a PAPER crypto order due to 403 Forbidden or crypto permission restrictions."""
    if status_code == 403:
        return True
    lower = (text or "").lower()
    if status_code in (401, 403, 422) and (
        "forbidden" in lower
        or "crypto" in lower
        or "not authorized" in lower
        or "not enabled" in lower
        or "permission" in lower
    ):
        return True
    return False


HTTP_ATTEMPTS = 3
HTTP_BACKOFF_SEC = 0.5
CRYPTO_DISABLED_RECHECK_SEC = 24 * 3600


def _http(method: str, url: str, **kw: Any) -> "requests.Response":
    """Alpaca HTTP call with 3 attempts + exponential backoff on network errors, 429 and 5xx.
    4xx responses (incl. 403 crypto-not-enabled) are returned immediately, never retried."""
    import time as _t
    fn = getattr(requests, method.lower())
    last_exc: Optional[Exception] = None
    for attempt in range(HTTP_ATTEMPTS):
        try:
            r = fn(url, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < HTTP_ATTEMPTS - 1:
                    _t.sleep(HTTP_BACKOFF_SEC * (2 ** attempt))
                    continue
            return r
        except (requests.ConnectionError, requests.Timeout) as e:
            last_exc = e
            if attempt < HTTP_ATTEMPTS - 1:
                _t.sleep(HTTP_BACKOFF_SEC * (2 ** attempt))
    raise last_exc  # type: ignore[misc]


class Executor:
    def __init__(self, mode: Optional[str] = None, state_file: Optional[Path] = None):
        self.mode = (mode or config.MODE).upper()
        if self.mode not in {"SIMULATED", "PAPER"}:
            raise SafetyError("Live crypto trading is disabled; use SIMULATED or PAPER.")
        self._explicit_state_file = state_file is not None
        self.state_file = state_file or (config.LOG_DIR / "sim_state.json")
        self.tier_books_file = (
            state_file.parent / "tier_books.json"
            if state_file is not None
            else (config.LOG_DIR / "tier_books.json")
        )
        self.tier_trades_file = (
            state_file.parent / "tier_trades.csv"
            if state_file is not None
            else (config.LOG_DIR / "tier_trades.csv")
        )
        self.root_state_file = config.ROOT / "state.json"
        self.state = self._load_state()
        ensure_crypto_tier_trades_file(self.tier_trades_file)
        load_crypto_tier_books(self.tier_books_file)
        self._last_account: Optional[Dict[str, float]] = None
        self._cycle_account_raw: Optional[Dict[str, Any]] = None
        self.last_sync_error: Optional[str] = None

    # ---------- per-cycle cache & crypto-disabled flag ----------
    def begin_cycle(self) -> None:
        """Reset per-cycle caches (call at the start of each scan cycle)."""
        self._cycle_account_raw = None
        self.last_sync_error = None

    def crypto_orders_disabled(self) -> bool:
        """True while Alpaca has said 'crypto not enabled' within the last 24h (skip POSTs, go local)."""
        flag = self.state.get("alpaca_crypto_orders_disabled") or {}
        if not flag.get("disabled"):
            return False
        try:
            since = datetime.fromisoformat(str(flag.get("since")))
        except Exception:
            return False
        return (datetime.now(timezone.utc) - since).total_seconds() < CRYPTO_DISABLED_RECHECK_SEC

    def _mark_crypto_disabled(self, status_code: int, text: str) -> None:
        self.state["alpaca_crypto_orders_disabled"] = {
            "disabled": True,
            "since": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status_code": int(status_code),
            "detail": (text or "")[:160],
            "recheck_after_hours": 24,
        }
        self._save_state()

    def _clear_crypto_disabled(self) -> None:
        if self.state.get("alpaca_crypto_orders_disabled"):
            self.state["alpaca_crypto_orders_disabled"] = {"disabled": False,
                "cleared_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            self._save_state()

    def _load_state(self) -> Dict[str, Any]:
        s: Optional[Dict[str, Any]] = None
        if self.state_file.exists():
            try:
                s = json.loads(self.state_file.read_text())
            except Exception:
                s = None
        if s is None and not self._explicit_state_file and self.root_state_file.exists():
            try:
                s = json.loads(self.root_state_file.read_text())
            except Exception:
                s = None
        if s is None:
            s = {"equity": config.STARTING_EQUITY, "positions": {}, "local_positions": {}}
        s.setdefault("equity", config.STARTING_EQUITY)
        s.setdefault("positions", {})
        s.setdefault("local_positions", {})
        # Ensure any local_positions are merged into positions
        for sym, lpos in s["local_positions"].items():
            if sym not in s["positions"]:
                s["positions"][sym] = lpos
        self._save_state(s)
        return s

    def _save_state(self, s: Optional[Dict[str, Any]] = None) -> None:
        target = s or self.state
        target.setdefault("positions", {})
        target.setdefault("local_positions", {})
        self.state_file.parent.mkdir(exist_ok=True)
        payload = json.dumps(target, indent=2)
        self.state_file.write_text(payload)
        if not self._explicit_state_file:
            try:
                self.root_state_file.write_text(payload)
            except Exception:
                pass

    def _local_used_notional(self) -> float:
        local_map = self.state.get("local_positions", {}) or {}
        return sum(
            float(p.get("qty", 0.0)) * float(p.get("entry", 0.0))
            for p in local_map.values()
        )

    def account_info(self) -> Dict[str, float]:
        """Return equity, cash, buying_power, and non_marginable_buying_power."""
        if self.mode == "SIMULATED":
            eq = float(self.state["equity"])
            used = sum(
                float(p.get("qty", 0.0)) * float(p.get("entry", 0.0))
                for p in self.state.get("positions", {}).values()
            )
            avail = max(0.0, eq - used)
            info = {
                "equity": eq,
                "cash": avail,
                "buying_power": avail,
                "non_marginable_buying_power": avail,
            }
            self._last_account = info
            return info

        try:
            if self._cycle_account_raw is not None:
                data = self._cycle_account_raw
            else:
                r = _http("get", f"{config.ALPACA_TRADING_URL}/v2/account",
                          headers=_alpaca_headers(), timeout=10)
                if r.status_code >= 400:
                    if self.mode == "PAPER":
                        raise requests.RequestException(f"HTTP {r.status_code}")
                    raise RuntimeError(f"Alpaca GET /v2/account HTTP {r.status_code}")
                data = r.json()
                self._cycle_account_raw = data
        except requests.RequestException as exc:
            if self.mode != "PAPER":
                raise
            if self._last_account is not None:
                return dict(self._last_account)
            eq_fb = float(self.state.get("equity", config.STARTING_EQUITY))
            used_fb = self._local_used_notional()
            avail_fb = max(0.0, eq_fb - used_fb)
            info_fb = {
                "equity": eq_fb,
                "cash": avail_fb,
                "buying_power": avail_fb,
                "non_marginable_buying_power": avail_fb,
            }
            logger.log_event("FALLBACK", "ACCOUNT", f"Alpaca GET /v2/account transient error ({exc}); using local state equity=${eq_fb:.2f}", "PAPER_LOCAL_FALLBACK")
            self._last_account = info_fb
            return info_fb
        alpaca_eq = float(data.get("equity", 0.0))
        alpaca_cash = float(data.get("cash", alpaca_eq))
        alpaca_bp = float(data.get("buying_power", alpaca_cash))
        alpaca_non_margin_bp = float(data.get("non_marginable_buying_power", alpaca_cash))

        local_pnl = float(self.state.get("local_realized_pnl", 0.0))
        local_used = self._local_used_notional()
        eq = alpaca_eq + local_pnl
        cash = max(0.0, alpaca_cash + local_pnl - local_used)
        non_margin_bp = max(0.0, min(alpaca_non_margin_bp, alpaca_cash) + local_pnl - local_used)

        self.state["equity"] = round(eq, 4)
        self._save_state()
        info = {
            "equity": eq,
            "cash": cash,
            "buying_power": max(0.0, alpaca_bp - local_used),
            "non_marginable_buying_power": non_margin_bp,
        }
        self._last_account = info
        return info

    def equity(self) -> float:
        return self.account_info()["equity"]

    def buying_power(self) -> float:
        """Return available non-marginable buying power for crypto orders."""
        return self.account_info()["non_marginable_buying_power"]

    def sync_positions(self) -> Dict[str, Any]:
        """Synchronize local state with live Alpaca `/v2/positions` in PAPER/LIVE mode,
        preserving any `local_positions` (`PAPER_LOCAL_FALLBACK`)."""
        if self.mode == "SIMULATED":
            return self.positions()
        try:
            self.account_info()
            r = _http(
                "get",
                f"{config.ALPACA_TRADING_URL}/v2/positions",
                headers=_alpaca_headers(),
                timeout=10,
            )
            if r.status_code >= 400:
                raise RuntimeError(f"Alpaca GET /v2/positions HTTP {r.status_code}: {r.text}")
            remote_list = r.json() or []
            remote_by_sym: Dict[str, Dict[str, Any]] = {}
            for p in remote_list:
                sym = _from_alpaca_symbol(str(p.get("symbol", "")))
                remote_by_sym[sym] = p

            local_pos = self.state.setdefault("positions", {})
            fallback_pos = self.state.setdefault("local_positions", {})

            # Remove stale non-fallback positions that are no longer open on Alpaca
            for sym in list(local_pos.keys()):
                pos_obj = local_pos[sym]
                if sym in fallback_pos or pos_obj.get("local_fallback") or pos_obj.get("mode") == "PAPER_LOCAL_FALLBACK":
                    fallback_pos[sym] = pos_obj
                    continue
                if sym not in remote_by_sym:
                    logger.log_event("SYNC_CLOSED", sym, "removed stale position not open on Alpaca", self.mode)
                    local_pos.pop(sym, None)

            # Ensure all fallback_pos are present in positions
            for sym, fpos in fallback_pos.items():
                local_pos[sym] = fpos

            # Adopt or update open Alpaca positions
            for sym, rp in remote_by_sym.items():
                qty = float(rp.get("qty", 0.0))
                entry = float(rp.get("avg_entry_price", rp.get("current_price", 0.0)))
                if sym in local_pos and not local_pos[sym].get("local_fallback"):
                    local_pos[sym]["qty"] = qty
                    if entry > 0:
                        local_pos[sym]["entry"] = entry
                elif sym not in local_pos:
                    stop = entry * (1.0 - config.STOP_PCT)
                    take = entry + (entry - stop) * config.MIN_REWARD_RISK
                    local_pos[sym] = {
                        "entry": entry,
                        "qty": qty,
                        "stop": stop,
                        "initial_stop": stop,
                        "take": take,
                        "strategy": "ALPACA_SYNC",
                        "be_r": 1.0,
                        "be_lock": 0.5,
                        "be_armed": False,
                    }
                    logger.log_event("SYNC_ADOPTED", sym, f"adopted qty={qty:.6f} @ {entry:.4f}", self.mode)

            self._save_state()
        except Exception as e:
            # Graceful: keep last known local state (incl. PAPER_LOCAL_FALLBACK positions) and continue the cycle
            self.last_sync_error = f"{type(e).__name__}: {str(e)[:160]}"
            logger.log_event("WARN", "SYNC", f"sync_positions degraded, using local state: {self.last_sync_error}", self.mode)
        return self.positions()

    def positions(self) -> Dict[str, Any]:
        pos_map = self.state.setdefault("positions", {})
        for sym, lpos in (self.state.get("local_positions") or {}).items():
            if sym not in pos_map:
                pos_map[sym] = lpos
        return pos_map

    def get_positions(self) -> Dict[str, Any]:
        """Alias for positions() returning merged Alpaca + local_positions."""
        return self.positions()

    def update_stop(self, sym: str, new_stop: float, be_armed: bool = True) -> None:
        if sym in self.state["positions"]:
            self.state["positions"][sym]["stop"] = float(new_stop)
            self.state["positions"][sym]["be_armed"] = bool(be_armed)
        if sym in self.state.get("local_positions", {}):
            self.state["local_positions"][sym]["stop"] = float(new_stop)
            self.state["local_positions"][sym]["be_armed"] = bool(be_armed)
        self._save_state()
        update_tier_stops(
            sym=sym,
            new_stop=float(new_stop),
            be_armed=bool(be_armed),
            books_path=self.tier_books_file,
            trades_path=self.tier_trades_file,
        )

    def open(
        self,
        sym: str,
        price: float,
        plan: Dict[str, Any],
        quote: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        qty = float(plan["qty"])
        exec_mode = self.mode
        local_fallback = False
        fill_price = float(price)
        bid_px: Optional[float] = quote.get("bid") if quote else None
        ask_px: Optional[float] = quote.get("ask") if quote else None
        spread_pct: Optional[float] = quote.get("spread_pct") if quote else None

        if self.mode in ("PAPER", "LIVE"):
            acc = self.account_info()
            max_notional = min(
                acc["equity"] * config.MAX_POSITION_PCT,
                acc["non_marginable_buying_power"] * config.BUYING_POWER_BUFFER,
            )
            qty = min(qty, max_notional / fill_price) if fill_price > 0 else 0.0
            qty = math.floor(qty * 1_000_000) / 1_000_000
            if qty <= 0 or (qty * fill_price) < 1.0:
                logger.log_event(
                    "MISSED",
                    sym,
                    f"insufficient non_marginable_buying_power (${acc['non_marginable_buying_power']:.2f}) for order",
                    self.mode,
                )
                return {}

            # 2026-11-09: limit-order entry at the signal-bar close (maker-fee assumption); never chase.
            limit_px = float(plan.get("entry") or price) if getattr(config, "LIMIT_ENTRY", False) else None
            skipped_post = self.mode == "PAPER" and self.crypto_orders_disabled()
            if skipped_post:
                class _Skip:  # synthetic 403: Alpaca crypto disabled flag active (24h recheck)
                    status_code = 403
                    text = "crypto not enabled (cached flag; skipped POST, 24h recheck)"
                r = _Skip()
            else:
                r = _http("post",
                f"{config.ALPACA_TRADING_URL}/v2/orders",
                headers=_alpaca_headers(),
                json={
                    "symbol": _alpaca_symbol(sym),
                    "qty": f"{qty:.6f}",
                    "side": "buy",
                    **({"type": "limit", "limit_price": f"{limit_px:.6f}", "time_in_force": "ioc"}
                       if limit_px else {"type": "market", "time_in_force": "gtc"}),
                },
                timeout=10,
            )
            if r.status_code >= 400:
                if self.mode == "PAPER" and _is_crypto_permission_rejection(r.status_code, r.text):
                    if not skipped_post:
                        self._mark_crypto_disabled(r.status_code, r.text)
                    # Seamless automatic fallback to PAPER_LOCAL_FALLBACK at live Alpaca ask + slippage
                    local_fallback = True
                    exec_mode = "PAPER_LOCAL_FALLBACK"
                    if quote is None:
                        q_map = fetch_quotes([sym])
                        quote = q_map.get(sym)
                    if quote and float(quote.get("ask") or 0.0) > 0:
                        bid_px = float(quote.get("bid") or quote["ask"])
                        ask_px = float(quote["ask"])
                        spread_pct = float(quote.get("spread_pct") or 0.0)
                        fill_price = ask_px * (1.0 + config.SLIPPAGE_RATE)
                    else:
                        fill_price = float(price) * (1.0 + config.SLIPPAGE_RATE)
                    if limit_px:
                        if ask_px is not None and ask_px > limit_px:
                            logger.log_event("MISSED", sym, f"limit entry {limit_px:.6f} not reached (ask {ask_px:.6f}); no chase", exec_mode)
                            return {}
                        fill_price = min(limit_px, ask_px) if ask_px is not None else limit_px
                    qty = min(float(plan["qty"]), max_notional / fill_price) if fill_price > 0 else 0.0
                    qty = math.floor(qty * 1_000_000) / 1_000_000
                    logger.log_event(
                        "FALLBACK",
                        sym,
                        f"Alpaca PAPER order returned HTTP {r.status_code} ({r.text.strip()[:120]}); falling back to PAPER_LOCAL_FALLBACK @ {fill_price:.6f}",
                        exec_mode,
                    )
                else:
                    raise RuntimeError(f"Alpaca POST /v2/orders HTTP {r.status_code}: {r.text}")
            elif self.mode == "PAPER":
                self._clear_crypto_disabled()
            self._cycle_account_raw = None

        # Shift stop and take proportionally if fill_price differs from reference price
        base_entry = float(plan.get("entry") or price)
        orig_stop = float(plan["stop"])
        orig_take = float(plan["take"])
        risk_dist = max(base_entry - orig_stop, fill_price * 0.002)
        reward_dist = max(orig_take - base_entry, risk_dist * config.MIN_REWARD_RISK)
        stop_px = round(fill_price - risk_dist, 6) if local_fallback else orig_stop
        take_px = round(fill_price + reward_dist, 6) if local_fallback else orig_take

        be_r_val = plan.get("be_r")
        if be_r_val is None and local_fallback:
            be_r_val = 1.0

        pos: Dict[str, Any] = {
            "entry": fill_price,
            "qty": qty,
            "stop": stop_px,
            "initial_stop": stop_px,
            "take": take_px,
            "strategy": plan.get("strategy", "EMA_CROSS"),
            "be_r": be_r_val,
            "be_lock": plan.get("be_lock", 0.5),
            "trail_ema9_r": plan.get("trail_ema9_r"),
            "exit_on_ema_cross": bool(plan.get("exit_on_ema_cross", False)),
            "be_armed": False,
            "mode": exec_mode,
            "local_fallback": local_fallback,
            "opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if bid_px is not None:
            pos["entry_bid"] = bid_px
        if ask_px is not None:
            pos["entry_ask"] = ask_px
        if spread_pct is not None:
            pos["entry_spread_pct"] = round(spread_pct, 4)

        self.state["positions"][sym] = pos
        if local_fallback:
            self.state.setdefault("local_positions", {})[sym] = pos
            entry_fee_est = fill_price * qty * (config.FEE_RATE + config.SLIPPAGE_RATE)
            logger.log_trade({
                "asset": sym,
                "entry": round(fill_price, 6),
                "exit": "",
                "position_size": qty,
                "stop_loss": stop_px,
                "take_profit": take_px,
                "fees_slippage_est": round(entry_fee_est, 4),
                "pnl": 0.0,
                "mode": exec_mode,
                "strategy": pos["strategy"],
            })
        self._save_state()
        tier_opened = open_tier_positions(
            sym=sym,
            fill_price=fill_price,
            stop_px=stop_px,
            take_px=take_px,
            strategy=pos["strategy"],
            books_path=self.tier_books_file,
            trades_path=self.tier_trades_file,
        )
        pos["tier_positions"] = tier_opened
        logger.log_event(
            "OPEN",
            sym,
            f"[{pos['strategy']}] qty={qty:.6f} @ {fill_price:.4f} (notional=${qty*fill_price:.2f}) SL={stop_px:.4f} TP={take_px:.4f} tiers={list(tier_opened.keys())}",
            exec_mode,
        )
        return pos

    def close(
        self,
        sym: str,
        exit_price: float,
        reason: str,
        quote: Optional[Dict[str, float]] = None,
    ) -> float:
        pos = self.state["positions"].pop(sym)
        self.state.get("local_positions", {}).pop(sym, None)
        is_local = bool(pos.get("local_fallback") or pos.get("mode") == "PAPER_LOCAL_FALLBACK")
        exec_mode = "PAPER_LOCAL_FALLBACK" if is_local else self.mode
        fill_exit = float(exit_price)

        if self.mode in ("PAPER", "LIVE") and not is_local:
            r = _http("delete",
                f"{config.ALPACA_TRADING_URL}/v2/positions/{_alpaca_symbol(sym)}",
                headers=_alpaca_headers(),
                timeout=10,
            )
            if r.status_code not in (200, 204, 404):
                if self.mode == "PAPER" and _is_crypto_permission_rejection(r.status_code, r.text):
                    is_local = True
                    exec_mode = "PAPER_LOCAL_FALLBACK"
                    logger.log_event(
                        "FALLBACK",
                        sym,
                        f"Alpaca DELETE position returned HTTP {r.status_code}; closing locally via PAPER_LOCAL_FALLBACK",
                        exec_mode,
                    )
                else:
                    r2 = _http("post",
                        f"{config.ALPACA_TRADING_URL}/v2/orders",
                        headers=_alpaca_headers(),
                        json={
                            "symbol": _alpaca_symbol(sym),
                            "qty": f"{float(pos['qty']):.6f}",
                            "side": "sell",
                            "type": "market",
                            "time_in_force": "gtc",
                        },
                        timeout=10,
                    )
                    if r2.status_code >= 400:
                        if self.mode == "PAPER" and _is_crypto_permission_rejection(r2.status_code, r2.text):
                            is_local = True
                            exec_mode = "PAPER_LOCAL_FALLBACK"
                            logger.log_event(
                                "FALLBACK",
                                sym,
                                f"Alpaca sell order returned HTTP {r2.status_code}; closing locally via PAPER_LOCAL_FALLBACK",
                                exec_mode,
                            )
                        else:
                            raise RuntimeError(
                                f"Alpaca close HTTP {r.status_code}/{r2.status_code}: {r.text} | {r2.text}"
                            )

        if is_local:
            # Apply realistic bid/slippage fill for local fallback exit
            if quote is None:
                q_map = fetch_quotes([sym])
                quote = q_map.get(sym)
            if quote and float(quote.get("bid") or 0.0) > 0 and reason in ("signal-exit", "manual"):
                fill_exit = float(quote["bid"]) * (1.0 - config.SLIPPAGE_RATE)
            else:
                fill_exit = float(exit_price) * (1.0 - config.SLIPPAGE_RATE)

        entry, qty = float(pos["entry"]), float(pos["qty"])
        gross = (fill_exit - entry) * qty
        fees = (entry + fill_exit) * qty * (config.FEE_RATE + config.SLIPPAGE_RATE)
        pnl = gross - fees
        self.state["equity"] = float(self.state["equity"]) + pnl
        if is_local:
            self.state["local_realized_pnl"] = round(float(self.state.get("local_realized_pnl", 0.0)) + pnl, 4)
        self._save_state()
        strategy = pos.get("strategy", "EMA_CROSS")
        logger.log_trade({
            "asset": sym,
            "entry": round(entry, 6),
            "exit": round(fill_exit, 6),
            "position_size": qty,
            "stop_loss": pos["stop"],
            "take_profit": pos["take"],
            "fees_slippage_est": round(fees, 4),
            "pnl": round(pnl, 4),
            "mode": exec_mode,
            "strategy": strategy,
        })
        tier_pnls = close_tier_positions(
            sym=sym,
            fill_exit=fill_exit,
            reason=reason,
            books_path=self.tier_books_file,
            trades_path=self.tier_trades_file,
        )
        logger.log_event(
            "CLOSE",
            sym,
            f"[{strategy}] {reason} @ {fill_exit:.4f} pnl={pnl:+.2f} tier_pnls={tier_pnls}",
            exec_mode,
        )
        return pnl

    def tier_summary(self) -> Dict[str, Any]:
        return summarize_crypto_tiers(self.tier_books_file)
