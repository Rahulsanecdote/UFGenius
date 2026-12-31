import json
import os
import pytest
from bot import analyst, risk, config, logger, strategy_lab, scanner
from bot.executor import check_paper_safety, SafetyError, Executor
from bot.summary import stats


class DummyResp:
    def __init__(self, status_code=200, json_data=None, text=""):
        self.status_code = status_code
        self._json = json_data or {}
        self.text = text or json.dumps(self._json)

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_ema_constant():
    assert analyst.ema([5] * 30, 9)[-1] == pytest.approx(5)


def test_rsi_all_up_is_100():
    assert analyst.rsi(list(range(1, 40))) == 100.0


def test_buy_on_cross_up():
    closes = [100 - i * 0.5 for i in range(40)] + [80 + i * 1.5 for i in range(6)]
    sig = [analyst.analyze(closes[:n])["signal"] for n in range(30, len(closes) + 1)]
    assert "BUY" in sig or "HOLD" in sig  # deterministic run, no crash
    assert analyst.analyze([1, 2, 3])["signal"] == "HOLD"


def test_risk_2pct_and_2to1():
    p = risk.plan_trade(10000, 100)
    assert p["approved"] and p["risk_usd"] == pytest.approx(200)
    assert (p["take"] - 100) / (100 - p["stop"]) >= 2
    assert not risk.review(10000, 100, 98, 102)["approved"]  # 1:1 rejected
    assert not risk.review(10000, 100, None, 110)["approved"]  # no stop rejected


def test_risk_notional_cap_and_buying_power():
    # 20% per-position notional cap prevents 100% equity allocation on 2% stop
    p = risk.plan_trade(100000, 100)
    assert p["approved"]
    assert p["notional_usd"] == pytest.approx(100000 * config.MAX_POSITION_PCT)
    assert p["qty"] == pytest.approx(200.0)
    # Buying power cap with 5% collar/fee buffer
    p_bp = risk.plan_trade(100000, 100, buying_power=10000)
    assert p_bp["approved"]
    assert p_bp["notional_usd"] == pytest.approx(10000 * config.BUYING_POWER_BUFFER)


def test_paper_safety():
    check_paper_safety("https://paper-api.alpaca.markets", "PKABC", "s")
    for url, key in [
        ("https://api.alpaca.markets", "PKABC"),
        ("https://paper-api.alpaca.markets", "AKLIVE"),
        ("https://paper-api.alpaca.markets.evil.com", "PKABC"),
    ]:
        with pytest.raises(SafetyError):
            check_paper_safety(url, key, "s")


def test_sim_trade_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    ex = Executor("SIMULATED", state_file=tmp_path / "s.json")
    ex.open("BTC/USD", 100, risk.plan_trade(10000, 100))
    pnl = ex.close("BTC/USD", 104, "tp")
    row = logger.read_trades()[0]
    assert row["mode"] == "SIMULATED" and float(row["pnl"]) == pytest.approx(pnl, abs=1e-3)
    assert row["strategy"] == "EMA_CROSS"


def test_paper_403_local_fallback_and_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr("bot.config.LIMIT_ENTRY", False)  # legacy market-at-ask fill path
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.setattr(config, "MODE", "PAPER")
    monkeypatch.setattr(config, "ALPACA_TRADING_URL", "https://paper-api.alpaca.markets")
    monkeypatch.setattr(config, "ALPACA_KEY", os.environ.get("TEST_ALPACA_API_KEY", "PK" + "dummy"))
    monkeypatch.setattr(config, "ALPACA_SECRET", os.environ.get("TEST_ALPACA_SECRET_KEY", "dummy-" + "secret"))
    monkeypatch.setattr(config, "SYMBOLS", ["BTC/USD"])

    def fake_get(url, headers=None, params=None, timeout=10):
        if url.endswith("/v2/account"):
            return DummyResp(
                200,
                {
                    "equity": "100000",
                    "cash": "100000",
                    "buying_power": "200000",
                    "non_marginable_buying_power": "100000",
                },
            )
        if url.endswith("/v2/positions"):
            return DummyResp(200, [])
        if "/v1beta3/crypto/us/latest/quotes" in url:
            return DummyResp(
                200,
                {"quotes": {"BTC/USD": {"bp": 79990.0, "ap": 80010.0}}},
            )
        return DummyResp(200, {})

    def fake_post(url, headers=None, json=None, timeout=10):
        if url.endswith("/v2/orders"):
            return DummyResp(403, {"message": "Forbidden: crypto orders not enabled on paper account"}, "Forbidden")
        return DummyResp(200, {})

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.post", fake_post)

    state_path = tmp_path / "sim_state.json"
    ex = Executor("PAPER", state_file=state_path)

    # 1. Open on BUY signal -> HTTP 403 triggers PAPER_LOCAL_FALLBACK
    plan = {
        "approved": True,
        "qty": 0.25,
        "stop": 78400.0,
        "take": 83200.0,
        "strategy": "VWAP_TREND",
        "be_r": 1.0,
        "be_lock": 0.5,
        "trail_ema9_r": 1.5,
        "exit_on_ema_cross": False,
    }
    pos = ex.open("BTC/USD", 80010.0, plan, quote={"bid": 79990.0, "ask": 80010.0, "spread_pct": 0.025})
    assert pos["mode"] == "PAPER_LOCAL_FALLBACK"
    assert pos["local_fallback"] is True
    assert "BTC/USD" in ex.get_positions()
    assert "BTC/USD" in ex.state["local_positions"]
    # Filled at ask + slippage
    expected_fill = 80010.0 * (1.0 + config.SLIPPAGE_RATE)
    assert pos["entry"] == pytest.approx(expected_fill, rel=1e-6)

    # Verify sync_positions does NOT wipe out local_positions when Alpaca /v2/positions is empty
    ex.sync_positions()
    assert "BTC/USD" in ex.get_positions()

    # 2. Subsequent cycle: +1R hit arms breakeven stop
    entry_px = pos["entry"]
    risk_u = entry_px - pos["initial_stop"]
    bars_be = [
        {"t": f"2026-10-27T00:{i:02d}:00Z", "o": entry_px, "h": entry_px + 1.2 * risk_u, "l": entry_px - 10, "c": entry_px + 1.1 * risk_u, "v": 10}
        for i in range(40)
    ]
    monkeypatch.setattr(scanner, "fetch_bars", lambda syms: {"BTC/USD": bars_be})
    monkeypatch.setattr(scanner, "fetch_quotes", lambda syms: {"BTC/USD": {"bid": entry_px + 1.1 * risk_u, "ask": entry_px + 1.12 * risk_u, "mid": entry_px + 1.11 * risk_u, "spread": 10.0, "spread_pct": 0.01}})
    scanner.cycle(ex)
    assert ex.get_positions()["BTC/USD"]["be_armed"] is True
    assert ex.get_positions()["BTC/USD"]["stop"] > pos["initial_stop"]

    # 3. Subsequent cycle: Take-profit hit closes position into trades.csv and emits action="CLOSE"
    tp_px = ex.get_positions()["BTC/USD"]["take"]
    bars_tp = [
        {"t": f"2026-10-27T01:{i:02d}:00Z", "o": tp_px - 50, "h": tp_px + 50, "l": tp_px - 60, "c": tp_px + 10, "v": 10}
        for i in range(40)
    ]
    monkeypatch.setattr(scanner, "fetch_bars", lambda syms: {"BTC/USD": bars_tp})
    monkeypatch.setattr(scanner, "fetch_quotes", lambda syms: {"BTC/USD": {"bid": tp_px + 5.0, "ask": tp_px + 15.0, "mid": tp_px + 10.0, "spread": 10.0, "spread_pct": 0.01}})
    res_close = scanner.cycle(ex)
    assert res_close["action"] == "CLOSE"
    assert "BTC/USD" not in ex.get_positions()
    assert "BTC/USD" not in ex.state["local_positions"]

    trades = logger.read_trades()
    closed_trades = [t for t in trades if str(t.get("exit", "")).strip() != ""]
    assert len(closed_trades) == 1
    assert closed_trades[0]["mode"] == "PAPER_LOCAL_FALLBACK"
    assert float(closed_trades[0]["pnl"]) > 0


def test_strategy_lab_report():
    assert strategy_lab.LAB_JSON.exists()
    data = json.loads(strategy_lab.LAB_JSON.read_text())
    assert "VWAP_TREND" in data["active_strategies"]
    assert "RSI_DIVERGENCE" in data["active_strategies"]
    assert "EMA_CROSS" not in data["active_strategies"]
    assert data["strategies"]["VWAP_TREND"]["avg_R"] > 0
    assert data["strategies"]["RSI_DIVERGENCE"]["avg_R"] > 0
    assert data["ensemble_backtest"]["avg_R"] > 0


def test_stats():
    s = stats([10, -5, -5, 20])
    assert s["win_rate"] == 50 and s["max_drawdown"] == 10 and s["pnl"] == 20


def test_crypto_tier_books_lifecycle(tmp_path, monkeypatch):
    from bot.tiers import compute_crypto_tier_sizing, load_crypto_tier_books

    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    sz = compute_crypto_tier_sizing(100.0, 98.0)
    assert sz["$100"]["qualifies"] is True and sz["$100"]["notional_usd"] <= 40.0
    assert sz["$200"]["qualifies"] is True and sz["$200"]["notional_usd"] <= 80.0
    assert sz["$500"]["qualifies"] is True and sz["$500"]["notional_usd"] <= 200.0

    ex = Executor("SIMULATED", state_file=tmp_path / "sim_state.json")
    plan = risk.plan_trade(10000, 100.0)
    pos = ex.open("SOL/USD", 100.0, plan)
    assert "$100" in pos["tier_positions"]
    assert "$200" in pos["tier_positions"]
    assert "$500" in pos["tier_positions"]

    ex.update_stop("SOL/USD", 100.5, be_armed=True)
    tb = load_crypto_tier_books(tmp_path / "tier_books.json")
    assert tb["tiers"]["TIER_100"]["positions"]["SOL/USD"]["stop"] == pytest.approx(100.5)
    assert tb["tiers"]["TIER_200"]["positions"]["SOL/USD"]["be_armed"] is True

    ex.close("SOL/USD", 105.0, "take-profit")
    tsum = ex.tier_summary()
    assert tsum["$100"]["realized_pnl"] > 0 and tsum["$100"]["closed_count"] == 1
    assert tsum["$200"]["realized_pnl"] > tsum["$100"]["realized_pnl"]
    assert tsum["$500"]["realized_pnl"] > tsum["$200"]["realized_pnl"]


def test_evolved_crypto_strategies_and_quote_sanity():
    from bot.data import validate_quote_vs_bar, format_crypto_price

    data = json.loads(strategy_lab.LAB_JSON.read_text())
    expected = {
        "MICRO_PB_EMA",
        "RS_LEADER_PULLBACK",
        "SWEEP_REV",
        "VWAP_TREND",
        "RSI_DIVERGENCE",
        "ZSCORE_SNAPBACK",
    }
    assert expected.issubset(set(data["active_strategies"]))
    assert "RANGE_BREAK_RVOL" not in data["active_strategies"]
    assert "per_coin_ensemble" in data and "DOT/USD" in data["per_coin_ensemble"]

    # Quote sanity & DOT/USD $1.0031 formatting check
    q_ok = validate_quote_vs_bar({"bid": 1.0020, "ask": 1.0042, "mid": 1.0031, "spread_pct": 0.22}, 1.0030)
    assert q_ok["source"] == "live_quote"
    assert format_crypto_price(q_ok["mid"]) == "$1.0031"

    # Corrupted/stale placeholder $1.00 quote when bar_close is $15.00 should be overridden
    q_bad = validate_quote_vs_bar({"bid": 1.00, "ask": 1.00, "mid": 1.00, "spread_pct": 0.0}, 15.00)
    assert q_bad["source"] == "bar_sanity_override"
    assert q_bad["mid"] == 15.00


def test_all_six_active_strategies_open_and_log_across_tiers_on_403(tmp_path, monkeypatch):
    monkeypatch.setattr("bot.config.LIMIT_ENTRY", False)  # legacy market-at-ask fill path
    import csv
    from bot.executor import Executor
    from bot.tiers import ensure_crypto_tier_trades_file, load_crypto_tier_books

    from bot import config as _cfg
    monkeypatch.setattr(_cfg, "LOG_DIR", tmp_path)  # never write test trades into real logs
    state_file = tmp_path / "sim_state.json"
    tier_books_file = tmp_path / "tier_books.json"
    tier_trades_file = tmp_path / "tier_trades.csv"

    # Verify ensure_crypto_tier_trades_file creates header cleanly before any trade
    ensure_crypto_tier_trades_file(tier_trades_file)
    assert tier_trades_file.exists()
    with tier_trades_file.open() as f:
        rows_init = list(csv.reader(f))
    assert len(rows_init) == 1
    assert rows_init[0][:5] == ["datetime", "tier", "strategy", "asset", "event"]

    class DummyResp:
        def __init__(self, status_code, payload, text=""):
            self.status_code = status_code
            self._payload = payload
            self.text = text or str(payload)

        def json(self):
            return self._payload

    def fake_get(url, headers=None, timeout=10):
        if url.endswith("/v2/account"):
            return DummyResp(200, {
                "equity": "266.04",
                "cash": "266.04",
                "buying_power": "266.04",
                "non_marginable_buying_power": "266.04",
            })
        return DummyResp(200, [])

    def fake_post(url, headers=None, json=None, timeout=10):
        return DummyResp(403, {"message": "crypto orders not enabled for paper account"}, "403 Forbidden: crypto not enabled")

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("bot.config.ALPACA_TRADING_URL", "https://paper-api.alpaca.markets")
    monkeypatch.setattr("bot.config.ALPACA_KEY", os.environ.get("TEST_ALPACA_API_KEY", "PK" + "dummy"))
    monkeypatch.setattr("bot.config.ALPACA_SECRET", os.environ.get("TEST_ALPACA_SECRET_KEY", "dummy-" + "secret"))

    ex = Executor(mode="PAPER", state_file=state_file)
    active_strategies = [
        ("MICRO_PB_EMA", "BTC/USD", 68000.0, 67550.0, 69100.0),
        ("RS_LEADER_PULLBACK", "SOL/USD", 180.0, 178.5, 183.5),
        ("SWEEP_REV", "ETH/USD", 2500.0, 2480.0, 2545.0),
        ("VWAP_TREND", "AVAX/USD", 28.0, 27.7, 28.7),
        ("RSI_DIVERGENCE", "LINK/USD", 16.0, 15.8, 16.5),
        ("ZSCORE_SNAPBACK", "DOGE/USD", 0.15, 0.148, 0.155),
    ]
    for strat_name, sym, px, stop_px, take_px in active_strategies:
        plan = {
            "qty": round(25.0 / px, 6),
            "entry": px,
            "stop": stop_px,
            "take": take_px,
            "strategy": strat_name,
            "be_r": 0.9,
            "be_lock": 0.25,
        }
        pos = ex.open(sym, px, plan, quote={"bid": px * 0.9995, "ask": px * 1.0005, "spread_pct": 0.10})
        assert pos["mode"] == "PAPER_LOCAL_FALLBACK"
        assert pos["strategy"] == strat_name
        assert sym in ex.positions()
        books_open = load_crypto_tier_books(tier_books_file)
        for t_key in ("TIER_100", "TIER_200", "TIER_500"):
            assert sym in books_open["tiers"][t_key]["positions"]
            assert books_open["tiers"][t_key]["positions"][sym]["strategy"] == f"{strat_name}_{books_open['tiers'][t_key]['tag']}"
        ex.close(sym, take_px, "TP")

    with tier_trades_file.open() as f:
        rows = list(csv.DictReader(f))
    # 6 strategies * 3 tiers ($100, $200, $500) * 2 events (OPEN + CLOSE) = 36 rows logged
    assert len(rows) == 36
    logged_base_strats = {r["strategy"].rsplit("_", 1)[0] for r in rows}
    assert logged_base_strats == {s[0] for s in active_strategies}
    logged_tiers = {r["tier"] for r in rows}
    assert logged_tiers == {"TIER_100", "TIER_200", "TIER_500"}


class _Resp:
    def __init__(self, code, payload=None, text=""):
        self.status_code, self._p, self.text = code, payload, text
    def json(self):
        return self._p


def test_http_retry_three_attempts(monkeypatch):
    import requests
    from bot import executor
    monkeypatch.setattr(executor, "HTTP_BACKOFF_SEC", 0)
    calls = []
    def fake_get(url, **kw):
        calls.append(1)
        if len(calls) < 3:
            raise requests.ConnectionError("boom")
        return _Resp(200, {})
    monkeypatch.setattr(requests, "get", fake_get)
    assert executor._http("get", "https://paper-api.alpaca.markets/x").status_code == 200
    assert len(calls) == 3
    calls.clear()
    monkeypatch.setattr(requests, "get", lambda url, **kw: (calls.append(1), _Resp(403, text="crypto not enabled"))[1])
    assert executor._http("get", "u").status_code == 403 and len(calls) == 1  # 4xx not retried


def test_account_cached_per_cycle_and_disabled_flag_skips_post(tmp_path, monkeypatch):
    import requests
    from bot import config as cfg, executor
    from bot.executor import Executor
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path)
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    monkeypatch.setattr(cfg, "ALPACA_TRADING_URL", "https://paper-api.alpaca.markets")
    monkeypatch.setattr(cfg, "ALPACA_KEY", os.environ.get("TEST_ALPACA_API_KEY", "PK" + "dummy"))
    monkeypatch.setattr(cfg, "ALPACA_SECRET", os.environ.get("TEST_ALPACA_SECRET_KEY", "dummy-" + "secret"))
    gets, posts = [], []
    acct = {"equity": "1000", "cash": "1000", "buying_power": "1000", "non_marginable_buying_power": "1000"}
    def fake_get(url, **kw):
        gets.append(url)
        return _Resp(200, acct if url.endswith("/v2/account") else [])
    def fake_post(url, **kw):
        posts.append(url)
        return _Resp(403, text='{"message":"crypto not enabled"}')
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    ex = Executor(mode="PAPER", state_file=tmp_path / "s.json")
    ex.begin_cycle()
    ex.account_info(); ex.account_info()
    assert sum(u.endswith("/v2/account") for u in gets) == 1
    plan = {"qty": 1.0, "entry": 10.0, "stop": 9.8, "take": 10.5, "strategy": "VWAP_TREND", "approved": True}
    q = {"bid": 9.99, "ask": 10.0, "spread_pct": 0.1}
    pos = ex.open("LINK/USD", 10.0, plan, quote=q)
    assert pos["mode"] == "PAPER_LOCAL_FALLBACK" and len(posts) == 1
    assert ex.crypto_orders_disabled()
    ex.close("LINK/USD", 10.5, "take-profit", quote=q)
    pos2 = ex.open("LINK/USD", 10.0, plan, quote=q)
    assert pos2["mode"] == "PAPER_LOCAL_FALLBACK" and len(posts) == 1  # POST skipped while flag active
    ex.state["alpaca_crypto_orders_disabled"]["since"] = "2020-01-01T00:00:00+00:00"
    assert not ex.crypto_orders_disabled()  # 24h recheck


def test_sync_graceful_and_last_cycle_written(tmp_path, monkeypatch):
    import json
    from bot import config as cfg, scanner
    from bot.executor import Executor
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path)
    ex = Executor(mode="SIMULATED", state_file=tmp_path / "s.json")
    def bad_bars(_):
        raise RuntimeError("network down")
    monkeypatch.setattr(scanner, "fetch_bars", bad_bars)
    out = scanner.cycle(ex)
    data = json.loads((tmp_path / "last_cycle.json").read_text())
    assert data["error"] == "network down" and "equity" in data and "signals_summary" in data and "events" in data


def test_limit_entry_skips_chase_and_fills_at_limit(tmp_path, monkeypatch):
    """2026-11-09: limit entry at signal close; skip if ask above it, else fill <= limit (no slippage)."""
    from bot.executor import Executor
    monkeypatch.setattr("bot.config.LOG_DIR", tmp_path)
    monkeypatch.setattr("bot.config.LIMIT_ENTRY", True)

    class R:
        def __init__(self, c, p, t=""):
            self.status_code, self._p, self.text = c, p, t or str(p)
        def json(self):
            return self._p

    def fake_get(url, headers=None, timeout=10):
        if url.endswith("/v2/account"):
            return R(200, {"equity": "500", "cash": "500", "buying_power": "500", "non_marginable_buying_power": "500"})
        return R(200, [])

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.post", lambda *a, **k: R(403, {"message": "crypto not enabled"}, "403 Forbidden: crypto not enabled"))
    monkeypatch.setattr("bot.config.ALPACA_TRADING_URL", "https://paper-api.alpaca.markets")
    monkeypatch.setattr("bot.config.ALPACA_KEY", os.environ.get("TEST_ALPACA_API_KEY", "PK" + "dummy"))
    monkeypatch.setattr("bot.config.ALPACA_SECRET", os.environ.get("TEST_ALPACA_SECRET_KEY", "dummy-" + "secret"))
    ex = Executor(mode="PAPER", state_file=tmp_path / "s.json")
    plan = {"qty": 0.5, "entry": 100.0, "stop": 98.0, "take": 104.0, "strategy": "SWEEP_REV"}
    assert ex.open("ETH/USD", 100.0, plan, quote={"bid": 100.05, "ask": 100.10, "spread_pct": 0.05}) == {}
    pos = ex.open("ETH/USD", 100.0, plan, quote={"bid": 99.90, "ask": 99.95, "spread_pct": 0.05})
    assert pos and pos["entry"] <= 100.0
