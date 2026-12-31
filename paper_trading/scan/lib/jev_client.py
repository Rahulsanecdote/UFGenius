"""TypeSafe AI Jev (`jev-1.14.0`) System-One client for calibrated catalyst,
dilution, and setup-gate probabilities.

Features:
- Native TypeSafe `/v1/systemone` API (`choice`, `score`, `noul` question types)
  with automatic OpenRouter fallback if an `sk-or-` key is ever supplied.
- Local JSON disk cache at `/workspace/scan/cache/jev_cache.json` keyed by SHA-256
  hash of `(model, state, questions)` so repeated 5-minute routine runs never
  re-query identical headlines/filings/setups.
- Strict timeout (default 2.5s) and fail-open fallback defaults so a network hiccup
  never blocks trade execution.
- Live headline aggregator (`fetch_symbol_headlines`) combining Alpaca News,
  Yahoo Finance RSS, and `/workspace/trading/premarket_watchlist_*.json`.
- SECURITY: Never prints, echoes, or logs `TYPESAFE_API_KEY`.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import pathlib
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
JEV_CACHE_PATH = CACHE_DIR / "jev_cache.json"
HEADLINES_CACHE_PATH = CACHE_DIR / "jev_headlines_cache.json"

TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "jev-1.14.0"
DEFAULT_TIMEOUT = 2.5
HEADLINES_TTL_SECONDS = 300  # 5 minutes
MAX_CACHE_ENTRIES = 2500

CATALYST_KEYS = (
    "confirmed_hard_catalyst",
    "soft_or_sympathy",
    "unconfirmed_or_noise",
    "negative_or_offering",
)
DILUTION_KEYS = ("low", "medium", "high")


def _load_api_key() -> str:
    """Load TYPESAFE_API_KEY from environment or /workspace/scan/.env without logging it."""
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if key:
        return key
    env_path = ROOT / ".env"
    if env_path.exists():
        try:
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k == "TYPESAFE_API_KEY" and v:
                    os.environ["TYPESAFE_API_KEY"] = v
                    return v
        except Exception:
            pass
    return ""


def is_configured() -> bool:
    """Return True if a non-empty TYPESAFE_API_KEY is available."""
    return bool(_load_api_key())


def _cache_key(model: str, state: Any, questions: dict[str, Any]) -> str:
    payload = {
        "model": model,
        "state": state,
        "questions": questions,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_disk_cache(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_disk_cache(path: pathlib.Path, data: dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if len(data) > MAX_CACHE_ENTRIES:
            # Keep most recent entries by `ts`
            sorted_items = sorted(
                data.items(),
                key=lambda kv: kv[1].get("ts", 0) if isinstance(kv[1], dict) else 0,
                reverse=True,
            )[: MAX_CACHE_ENTRIES // 2]
            data = dict(sorted_items)
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, separators=(",", ":"), default=str))
        os.replace(tmp, path)
    except Exception:
        pass


def query_systemone(
    state: Any,
    questions: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    timeout: float = DEFAULT_TIMEOUT,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Execute a calibrated System-One query against TypeSafe Jev (`jev-1.14.0`).

    Returns:
      {
        "ok": bool,
        "model": str,
        "cached": bool,
        "latency_ms": float,
        "answers": dict,
        "error": str | None,
      }
    """
    t0 = time.monotonic()
    ckey = _cache_key(model, state, questions)

    if use_cache:
        cache = _read_disk_cache(JEV_CACHE_PATH)
        hit = cache.get(ckey)
        if isinstance(hit, dict) and isinstance(hit.get("answers"), dict):
            return {
                "ok": True,
                "model": hit.get("model", model),
                "cached": True,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "answers": hit["answers"],
                "error": None,
            }

    api_key = _load_api_key()
    if not api_key:
        return {
            "ok": False,
            "model": model,
            "cached": False,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "answers": {},
            "error": "missing_typesafe_api_key",
        }

    try:
        if api_key.startswith("sk-or-"):
            answers = _query_via_openrouter(api_key, model, state, questions, timeout)
            resolved_model = model
        else:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model if model != "jev-1.14" else DEFAULT_MODEL,
                "state": state,
                "questions": questions,
            }
            resp = requests.post(
                TYPESAFE_SYSTEMONE_URL,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "model": model,
                    "cached": False,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "answers": {},
                    "error": f"http_{resp.status_code}",
                }
            body = resp.json()
            answers = body.get("answers") or {}
            resolved_model = body.get("model", model)

        if use_cache and answers:
            cache = _read_disk_cache(JEV_CACHE_PATH)
            cache[ckey] = {
                "ts": int(time.time()),
                "model": resolved_model,
                "answers": answers,
            }
            _write_disk_cache(JEV_CACHE_PATH, cache)

        return {
            "ok": bool(answers),
            "model": resolved_model,
            "cached": False,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "answers": answers,
            "error": None if answers else "empty_answers",
        }
    except requests.Timeout:
        return {
            "ok": False,
            "model": model,
            "cached": False,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "answers": {},
            "error": "timeout",
        }
    except Exception as exc:
        # Scrub any accidental key appearance in exception string
        err_name = type(exc).__name__
        return {
            "ok": False,
            "model": model,
            "cached": False,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "answers": {},
            "error": f"request_error:{err_name}",
        }


def _query_via_openrouter(
    api_key: str,
    model: str,
    state: Any,
    questions: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    """Fallback handler if an OpenRouter key (`sk-or-*`) is ever used."""
    prompt = (
        "Respond strictly with JSON containing top-level key 'answers' matching the "
        f"requested System-One questions.\nSTATE:\n{json.dumps(state, default=str)}\n"
        f"QUESTIONS:\n{json.dumps(questions, default=str)}"
    )
    resp = requests.post(
        OPENROUTER_CHAT_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return parsed.get("answers", parsed)


def _questions_catalyst_and_dilution() -> dict[str, Any]:
    return {
        "catalyst_quality": {
            "type": "choice",
            "instructions": (
                "Classify the primary news/catalyst driving this stock today. "
                "Focus on company-specific fundamental news vs noise or dilutive offerings."
            ),
            "criteria": {
                "confirmed_hard_catalyst": (
                    "Confirmed fundamental catalyst: earnings beat, raised guidance, "
                    "FDA approval, positive clinical trial data, major contract, M&A, "
                    "or strategic/government award"
                ),
                "soft_or_sympathy": (
                    "Analyst upgrade/price-target increase, partnership, product update, "
                    "conference presentation, sector sympathy, or constructive momentum"
                ),
                "unconfirmed_or_noise": (
                    "Generic market wrap-up, routine employee inducement grants, "
                    "scheduled earnings date notice, or no company-specific catalyst"
                ),
                "negative_or_offering": (
                    "Dilutive equity offering, priced shelf takedown (424B5), ATM sale, "
                    "warrant inducement, reverse split, earnings miss, guidance cut, "
                    "or clinical trial/regulatory failure"
                ),
            },
        },
        "dilution_risk": {
            "type": "choice",
            "instructions": (
                "Assess near-term equity dilution risk from the headlines and SEC filings "
                "(checking for ATM offerings, S-3/424B5 shelf takedowns, 8-K Item 3.02 sales, "
                "warrant exercises, reverse splits, or going-concern flags)."
            ),
            "criteria": {
                "low": (
                    "No active equity offering, 424B5 prospectus takedown, 8-K 3.02 sale, "
                    "warrant inducement, or reverse split"
                ),
                "medium": (
                    "Active S-3/S-1 shelf registration on file, historical ATM capacity, "
                    "or biotech cash-burn profile without an active offering priced today"
                ),
                "high": (
                    "Active priced public or direct offering (424B5), 8-K Item 3.02 "
                    "unregistered equity sale, active ATM takedown, warrant exercise "
                    "inducement, reverse split, or severe going-concern dilution"
                ),
            },
        },
        "continuation_score": {
            "type": "score",
            "instructions": (
                "Rate how well the catalyst and dilution profile support intraday bullish "
                "continuation versus an immediate bull-trap fade."
            ),
            "criteria": [
                "0: High-risk fade, negative catalyst, or dilutive offering dump",
                "1: Unconfirmed noise, routine press release, or choppy/mixed catalyst",
                "2: Constructive catalyst or clean momentum supporting intraday continuation",
                "3: Strong confirmed hard catalyst with low dilution supporting multi-hour continuation",
            ],
        },
        "offering_or_trap": {
            "type": "noul",
            "instructions": (
                "Is this stock move driven by an active dilutive equity offering, toxic "
                "warrant/shelf takedown, or severe negative catalyst that creates a bull trap?"
            ),
        },
    }


def _normalize_probs(raw_probs: dict[str, Any] | None, keys: tuple[str, ...], default_uniform: bool = False) -> dict[str, float]:
    if not raw_probs or not isinstance(raw_probs, dict):
        if default_uniform:
            val = round(1.0 / len(keys), 4)
            return {k: val for k in keys}
        return {k: 0.0 for k in keys}
    out = {k: float(raw_probs.get(k, 0.0) or 0.0) for k in keys}
    total = sum(out.values())
    if total > 0:
        out = {k: round(v / total, 4) for k, v in out.items()}
    return out


def _default_catalyst_and_dilution(
    symbol: str,
    headlines: list[str],
    sec_filings_summary: str = "",
    reason: str = "no_headlines",
) -> dict[str, Any]:
    """Fail-open calibrated fallback when no headlines exist or API times out."""
    sec_lower = (sec_filings_summary or "").lower()
    if "424b" in sec_lower or "3.02" in sec_lower or "risk: high" in sec_lower:
        dil_probs = {"low": 0.05, "medium": 0.20, "high": 0.75}
        dil_top = "high"
        cat_probs = {
            "confirmed_hard_catalyst": 0.05,
            "soft_or_sympathy": 0.10,
            "unconfirmed_or_noise": 0.25,
            "negative_or_offering": 0.60,
        }
        cat_top = "negative_or_offering"
        cont = 0.20
        trap = 0.65
    elif "s-3" in sec_lower or "s-1" in sec_lower or "risk: medium" in sec_lower:
        dil_probs = {"low": 0.25, "medium": 0.60, "high": 0.15}
        dil_top = "medium"
        cat_probs = {
            "confirmed_hard_catalyst": 0.10,
            "soft_or_sympathy": 0.20,
            "unconfirmed_or_noise": 0.60,
            "negative_or_offering": 0.10,
        }
        cat_top = "unconfirmed_or_noise"
        cont = 0.45
        trap = 0.20
    else:
        dil_probs = {"low": 0.80, "medium": 0.15, "high": 0.05}
        dil_top = "low"
        cat_probs = {
            "confirmed_hard_catalyst": 0.10,
            "soft_or_sympathy": 0.20,
            "unconfirmed_or_noise": 0.65,
            "negative_or_offering": 0.05,
        }
        cat_top = "unconfirmed_or_noise"
        cont = 0.50
        trap = 0.10

    return {
        "symbol": symbol.upper(),
        "model": DEFAULT_MODEL,
        "cached": False,
        "fallback": True,
        "fallback_reason": reason,
        "latency_ms": 0.0,
        "headlines_count": len(headlines or []),
        "headlines": list(headlines or [])[:6],
        "sec_filings_summary": sec_filings_summary or "",
        "catalyst_quality": cat_probs,
        "catalyst_choice": cat_top,
        "catalyst_confidence": round(max(cat_probs.values()), 4),
        "dilution_risk": dil_probs,
        "dilution_choice": dil_top,
        "dilution_confidence": round(max(dil_probs.values()), 4),
        "continuation_score": cont,
        "continuation_raw_score": round(cont * 3.0, 4),
        "continuation_confidence": 0.5,
        "offering_or_trap_noul": trap,
        "p_offering_or_trap": trap,
    }


def evaluate_catalyst_and_dilution(
    symbol: str,
    headlines: list[str],
    sec_filings_summary: str = "",
    *,
    timeout: float = DEFAULT_TIMEOUT,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Use Jev (`jev-1.14.0`) to evaluate catalyst quality, dilution risk, and continuation score.

    Returns:
      - `catalyst_quality`: probability distribution over
          `["confirmed_hard_catalyst", "soft_or_sympathy", "unconfirmed_or_noise", "negative_or_offering"]`
      - `dilution_risk`: probability distribution over `["low", "medium", "high"]`
      - `continuation_score`: calibrated score (`0.0` to `1.0`) for whether the catalyst
          supports intraday continuation vs fade.
    """
    sym = (symbol or "").strip().upper()
    clean_headlines = [str(h).strip() for h in (headlines or []) if str(h).strip()][:8]
    sec_summary = (sec_filings_summary or "").strip()

    if not clean_headlines and not sec_summary:
        return _default_catalyst_and_dilution(sym, clean_headlines, sec_summary, reason="empty_inputs")

    state = {
        "symbol": sym,
        "headlines": clean_headlines if clean_headlines else ["(No recent news headlines found)"],
        "sec_filings_summary": sec_summary if sec_summary else "No recent S-3/424B5/8-K dilution filings found in last 30 days.",
    }
    questions = _questions_catalyst_and_dilution()
    res = query_systemone(state, questions, timeout=timeout, use_cache=use_cache)
    if not res["ok"]:
        fb = _default_catalyst_and_dilution(
            sym, clean_headlines, sec_summary, reason=res.get("error") or "api_error"
        )
        fb["latency_ms"] = res.get("latency_ms", 0.0)
        return fb

    ans = res["answers"]
    cat_ans = ans.get("catalyst_quality") or {}
    dil_ans = ans.get("dilution_risk") or {}
    cont_ans = ans.get("continuation_score") or {}
    trap_ans = ans.get("offering_or_trap") or {}

    cat_probs = _normalize_probs(cat_ans.get("probabilities"), CATALYST_KEYS, default_uniform=True)
    cat_choice = cat_ans.get("choice") or max(cat_probs, key=cat_probs.get)
    cat_conf = float(cat_ans.get("confidence", max(cat_probs.values())) or 0.0)

    dil_probs = _normalize_probs(dil_ans.get("probabilities"), DILUTION_KEYS, default_uniform=True)
    dil_choice = dil_ans.get("choice") or max(dil_probs, key=dil_probs.get)
    dil_conf = float(dil_ans.get("confidence", max(dil_probs.values())) or 0.0)

    raw_score = float(cont_ans.get("score", 1.5) or 0.0)
    norm_score = round(max(0.0, min(1.0, raw_score / 3.0)), 4)
    cont_conf = float(cont_ans.get("confidence", 0.5) or 0.0)

    trap_noul = round(float(trap_ans.get("noul", 0.0) or 0.0), 4)
    p_offering_or_trap = round(
        max(
            trap_noul,
            cat_probs.get("negative_or_offering", 0.0),
            round(dil_probs.get("high", 0.0) * 0.90, 4),
        ),
        4,
    )

    return {
        "symbol": sym,
        "model": res.get("model", DEFAULT_MODEL),
        "cached": bool(res.get("cached", False)),
        "fallback": False,
        "fallback_reason": None,
        "latency_ms": res.get("latency_ms", 0.0),
        "headlines_count": len(clean_headlines),
        "headlines": clean_headlines,
        "sec_filings_summary": sec_summary,
        "catalyst_quality": cat_probs,
        "catalyst_choice": cat_choice,
        "catalyst_confidence": round(cat_conf, 4),
        "dilution_risk": dil_probs,
        "dilution_choice": dil_choice,
        "dilution_confidence": round(dil_conf, 4),
        "continuation_score": norm_score,
        "continuation_raw_score": round(raw_score, 4),
        "continuation_confidence": round(cont_conf, 4),
        "offering_or_trap_noul": trap_noul,
        "p_offering_or_trap": p_offering_or_trap,
    }


def evaluate_setup_gate(
    symbol: str,
    book: str,
    setup_metrics: dict[str, Any],
    headlines: list[str] | None = None,
    *,
    sec_filings_summary: str = "",
    auto_fetch_headlines: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Combine setup context (book, price, change_pct, rvol, spread_pct, regime, headlines)
    and query Jev (`jev-1.14.0`) for calibrated setup gate decision & tail risk.

    Gate rule:
      - Only veto (`allow=False`) when Jev is confident the catalyst/setup is a trap
        or dilution offering (`p_offering_or_trap >= 0.60` or `p_take < 0.30` when
        headlines or high-risk SEC filings are present).
      - Defaults to `allow=True` if no headlines exist or if the API times out.
    """
    sym = (symbol or "").strip().upper()
    book_id = (book or "ALL").strip().upper()
    metrics = dict(setup_metrics or {})

    if headlines is None and auto_fetch_headlines:
        headlines = fetch_symbol_headlines(sym, timeout=min(1.8, timeout))
    clean_headlines = [str(h).strip() for h in (headlines or []) if str(h).strip()][:8]

    sec_summary = (
        sec_filings_summary
        or str(metrics.get("sec_filings_summary") or "")
    ).strip()

    has_headlines = len(clean_headlines) > 0
    has_high_sec_risk = any(
        tok in sec_summary.lower()
        for tok in ("424b", "item 3.02", "risk: high", "risk=high")
    )

    # If no headlines exist and no high-risk SEC filing is present, default to allow=True immediately
    if not has_headlines and not has_high_sec_risk:
        cat_dil = _default_catalyst_and_dilution(
            sym, clean_headlines, sec_summary, reason="no_headlines"
        )
        return {
            "symbol": sym,
            "book": book_id,
            "allow": True,
            "veto": False,
            "veto_reason": None,
            "decision": "take",
            "p_take": 0.65,
            "p_skip": 0.35,
            "decision_confidence": 0.30,
            "expected_tail_risk": 0.15,
            "p_offering_or_trap": cat_dil["p_offering_or_trap"],
            "catalyst_quality": cat_dil["catalyst_quality"],
            "catalyst_choice": cat_dil["catalyst_choice"],
            "dilution_risk": cat_dil["dilution_risk"],
            "dilution_choice": cat_dil["dilution_choice"],
            "continuation_score": cat_dil["continuation_score"],
            "headlines": clean_headlines,
            "headlines_count": 0,
            "sec_filings_summary": sec_summary,
            "model": DEFAULT_MODEL,
            "cached": False,
            "fallback": True,
            "fallback_reason": "no_headlines",
            "latency_ms": 0.0,
        }

    # Quantize volatile float metrics slightly so cache hits across repeated checks in same 5m bar
    compact_metrics = {
        "price": round(float(metrics.get("price") or metrics.get("last") or 0.0), 2),
        "change_pct": round(float(metrics.get("change_pct") or metrics.get(" move_pct") or 0.0), 1),
        "rvol": round(float(metrics.get("rvol") or metrics.get("tod_rvol") or 0.0), 1),
        "spread_pct": round(float(metrics.get("spread_pct") or 0.0), 2),
        "regime": str(metrics.get("regime") or "neutral"),
        "qualifies_numeric": bool(metrics.get("qualifies", True)),
    }

    state = {
        "symbol": sym,
        "book": book_id,
        "setup_metrics": compact_metrics,
        "headlines": clean_headlines if clean_headlines else ["(No headlines; see SEC filings summary)"],
        "sec_filings_summary": sec_summary or "No recent SEC dilution filings reported.",
    }

    questions = _questions_catalyst_and_dilution()
    questions["decision"] = {
        "type": "choice",
        "instructions": (
            "Given the intraday setup metrics, catalyst headlines, and SEC dilution profile, "
            "should a systematic momentum trading system take this trade or skip/veto it?"
        ),
        "criteria": {
            "take": (
                "Take the trade: catalyst and technicals are constructive or neutral, "
                "with no active dilutive offering or severe bull-trap flush catalyst"
            ),
            "skip": (
                "Skip/veto the trade: move is driven by a dilutive equity offering, "
                "toxic shelf/warrant takedown, negative fundamental shock, or high bull-trap risk"
            ),
        },
    }
    questions["expected_tail_risk"] = {
        "type": "noul",
        "instructions": (
            "Is there a high risk of a fast bull-trap flush or dilutive offering dump "
            "on this setup right now?"
        ),
    }

    res = query_systemone(state, questions, timeout=timeout, use_cache=use_cache)
    if not res["ok"]:
        cat_dil = _default_catalyst_and_dilution(
            sym, clean_headlines, sec_summary, reason=res.get("error") or "api_error"
        )
        # Fail-open on timeout/network hiccup so trade execution is never blocked
        return {
            "symbol": sym,
            "book": book_id,
            "allow": True,
            "veto": False,
            "veto_reason": None,
            "decision": "take",
            "p_take": 0.55,
            "p_skip": 0.45,
            "decision_confidence": 0.0,
            "expected_tail_risk": cat_dil["offering_or_trap_noul"],
            "p_offering_or_trap": cat_dil["p_offering_or_trap"],
            "catalyst_quality": cat_dil["catalyst_quality"],
            "catalyst_choice": cat_dil["catalyst_choice"],
            "dilution_risk": cat_dil["dilution_risk"],
            "dilution_choice": cat_dil["dilution_choice"],
            "continuation_score": cat_dil["continuation_score"],
            "headlines": clean_headlines,
            "headlines_count": len(clean_headlines),
            "sec_filings_summary": sec_summary,
            "model": res.get("model", DEFAULT_MODEL),
            "cached": False,
            "fallback": True,
            "fallback_reason": res.get("error") or "api_error",
            "latency_ms": res.get("latency_ms", 0.0),
        }

    ans = res["answers"]
    cat_ans = ans.get("catalyst_quality") or {}
    dil_ans = ans.get("dilution_risk") or {}
    cont_ans = ans.get("continuation_score") or {}
    trap_ans = ans.get("offering_or_trap") or {}
    dec_ans = ans.get("decision") or {}
    tail_ans = ans.get("expected_tail_risk") or {}

    cat_probs = _normalize_probs(cat_ans.get("probabilities"), CATALYST_KEYS, default_uniform=True)
    cat_choice = cat_ans.get("choice") or max(cat_probs, key=cat_probs.get)

    dil_probs = _normalize_probs(dil_ans.get("probabilities"), DILUTION_KEYS, default_uniform=True)
    dil_choice = dil_ans.get("choice") or max(dil_probs, key=dil_probs.get)

    raw_score = float(cont_ans.get("score", 1.5) or 0.0)
    norm_score = round(max(0.0, min(1.0, raw_score / 3.0)), 4)

    dec_probs = _normalize_probs(dec_ans.get("probabilities"), ("take", "skip"), default_uniform=True)
    p_take = round(float(dec_probs.get("take", 0.5)), 4)
    p_skip = round(float(dec_probs.get("skip", 0.5)), 4)
    decision = dec_ans.get("choice") or ("take" if p_take >= p_skip else "skip")
    dec_conf = round(float(dec_ans.get("confidence", abs(p_take - p_skip)) or 0.0), 4)

    expected_tail_risk = round(float(tail_ans.get("noul", 0.0) or 0.0), 4)
    offering_noul = round(float(trap_ans.get("noul", 0.0) or 0.0), 4)
    p_offering_or_trap = round(
        max(
            expected_tail_risk,
            offering_noul,
            cat_probs.get("negative_or_offering", 0.0),
            round(dil_probs.get("high", 0.0) * 0.90, 4),
        ),
        4,
    )

    veto = False
    veto_reason = None
    if has_headlines or has_high_sec_risk:
        if p_offering_or_trap >= 0.60:
            veto = True
            veto_reason = (
                f"jev_veto: high offering/bull-trap probability "
                f"(p_offering_or_trap={p_offering_or_trap:.2f}, "
                f"catalyst={cat_choice}, dilution={dil_choice})"
            )
        elif has_headlines and p_take < 0.30:
            veto = True
            veto_reason = (
                f"jev_veto: low take probability "
                f"(p_take={p_take:.2f} < 0.30, catalyst={cat_choice}, "
                f"tail_risk={expected_tail_risk:.2f})"
            )

    return {
        "symbol": sym,
        "book": book_id,
        "allow": not veto,
        "veto": veto,
        "veto_reason": veto_reason,
        "decision": decision,
        "p_take": p_take,
        "p_skip": p_skip,
        "decision_confidence": dec_conf,
        "expected_tail_risk": expected_tail_risk,
        "p_offering_or_trap": p_offering_or_trap,
        "catalyst_quality": cat_probs,
        "catalyst_choice": cat_choice,
        "dilution_risk": dil_probs,
        "dilution_choice": dil_choice,
        "continuation_score": norm_score,
        "headlines": clean_headlines,
        "headlines_count": len(clean_headlines),
        "sec_filings_summary": sec_summary,
        "model": res.get("model", DEFAULT_MODEL),
        "cached": bool(res.get("cached", False)),
        "fallback": False,
        "fallback_reason": None,
        "latency_ms": res.get("latency_ms", 0.0),
    }


def summarize_sec_filings(symbol: str, dil_info: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Return a concise text summary of recent 30d SEC EDGAR dilution filings + raw dict."""
    sym = (symbol or "").strip().upper()
    if dil_info is None:
        try:
            from . import dilution
            dil_info = dilution.check(sym)
        except Exception as exc:
            dil_info = {"ticker": sym, "risk": "unknown", "filings": [], "error": str(exc)}

    risk = dil_info.get("risk", "unknown")
    recent = dil_info.get("filings") if "filings" in dil_info else (dil_info.get("recent_filings") or [])
    cnt = dil_info.get("filings_30d", len(recent))
    reasons = dil_info.get("reasons") or [
        f"{f.get('form')} ({f.get('date')}): {f.get('why')}"
        for f in recent[:4]
        if f.get("why")
    ]
    forms_str = ", ".join(
        f"{f.get('form')} ({f.get('date')}, level={f.get('level')})"
        for f in recent[:5]
    )
    parts = [f"SEC EDGAR 30d dilution risk: {risk} ({cnt} dilution-related filings in last 30d)."]
    if forms_str:
        parts.append(f"Recent filings: {forms_str}.")
    if reasons:
        parts.append("Reasons: " + "; ".join(str(r) for r in reasons[:3]))
    return " ".join(parts), dil_info


def fetch_symbol_headlines(
    symbol: str,
    *,
    limit: int = 8,
    timeout: float = 1.8,
    use_cache: bool = True,
) -> list[str]:
    """Fetch recent news headlines for `symbol` from:
    1. Today's `/workspace/trading/premarket_watchlist_*.json` (curated catalyst notes)
    2. Alpaca News API (`/v1beta1/news`, prioritizing symbol-specific items)
    3. Yahoo Finance RSS (`feeds.finance.yahoo.com/rss/2.0/headline`)

    Results are cached for 5 minutes in `/workspace/scan/cache/jev_headlines_cache.json`.
    """
    sym = (symbol or "").strip().upper()
    if not sym:
        return []

    now = time.time()
    if use_cache:
        hcache = _read_disk_cache(HEADLINES_CACHE_PATH)
        entry = hcache.get(sym)
        if isinstance(entry, dict) and (now - float(entry.get("ts", 0))) < HEADLINES_TTL_SECONDS:
            cached_list = entry.get("headlines")
            if isinstance(cached_list, list):
                return cached_list[:limit]

    specific_headlines: list[str] = []
    roundup_headlines: list[str] = []

    # 1. Check latest premarket watchlist file if updated within last 18 hours
    try:
        files = sorted(glob.glob("/workspace/trading/premarket_watchlist_*.json"))
        if files:
            latest = pathlib.Path(files[-1])
            if (now - latest.stat().st_mtime) < 18 * 3600:
                wdata = json.loads(latest.read_text())
                for section in ("watchlist", "skipped", "candidates"):
                    for item in wdata.get(section) or []:
                        if isinstance(item, dict) and str(item.get("symbol", "")).upper() == sym:
                            cat = str(item.get("catalyst") or item.get("reason") or "").strip()
                            if cat:
                                specific_headlines.append(f"[Premarket Catalyst Note] {cat}")
    except Exception:
        pass

    older_specific: list[str] = []
    # 2. Query Alpaca News API (prioritize fresh <=7d company-specific news)
    try:
        from datetime import datetime, timezone, timedelta
        from . import data as data_mod
        headers = data_mod.alpaca_headers()
        cutoff_dt = datetime.now(timezone.utc) - timedelta(days=7)
        if headers.get("APCA-API-KEY-ID"):
            resp = requests.get(
                "https://data.alpaca.markets/v1beta1/news",
                params={"symbols": sym, "limit": 10},
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code == 200:
                news_items = resp.json().get("news") or []
                for item in news_items:
                    hl = str(item.get("headline") or "").strip()
                    summary = str(item.get("summary") or "").strip()
                    created = str(item.get("created_at") or "").strip()
                    syms = [str(x).upper() for x in (item.get("symbols") or [])]
                    if not hl:
                        continue
                    is_recent = True
                    if created:
                        try:
                            dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                            is_recent = dt >= cutoff_dt
                        except Exception:
                            is_recent = True
                    text = hl
                    if summary and len(summary) < 260 and sym in summary.upper() and summary not in hl:
                        text = f"{hl} — {summary}"
                    if len(syms) <= 3 or sym in hl.upper():
                        if is_recent:
                            specific_headlines.append(text)
                        else:
                            older_specific.append(text)
                    elif is_recent:
                        roundup_headlines.append(text)
    except Exception:
        pass

    # 3. Query Yahoo Finance RSS for company-specific headlines
    try:
        rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US"
        resp = requests.get(
            rss_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        if resp.status_code == 200 and resp.text:
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item")[:6]:
                title_el = item.find("title")
                title = (title_el.text or "").strip() if title_el is not None else ""
                if title:
                    specific_headlines.append(title)
    except Exception:
        pass
    specific_headlines.extend(older_specific[:4])

    # Deduplicate while preserving order; prefer specific over broad market roundups
    combined: list[str] = []
    seen: set[str] = set()
    for h in specific_headlines + roundup_headlines:
        norm = " ".join(h.lower().split())
        if norm and norm not in seen:
            seen.add(norm)
            combined.append(h)
        if len(combined) >= limit:
            break

    if use_cache:
        hcache = _read_disk_cache(HEADLINES_CACHE_PATH)
        hcache[sym] = {"ts": int(now), "headlines": combined}
        _write_disk_cache(HEADLINES_CACHE_PATH, hcache)

    return combined[:limit]
