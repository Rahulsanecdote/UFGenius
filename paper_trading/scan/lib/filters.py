"""Catalyst news scoring, SEC + Jev dilution checks, and setup-gate enrichment.

Provides:
- `score_News(symbol, headlines=None, sec_filings_summary="", use_jev=True)`
  (aliased as `score_news`): combines fast keyword heuristics with TypeSafe Jev
  (`jev-1.14.0`) calibrated `catalyst_quality`, `dilution_risk`, and
  `continuation_score` probabilities when `TYPESAFE_API_KEY` is configured.
- `check_dilution(symbol, headlines=None, days_back=30, use_jev=True)`: wraps
  `lib.dilution.check` (SEC EDGAR 30-day filings) and enriches with Jev calibrated
  dilution probabilities to catch same-day press-release offerings even before
  424B5 filings post.
- `evaluate_candidate_jev(symbol, book="ALL", setup_metrics=None, headlines=None, dil_info=None)`:
  end-to-end Jev enrichment for `strategy_lab.py` and routine scanners.
"""
from __future__ import annotations

from typing import Any

from . import dilution as dilution_mod
from . import jev_client

HARD_CATALYST_KEYWORDS = (
    "beats",
    "raises guidance",
    "boosts full-year",
    "fda approves",
    "fda approval",
    "fda clearance",
    "fast track",
    "breakthrough therapy",
    "positive topline",
    "phase 2",
    "phase 3",
    "contract award",
    "acquires",
    "acquisition",
    "merger",
    "buyout",
    "record revenue",
)

OFFERING_TRAP_KEYWORDS = (
    "public offering",
    "direct offering",
    "registered direct",
    "underwritten offering",
    "pricing of $",
    "prices $",
    "at-the-market",
    "shelf takedown",
    "424b5",
    "warrant inducement",
    "exercise of warrants",
    "reverse stock split",
    "going concern",
)


def _heuristic_news_score(headlines: list[str]) -> dict[str, Any]:
    text = " | ".join(headlines or []).lower()
    if not text:
        return {
            "heuristic_category": "unconfirmed_or_noise",
            "heuristic_score": 0.50,
            "has_offering_keywords": False,
        }
    has_offering = any(k in text for k in OFFERING_TRAP_KEYWORDS)
    has_hard = any(k in text for k in HARD_CATALYST_KEYWORDS)
    if has_offering:
        return {
            "heuristic_category": "negative_or_offering",
            "heuristic_score": 0.10,
            "has_offering_keywords": True,
        }
    if has_hard:
        return {
            "heuristic_category": "confirmed_hard_catalyst",
            "heuristic_score": 0.85,
            "has_offering_keywords": False,
        }
    return {
        "heuristic_category": "soft_or_sympathy",
        "heuristic_score": 0.60,
        "has_offering_keywords": False,
    }


def score_News(
    symbol: str,
    headlines: list[str] | None = None,
    sec_filings_summary: str = "",
    *,
    use_jev: bool = True,
    auto_fetch_headlines: bool = True,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Score news headlines & catalyst quality for `symbol`.

    When `TYPESAFE_API_KEY` is present and `use_jev=True`, queries TypeSafe Jev
    (`jev-1.14.0`) via `jev_client.evaluate_catalyst_and_dilution` and returns
    calibrated probabilities.
    """
    sym = (symbol or "").strip().upper()
    if headlines is None and auto_fetch_headlines:
        headlines = jev_client.fetch_symbol_headlines(sym, timeout=min(1.8, timeout))
    clean_headlines = [str(h).strip() for h in (headlines or []) if str(h).strip()]
    heur = _heuristic_news_score(clean_headlines)

    if use_jev and jev_client.is_configured():
        jev_res = jev_client.evaluate_catalyst_and_dilution(
            sym,
            clean_headlines,
            sec_filings_summary=sec_filings_summary,
            timeout=timeout,
        )
    else:
        jev_res = jev_client._default_catalyst_and_dilution(
            sym,
            clean_headlines,
            sec_filings_summary=sec_filings_summary,
            reason="jev_disabled_or_unconfigured",
        )

    cont_score = float(jev_res.get("continuation_score", heur["heuristic_score"]))
    p_trap = float(jev_res.get("p_offering_or_trap", 0.10))
    allow = not (p_trap >= 0.60 and bool(clean_headlines or sec_filings_summary))

    return {
        "symbol": sym,
        "headlines": clean_headlines,
        "headlines_count": len(clean_headlines),
        "catalyst_quality": jev_res["catalyst_quality"],
        "catalyst_choice": jev_res["catalyst_choice"],
        "catalyst_confidence": jev_res["catalyst_confidence"],
        "dilution_risk": jev_res["dilution_risk"],
        "dilution_choice": jev_res["dilution_choice"],
        "continuation_score": cont_score,
        "score": round(cont_score * 100.0, 1),
        "p_offering_or_trap": p_trap,
        "allow": allow,
        "heuristic": heur,
        "jev_cached": jev_res.get("cached", False),
        "jev_fallback": jev_res.get("fallback", False),
        "jev_model": jev_res.get("model", jev_client.DEFAULT_MODEL),
    }


# Lowercase alias for convenience
score_news = score_News


def check_dilution(
    symbol: str,
    headlines: list[str] | None = None,
    *,
    days_back: int = 30,
    use_jev: bool = True,
    auto_fetch_headlines: bool = False,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Check SEC EDGAR dilution filings via `lib.dilution.check` and enrich with
    TypeSafe Jev (`jev-1.14.0`) calibrated dilution risk probabilities.
    """
    sym = (symbol or "").strip().upper()
    edgar = dilution_mod.check(sym, days=days_back)
    sec_summary, _ = jev_client.summarize_sec_filings(sym, edgar)

    if headlines is None and auto_fetch_headlines:
        headlines = jev_client.fetch_symbol_headlines(sym, timeout=min(1.8, timeout))
    clean_headlines = [str(h).strip() for h in (headlines or []) if str(h).strip()]

    out = dict(edgar)
    out["sec_filings_summary"] = sec_summary

    if use_jev and jev_client.is_configured() and (clean_headlines or len(edgar.get("filings") or []) > 0):
        jev_res = jev_client.evaluate_catalyst_and_dilution(
            sym,
            clean_headlines,
            sec_filings_summary=sec_summary,
            timeout=timeout,
        )
        out["jev_dilution_risk"] = jev_res["dilution_risk"]
        out["jev_dilution_choice"] = jev_res["dilution_choice"]
        out["jev_catalyst_quality"] = jev_res["catalyst_quality"]
        out["jev_catalyst_choice"] = jev_res["catalyst_choice"]
        out["jev_continuation_score"] = jev_res["continuation_score"]
        out["jev_p_offering_or_trap"] = jev_res["p_offering_or_trap"]
        out["jev_cached"] = jev_res.get("cached", False)

        # Upgrade risk to high if Jev is confident headlines announce an active offering
        if (
            out.get("risk") != "high"
            and clean_headlines
            and jev_res["dilution_risk"].get("high", 0.0) >= 0.65
            and jev_res["catalyst_quality"].get("negative_or_offering", 0.0) >= 0.60
        ):
            out["risk"] = "high"
            reasons = list(out.get("reasons") or [])
            reasons.append(
                f"Jev detected high dilution/offering risk in headlines "
                f"(p_high={jev_res['dilution_risk']['high']:.2f})"
            )
            out["reasons"] = reasons
    else:
        fb = jev_client._default_catalyst_and_dilution(
            sym, clean_headlines, sec_filings_summary=sec_summary, reason="edgar_only"
        )
        out["jev_dilution_risk"] = fb["dilution_risk"]
        out["jev_dilution_choice"] = fb["dilution_choice"]
        out["jev_catalyst_quality"] = fb["catalyst_quality"]
        out["jev_catalyst_choice"] = fb["catalyst_choice"]
        out["jev_continuation_score"] = fb["continuation_score"]
        out["jev_p_offering_or_trap"] = fb["p_offering_or_trap"]
        out["jev_cached"] = False

    return out


def evaluate_candidate_jev(
    symbol: str,
    book: str = "ALL",
    setup_metrics: dict[str, Any] | None = None,
    *,
    headlines: list[str] | None = None,
    dil_info: dict[str, Any] | None = None,
    auto_fetch_headlines: bool = True,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Run full Jev catalyst, dilution, and setup-gate evaluation for a symbol."""
    sym = (symbol or "").strip().upper()
    sec_summary, resolved_dil = jev_client.summarize_sec_filings(sym, dil_info)
    if headlines is None and auto_fetch_headlines:
        headlines = jev_client.fetch_symbol_headlines(sym, timeout=min(1.8, timeout))

    gate = jev_client.evaluate_setup_gate(
        sym,
        book,
        setup_metrics or {},
        headlines=headlines,
        sec_filings_summary=sec_summary,
        auto_fetch_headlines=False,
        timeout=timeout,
    )
    gate["edgar_dilution_risk"] = resolved_dil.get("risk", "unknown")
    gate["edgar_filings_30d"] = len(resolved_dil.get("filings") or [])
    return gate
