"""SEC filing filter for the PAPER penny-runner (2026-12-01). LIVE_TRADING_ENABLED stays False; this never trades.

  check(symbol, day, asof=None) -> {skip, reason, dilution_flag, dilution_reasons, filings, ...}

skip=True  -> the move is a CORPORATE-ACTION gap (price pinned to a deal, not momentum):
   * tender-offer forms accepted in the last 45 days: SC TO-I / SC TO-T / SC TO-C / SC 14D9 / SC14D9C (+/A), SC 13E3
     (e.g. SEER 2026-11-30: SC TO-I for a $40M modified Dutch auction at $2.05-2.35, stock pinned all day)
     ... only when the class tendered for is the COMMON stock and this company is the subject (not options/warrants/
     preferred tenders, not when the company is the bidder).
   * 8-K / 6-K / DEFA14A / PREM14A / DEFM14A / 425 accepted in the last 5 days whose text says THIS company is a target:
     "solicitation/recommendation statement on Schedule 14D-9", "Dutch auction tender offer", "$X per share in cash",
     or "<company> to be acquired by". Plain "definitive agreement" / "merger consideration" / "tender offer" are NOT
     enough (stock-for-stock deals, acquisitions the company is MAKING and standstill boilerplate are real catalysts).
dilution_flag -> alert CAUTION only, never a hard filter (Rahul's keep-it-simple rule):
   S-1/S-3/F-1/F-3 (+/A, ASR, MEF), 424B*, 8-K item 3.02 in 30 days; 8-K/6-K text (10 days) mentioning an ATM /
   sales agreement, warrant inducement / exercise, or a reverse split (8-K item 5.03 + text).
No look-ahead: only filings ACCEPTED at or before `asof` (EDGAR acceptanceDateTime is UTC). Default asof = now.
Direct SEC EDGAR JSON (edgartools 6.5 works with pandas 3.1.2 in a test venv, but isn't needed -> no new dependency
in /workspace/scan/.venv). User-Agent from $SEC_USER_AGENT (via lib.dilution); <= 8 req/s; fail-open (skip=False).
Cache: edgar_cache/secfilter/SYM_DAY.json (final once asof >= 16:00 of that day, else 15-min TTL),
       edgar_cache/docs/<accession>.txt (filings are immutable)."""
from __future__ import annotations
import json, os, re, sys, threading, time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import requests

SCAN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCAN_DIR)
from lib import dilution as _dil  # noqa: E402  (CIK map, UA, cached submissions)

ET = ZoneInfo("America/New_York")
CACHE = os.path.join(SCAN_DIR, "edgar_cache", "secfilter")
DOCS = os.path.join(SCAN_DIR, "edgar_cache", "docs")
LIVE_TRADING_ENABLED = False

TENDER_DAYS, DEAL_TEXT_DAYS, DIL_DAYS, DIL_TEXT_DAYS = 45, 5, 30, 10
TENDER_RE = re.compile(r"^(SC\s?TO-[ITC]|SC\s?14D-?9C?|SC14D9C|SC 13E-?3|SCHEDULE TO|SC TO)", re.I)
# long merger proxies (PREM14A/DEFM14A) are excluded: their deal-history sections quote old cash bids (DXLG 2026-11-16)
DEAL_TEXT_FORMS = ("8-K", "8-K/A", "6-K", "6-K/A", "425", "DEFA14A")
EX_SEP = " <<ex99>> "  # separates the primary document from exhibit 99.x text in the doc cache
DEAL_TEXT_CHARS = 80_000  # press-release part of the filing (+ exhibit 99) - not deep agreement boilerplate
RULES_V = 3  # bump when the rules change -> cached results are recomputed
# Text rules (v2 after the 2026-12-01 audit of 34 hits over 2,989 symbol-days: plain "merger consideration",
# "cash merger", "dutch auction", "to be acquired by" and "tender offer" matched stock-for-stock deals, acquisitions the
# company is MAKING, loan auctions and standstill boilerplate -> each rule below needs THIS company to be the target).
DEAL_RX = {
    # future tense only: "X will file a solicitation/recommendation statement on Schedule 14D-9" (RPID 2026-11-16);
    # past mentions (DXLG proxy history) and merger-agreement covenants (HRTX asset sale) don't count
    "14D-9 (target of a tender offer)": re.compile(r"will file (?:a|its) solicitation/recommendation statement on schedule 14d-?9"),
    "dutch auction tender offer": re.compile(r"dutch auction[\"'”“ ]{0,3}(?:self[- ])?tender offer"),
    "$X per share in cash": re.compile(r"\$\s?\d+(?:\.\d+)?\s+per\s+(?:share|ordinary share|common share|ads|american depositary share)[^.]{0,20}?\s+in\s+cash"),
}
NAME_STOP = {"the", "inc", "corp", "group", "holdings", "holding", "international", "global", "american", "china", "first", "new"}
NON_COMMON = ("option", "warrant", "preferred", "note", "debenture", "right", "unit", "bond")


def _name_word(name: str) -> Optional[str]:
    for w in re.findall(r"[a-z0-9]+", (name or "").lower()):
        if len(w) >= 3 and w not in NAME_STOP:
            return w
    return None


def _deal_hits(t: str, name: str) -> List[str]:
    h = [k for k, rx in DEAL_RX.items() if rx.search(t)]
    nw = _name_word(name)
    if nw and re.search(rf"\b{re.escape(nw)}\b[^.]{{0,80}}?\bto be acquired by\b", t):
        h.append("to be acquired by (company named as target)")
    return h


def _tender_class(t: str, name: str) -> Dict[str, Any]:
    """Schedule TO / 14D-9 cover page: is THIS company's COMMON stock the subject? (warrant/option/preferred tenders
    don't pin the stock: KDK/WKSP options, SKYA warrants, BTCS/SQFT preferred in the 2026-11 audit)."""
    out = {"common": None, "subject_is_us": True, "title": None}
    i = t.find("(title of class of securities)")
    if i >= 0:
        seg = t[max(0, i - 260):i]; seg = seg.split(")")[-1].strip()
        out["title"] = seg[-160:]
        lead = seg.lower()
        out["common"] = not any(w in lead for w in NON_COMMON) and bool(re.search(r"common|ordinary|share|stock|american depositary", lead))
    else:  # SC TO-C communications have no cover page: a warrant/option/preferred offer names it up front (SKYA 2026-10-14)
        head = t[:4000]
        if re.search(r"warrants?\b|options? to purchase|preferred stock|exchange offer|offer to exchange", head):
            out["common"] = False
    j = t.find("(name of subject company")
    nw = _name_word(name)
    if j >= 0 and nw:
        out["subject_is_us"] = nw in t[max(0, j - 160):j]
    return out


DIL_KW = {"ATM": ["at-the-market", "at the market offering", "equity distribution agreement", "sales agreement",
                  "atm offering", "atm program"],
          "warrants": ["warrant inducement", "inducement letter", "exercise of warrants", "warrant exercise",
                       "pre-funded warrant"],
          "reverse_split": ["reverse stock split", "reverse share split", "share consolidation"]}

_lock = threading.Lock(); _last = [0.0]


def _throttle(rate=8.0):
    with _lock:
        w = _last[0] + 1.0 / rate - time.time()
        if w > 0:
            time.sleep(w)
        _last[0] = time.time()


def _get(url, as_json=True):
    for i in range(3):
        _throttle()
        try:
            r = requests.get(url, headers={"User-Agent": _dil.UA, "Accept-Encoding": "gzip, deflate"}, timeout=10)
            if r.status_code in (429, 503):
                time.sleep(2 * (i + 1)); continue
            r.raise_for_status()
            return r.json() if as_json else r.text
        except requests.RequestException:
            if i == 2:
                raise
            time.sleep(1 + i)
    raise RuntimeError("SEC rate-limited")


_SUB_MEMO: Dict[int, Any] = {}


def _submissions(cik: int, max_age=900) -> Dict[str, Any]:
    if max_age > 3600 and cik in _SUB_MEMO:  # research/backtest: reuse within the process
        return _SUB_MEMO[cik]
    path = os.path.join(_dil.CACHE_DIR, f"sub_{cik}.json")
    sub = _dil._cached(path, max_age, lambda: _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    if max_age > 3600:
        _SUB_MEMO[cik] = sub
    return sub


def _text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    t = re.sub(r"(?s)<[^>]+>", " ", html)
    t = re.sub(r"&nbsp;|&#160;|&#xa0;", " ", t, flags=re.I)
    t = re.sub(r"&#8217;|&rsquo;", "'", t); t = re.sub(r"&amp;", "&", t)
    return re.sub(r"\s+", " ", t).lower()


def _doc_text(cik: int, acc: str, doc: str) -> str:
    os.makedirs(DOCS, exist_ok=True)
    p = os.path.join(DOCS, acc.replace("-", "") + ".v2.txt")
    if os.path.exists(p):
        return open(p).read()
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
    t = _text(_get(url, as_json=False))[:400_000]
    # press releases are usually exhibit 99.1 -> also read the filing index for ex-99 docs (deal text lives there)
    try:
        idx = _get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/index.json")
        for it in idx.get("directory", {}).get("item", [])[:15]:
            n = it.get("name", "")
            if re.search(r"(ex|exhibit)[-_]?99", n, re.I) and n.lower().endswith((".htm", ".html", ".txt")):
                t += EX_SEP + _text(_get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{n}", as_json=False))[:200_000]
    except Exception:
        pass
    with open(p, "w") as f:
        f.write(t)
    return t


def _acc_dt(s: str) -> datetime:
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).astimezone(ET)


def _hits(text: str, kws: List[str]) -> List[str]:
    return [k for k in kws if k in text]


def evaluate(sub: Dict[str, Any], cik: int, asof: datetime, fetch_docs=True, name: str = "") -> Dict[str, Any]:
    r = sub.get("filings", {}).get("recent", {})
    n = len(r.get("form", []))
    items = r.get("items") or [""] * n
    out = {"skip": False, "reason": None, "dilution_flag": False, "dilution_reasons": [], "filings": []}
    for i in range(n):
        try:
            acc_dt = _acc_dt(r["acceptanceDateTime"][i])
        except Exception:
            continue
        if acc_dt > asof:
            continue  # no look-ahead
        age = (asof - acc_dt).total_seconds() / 86400
        if age > max(TENDER_DAYS, DIL_DAYS):
            continue
        form = (r["form"][i] or "").upper(); it = items[i] or ""
        acc = r["accessionNumber"][i]; doc = (r.get("primaryDocument") or [""] * n)[i]
        rec = {"form": form, "accepted": acc_dt.strftime("%Y-%m-%d %H:%M ET"), "items": it,
               "link": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"}
        tag = []
        if TENDER_RE.match(form) and age <= TENDER_DAYS:
            tc = {"common": None, "subject_is_us": True}
            if fetch_docs and doc:
                try:
                    tc = _tender_class(_doc_text(cik, acc, doc), name)
                except Exception as e:
                    rec["doc_error"] = type(e).__name__
            rec["tender_class"] = tc.get("title")
            if tc["common"] is not False and tc["subject_is_us"]:
                tag.append("TENDER_FORM")
                if not out["skip"]:
                    out.update(skip=True, reason=f"{form} filed {rec['accepted']}: tender offer for the common stock (price pinned to the deal)")
            else:
                tag.append("TENDER_OTHER")  # options / warrants / preferred tender or the company is the bidder: no skip
        lvl, why = _dil.classify(form, it)
        if lvl and age <= DIL_DAYS:
            tag.append(f"DILUTION_{lvl}"); out["dilution_flag"] = True
            out["dilution_reasons"].append(f"{form} {acc_dt:%b %-d}: {why}")
        if form in DEAL_TEXT_FORMS and fetch_docs and doc and age <= max(DEAL_TEXT_DAYS, DIL_TEXT_DAYS):
            try:
                t = _doc_text(cik, acc, doc)
            except Exception as e:
                rec["doc_error"] = type(e).__name__; t = ""
            if age <= DEAL_TEXT_DAYS:
                dh = _deal_hits(" ".join(x[:DEAL_TEXT_CHARS] for x in t.split(EX_SEP)), name)
                if dh:
                    tag.append("DEAL_TEXT"); rec["deal_kw"] = dh
                    if not out["skip"]:
                        out.update(skip=True, reason=f"{form} {rec['accepted']}: {dh[0]} (fixed-price deal)")
            for kind, kws in DIL_KW.items():
                h = _hits(t, kws)
                if kind == "reverse_split" and h and "5.03" not in it and form.startswith("8-K"):
                    h = h if "effective" in t else []
                if h:
                    tag.append(f"DIL_{kind}"); out["dilution_flag"] = True
                    out["dilution_reasons"].append(f"{form} {acc_dt:%b %-d}: {kind.replace('_', ' ')} ({h[0]})")
        if tag:
            rec["tags"] = tag; out["filings"].append(rec)
    out["dilution_reasons"] = list(dict.fromkeys(out["dilution_reasons"]))[:5]
    return out


def check(symbol: str, day: Optional[str] = None, asof: Optional[datetime] = None, fetch_docs=True) -> Dict[str, Any]:
    """Fail-open: any error -> skip False + 'error'. day='YYYY-MM-DD' (default today ET).
    asof (ET) default: now for today, 09:30 ET for a past day. Only filings accepted <= asof count."""
    symbol = symbol.upper()
    now = datetime.now(ET)
    day = day or now.strftime("%Y-%m-%d")
    if asof is None:
        asof = now if day == now.strftime("%Y-%m-%d") else datetime.strptime(day + " 09:30", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
    asof = asof.astimezone(ET) if asof.tzinfo else asof.replace(tzinfo=ET)
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"{symbol}_{day}.json")
    final = asof >= datetime.strptime(day + " 16:00", "%Y-%m-%d %H:%M").replace(tzinfo=ET) or day < now.strftime("%Y-%m-%d")
    if os.path.exists(cp):
        try:
            c = json.load(open(cp)); ca = datetime.fromisoformat(c["asof"])
            if not c.get("error") and c.get("v") == RULES_V:
                if ca == asof:
                    return c  # research / replay: same as-of time
                if day == now.strftime("%Y-%m-%d") and ca <= asof and (c.get("skip") or time.time() - os.path.getmtime(cp) < 900):
                    return c  # live: a skip is sticky for the day; otherwise refresh every 15 min
        except Exception:
            pass
    res = {"symbol": symbol, "day": day, "asof": asof.isoformat(timespec="seconds"), "skip": False, "reason": None,
           "dilution_flag": False, "dilution_reasons": [], "filings": [], "final": bool(final), "v": RULES_V}
    try:
        cik, name = _dil.cik_for(symbol)
        if cik is None:
            res["note"] = "not in EDGAR ticker map"; res["final"] = False
        else:
            res.update(cik=cik, name=name)
            res.update(evaluate(_submissions(cik, 900 if not final else 7 * 86400), cik, asof, fetch_docs, name or ""))
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {str(e)[:120]}"; res["final"] = False
    try:
        tmp = cp + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, cp)
    except Exception:
        pass
    return res


def caution_text(r: Dict[str, Any]) -> Optional[str]:
    if not r or not r.get("dilution_flag"):
        return None
    return "dilution caution: " + "; ".join(r.get("dilution_reasons", [])[:3])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("symbol"); ap.add_argument("--day"); ap.add_argument("--asof", help="HH:MM ET")
    a = ap.parse_args()
    day = a.day or datetime.now(ET).strftime("%Y-%m-%d")
    asof = datetime.strptime(f"{day} {a.asof}", "%Y-%m-%d %H:%M").replace(tzinfo=ET) if a.asof else None
    print(json.dumps(check(a.symbol, day, asof), indent=1))
