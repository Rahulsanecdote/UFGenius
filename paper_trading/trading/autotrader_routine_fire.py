#!/usr/bin/env python3
"""One fire of the paper Strategy Lab auto-trader. Prints only user-facing findings."""
import csv, fcntl, json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
NOW = datetime.now(ET)
TODAY = NOW.strftime("%Y-%m-%d")
HM = NOW.strftime("%H:%M")
TS = NOW.strftime("%Y-%m-%d %H:%M:%S %Z")
PYBIN = "/workspace/scan/py"
TRADING = Path("/workspace/trading")
SCAN = Path("/workspace/scan")
PAPER_CSV = TRADING / "paper_trades.csv"
TIER_CSV = TRADING / "tier_trades.csv"
HALT = TRADING / "HALT"
REPORTED = SCAN / f"reported_{TODAY}.json"
OUT_STATE = Path("/tmp/autotrader_fire_state.json")
TIERS_LOG = Path("/tmp/autotrader_run_tiers.out")
MOVERS_LOG = Path("/tmp/autotrader_scan_movers.out")
PENNY_LOG = Path("/tmp/autotrader_penny_live.out")
BACKFILL_LOG = Path("/tmp/autotrader_journal_backfill.out")

# 2026-12-01: NYSE holiday / half-day calendar (stdlib only). Never let it break a fire.
try:
    sys.path.insert(0, str(TRADING))
    import market_calendar as MCAL
    MARKET_OPEN_DAY = MCAL.is_trading_day(NOW)
    CLOSE_SHIFT = MCAL.close_relative_hm
except Exception:
    MCAL = None
    MARKET_OPEN_DAY = NOW.weekday() < 5
    CLOSE_SHIFT = lambda hm, d=None: hm  # noqa: E731

seed = {}
if len(sys.argv) > 1 and sys.argv[1].strip():
    raw = sys.argv[1]
    if raw.startswith("{") or raw.startswith("["):
        try:
            seed = json.loads(raw)
        except Exception:
            seed = {}
    else:
        p = Path(raw)
        if p.exists():
            try:
                seed = json.loads(p.read_text())
            except Exception:
                seed = {}

def _run_key(s):
    return (s or "")[:19]  # YYYY-MM-DD HH:MM:SS


def _completed_since(prev_run):
    if not OUT_STATE.exists():
        return False
    try:
        st = json.loads(OUT_STATE.read_text())
    except Exception:
        return False
    if not isinstance(st.get("paper_trades_lines"), int):
        return False
    return _run_key(st.get("last_run")) > _run_key(prev_run)


LOCK_PATH = Path("/tmp/autotrader_routine_fire.lock")
_lock_fh = open(LOCK_PATH, "a")
_prev_run = seed.get("last_run") if isinstance(seed.get("last_run"), str) else ""
try:
    fcntl.flock(_lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    # Another fire is in progress. Wait for it, then skip if it completed.
    fcntl.flock(_lock_fh, fcntl.LOCK_EX)
    if _completed_since(_prev_run):
        sys.exit(0)
else:
    # We got the lock immediately. Skip if a prior attempt of this slot already finished
    # (e.g. the TS cell aborted after starting the fire script).
    if _completed_since(_prev_run):
        sys.exit(0)

messages = []
errors = []


def run(cmd, log, timeout=700, cwd=None):
    with open(log, "w") as out:
        p = subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    text = log.read_text(errors="replace") if log.exists() else ""
    return p.returncode, text


def extract_json(text):
    dec = json.JSONDecoder()
    last = None
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "{":
            try:
                obj, end = dec.raw_decode(text, i)
                if isinstance(obj, dict):
                    last = obj
                i = end
            except json.JSONDecodeError:
                i += 1
        else:
            i += 1
    return last


def file_lines(path):
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def is_noise(line):
    l = line.lower()
    return any(s in l for s in (
        "pandas4warning", "pdep-8", "inplace keyword",
        "quotes.sort_index", "data.rename", "data.sort_index",
        "deprecated and will be removed",
    ))


def error_excerpt(text, n=12):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not is_noise(ln)]
    hit = [ln for ln in lines if re.search(r"(error|exception|traceback|fatal|failed)", ln, re.I)]
    pick = hit[-n:] if hit else lines[-n:]
    return " | ".join(ln[:240] for ln in pick)[:1500]


def money(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    sign = "-" if v < 0 else ""
    return "%s$%.2f" % (sign, abs(v))


def num(x, d=4):
    try:
        s = ("%.*f" % (d, float(x))).rstrip("0").rstrip(".")
        return s if s else "0"
    except (TypeError, ValueError):
        return str(x)


def r_mult(x):
    try:
        if x is None or x == "":
            return "n/a"
        return "%+.2fR" % float(x)
    except (TypeError, ValueError):
        return str(x)


def tag_of(rec):
    t = (rec.get("tier") or rec.get("strategy") or "").upper()
    if "100K" in t:
        return rec.get("tier") or t
    if "100" in t:
        return "$100"
    if "200" in t:
        return "$200"
    if "500" in t:
        return "$500"
    return rec.get("tier") or "?"


def fmt_tier_group(recs):
    recs = [r for r in recs if isinstance(r, dict)]
    if not recs:
        return None
    r0 = recs[0]
    ev = (r0.get("event") or r0.get("side") or "").upper()
    strat = r0.get("strategy") or "BOOK"
    book = re.sub(r"_(100|200|500)$", "", strat)
    sym = r0.get("symbol") or "?"
    side = r0.get("side") or ""
    price = r0.get("price")
    stop = r0.get("stop")
    rmult = r0.get("r_multiple") if r0.get("r_multiple") not in (None, "") else r0.get("R")
    reason = (r0.get("reason") or "").strip()
    if len(reason) > 180:
        reason = reason[:177] + "..."
    order = {"$100": 0, "$200": 1, "$500": 2}
    recs_sorted = sorted(recs, key=lambda x: order.get(tag_of(x), 9))
    parts = []
    for rec in recs_sorted:
        tag = tag_of(rec)
        qty = rec.get("qty") or rec.get("shares")
        px = rec.get("price")
        pnl = rec.get("realized_pnl")
        bit = "%s: %s sh @ $%s" % (tag, qty, num(px))
        if ev in ("CLOSE", "SCALE", "SELL") or (rec.get("side") or "").lower() == "sell":
            if pnl not in (None, ""):
                bit += " P&L " + money(pnl)
        parts.append(bit)
    head = "PAPER: %s %s %s @ $%s, stop $%s" % (book, sym, ev or side, num(price), num(stop))
    if ev in ("CLOSE", "SCALE", "SELL") and rmult not in (None, ""):
        head += ", " + r_mult(rmult)
    head += " — " + "; ".join(parts)
    if reason and ev in ("CLOSE", "SCALE"):
        head += ". " + reason
    return head


def flatten_events(obj, kind):
    items = obj.get(kind) if isinstance(obj, dict) else None
    if not items:
        return []
    if isinstance(items, dict):
        out = []
        for k, v in items.items():
            if isinstance(v, list):
                for it in v:
                    if isinstance(it, dict):
                        it = dict(it)
                        it.setdefault("tier", k)
                        out.append(it)
            elif isinstance(v, dict):
                v = dict(v)
                v.setdefault("tier", k)
                out.append(v)
        return out
    if isinstance(items, list):
        return [x for x in items if isinstance(x, dict)]
    return []


def read_csv_from(path, start_lines):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        all_lines = f.readlines()
    kept = all_lines[max(start_lines, 1):]
    if not kept or not all_lines:
        return []
    rows = []
    for raw in kept:
        raw_s = raw.strip()
        if not raw_s:
            continue
        try:
            rec = next(csv.DictReader([all_lines[0], raw]))
            rows.append(rec)
        except Exception:
            rows.append({"_raw": raw_s})
    return rows


def group_tier_rows(rows):
    groups = []
    for rec in rows:
        if "_raw" in rec:
            groups.append(("raw", rec, None))
            continue
        k2 = (rec.get("strategy") or "", rec.get("symbol") or "", rec.get("event") or rec.get("side") or "")
        if groups and groups[-1][0] == "grp" and groups[-1][1] == k2:
            groups[-1][2].append(rec)
        else:
            groups.append(["grp", k2, [rec]])
    return groups


paper_before = file_lines(PAPER_CSV)
tier_before = file_lines(TIER_CSV)
start_paper = paper_before
start_tier = tier_before
if isinstance(seed.get("paper_trades_lines"), int) and seed["paper_trades_lines"] >= 0:
    start_paper = seed["paper_trades_lines"]
if isinstance(seed.get("tier_trades_lines"), int) and seed["tier_trades_lines"] >= 0:
    start_tier = seed["tier_trades_lines"]
if start_paper > paper_before:
    start_paper = paper_before
if start_tier > tier_before:
    start_tier = tier_before

if HALT.exists():
    messages.append(
        "PAPER: manual HALT file is present at /workspace/trading/HALT. "
        "Broker entries are blocked; paper commands still ran to manage any open positions."
    )

# Weekday NYSE holiday: nothing trades, so skip every scan/book command and stay silent.
HOLIDAY = NOW.weekday() < 5 and not MARKET_OPEN_DAY
if HOLIDAY:
    rc, out = 0, ""
else:
    rc, out = run([PYBIN, "-m", "lib.halts", "--check", "T"], Path("/tmp/autotrader_halts.out"), timeout=120)
halt_j = extract_json(out) or {}
if rc != 0:
    errors.append("lib.halts --check T failed (exit %s): %s" % (rc, error_excerpt(out) or "no output"))
elif halt_j.get("feed_ok") is False:
    messages.append("PAPER: halt feed is not OK (%s)." % (halt_j.get("reason") or "unknown reason"))

if HOLIDAY:
    rc, out = 0, ""
else:
    rc, out = run([PYBIN, "-m", "lib.breaker", "status"], Path("/tmp/autotrader_breaker.out"), timeout=60)
brk = extract_json(out) or {}
if rc != 0:
    errors.append("lib.breaker status failed (exit %s): %s" % (rc, error_excerpt(out) or "no output"))
elif brk.get("blocked"):
    messages.append("PAPER: breaker is blocking entries (%s)." % (brk.get("reason") or "blocked"))

tiers_j = {}
if not HOLIDAY:
    rc, out = run([PYBIN, "-m", "lib.strategy_lab", "run-tiers"], TIERS_LOG, timeout=700)
    tiers_j = extract_json(out) or {}
    if rc != 0:
        errors.append("run-tiers failed (exit %s): %s" % (rc, error_excerpt(out) or "no output"))

    rc, out = run(
        [PYBIN, "-m", "lib.strategy_lab", "scan-movers", "--max-price", "250.0", "--top", "30"],
        MOVERS_LOG,
        timeout=700,
    )
    if rc != 0:
        errors.append("scan-movers failed (exit %s): %s" % (rc, error_excerpt(out) or "no output"))

penny_j = None
if MARKET_OPEN_DAY and HM >= "09:30" and HM <= CLOSE_SHIFT("16:05", NOW):
    rc, out = run(
        [str(SCAN / ".venv/bin/python"), "penny_runner.py", "live"],
        PENNY_LOG,
        timeout=700,
        cwd=str(SCAN),
    )
    penny_j = extract_json(out) or {}
    if rc != 0:
        errors.append("penny_runner live failed (exit %s): %s" % (rc, error_excerpt(out) or "no output"))

last_backfill = seed.get("last_backfill_date") if isinstance(seed.get("last_backfill_date"), str) else None
if MARKET_OPEN_DAY and HM >= CLOSE_SHIFT("15:55", NOW) and HM <= CLOSE_SHIFT("16:10", NOW) and last_backfill != TODAY:
    rc, out = run([PYBIN, "-m", "lib.journal", "backfill", "--date", TODAY], BACKFILL_LOG, timeout=300)
    if rc != 0:
        errors.append("journal backfill --date %s failed (exit %s): %s" % (TODAY, rc, error_excerpt(out) or "no output"))
    else:
        last_backfill = TODAY

new_tier = read_csv_from(TIER_CSV, start_tier)
new_paper = read_csv_from(PAPER_CSV, start_paper)

seen_paper_keys = set()
for g in group_tier_rows(new_tier):
    if g[0] == "raw":
        messages.append("PAPER: new tier trade: %s" % (g[1].get("_raw", "")[:300]))
        continue
    recs = g[2]
    msg = fmt_tier_group(recs)
    if msg:
        messages.append(msg)
    for rec in recs:
        seen_paper_keys.add((rec.get("symbol"), rec.get("side"), rec.get("price"), rec.get("qty"), (rec.get("time") or "")[:16]))

for rec in new_paper:
    if "_raw" in rec:
        messages.append("PAPER: new paper trade: %s" % rec["_raw"][:300])
        continue
    key = (rec.get("symbol"), rec.get("side"), rec.get("price"), rec.get("qty"), (rec.get("time") or "")[:16])
    if key in seen_paper_keys:
        continue
    strat = re.sub(r"_(100|200|500)$", "", rec.get("strategy") or "BOOK")
    ev = (rec.get("side") or "").upper()
    msg = "PAPER: %s %s %s @ $%s, stop $%s" % (strat, rec.get("symbol"), ev, num(rec.get("price")), num(rec.get("stop")))
    if rec.get("R") not in (None, ""):
        msg += ", " + r_mult(rec.get("R"))
    if rec.get("qty") not in (None, ""):
        msg += " — %s sh" % rec.get("qty")
    if rec.get("book_pnl") not in (None, "") and ev == "SELL":
        msg += ", book P&L " + money(rec.get("book_pnl"))
    reason = (rec.get("reason") or "").strip()
    if reason and ev == "SELL":
        msg += ". " + reason[:180]
    messages.append(msg)

if not new_tier and not new_paper and isinstance(tiers_j, dict):
    extra = flatten_events(tiers_j, "opened") + flatten_events(tiers_j, "closed")
    if extra:
        bits = []
        for e in extra:
            bits.append("%s %s %s @ $%s" % (
                e.get("event", e.get("side", "?")),
                e.get("strategy", e.get("book", "")),
                e.get("symbol"),
                num(e.get("price", e.get("fill"))),
            ))
        messages.append("PAPER: run-tiers reported " + ", ".join(bits))
    gb = tiers_j.get("gap_books") if isinstance(tiers_j.get("gap_books"), dict) else {}
    g_extra = flatten_events(gb, "opened") + flatten_events(gb, "closed")
    if g_extra:
        bits = []
        for e in g_extra:
            bits.append("%s %s %s @ $%s" % (
                e.get("event", e.get("side", "?")),
                e.get("strategy", e.get("book", "")),
                e.get("symbol"),
                num(e.get("price", e.get("fill"))),
            ))
        messages.append("PAPER: gap book " + ", ".join(bits))

rep = {}
if REPORTED.exists():
    try:
        rep = json.loads(REPORTED.read_text())
    except Exception as e:
        errors.append("could not read %s: %s" % (REPORTED.name, e))
        rep = {}

pr = rep.get("penny_runner") if isinstance(rep.get("penny_runner"), dict) else {}
delivered = list(rep.get("penny_delivered_to_rahul") or [])
events_delivered = list(rep.get("penny_events_delivered_to_rahul") or [])
if isinstance(penny_j, dict) and isinstance(penny_j.get("undelivered_alerts"), list):
    undelivered = [k for k in penny_j["undelivered_alerts"] if k not in delivered]
else:
    undelivered = [k for k in pr.keys() if k not in delivered]


def share_plan(alert):
    opened = []
    if isinstance(penny_j, dict) and isinstance(penny_j.get("opened"), list):
        opened = [o for o in penny_j["opened"] if isinstance(o, dict) and o.get("symbol") == alert.get("symbol")]
    if opened:
        order = {"$100": 0, "$200": 1, "$500": 2}
        bits = []
        for o in sorted(opened, key=lambda x: order.get(tag_of(x), 9)):
            bits.append("%s: %s sh @ $%s" % (tag_of(o), o.get("qty"), num(o.get("price"))))
        return "; ".join(bits)
    book = alert.get("book") or ""
    if any(s in str(book).lower() for s in ("alert-only", "no paper", "skipped")):
        return book
    bk = penny_j.get("book") if isinstance(penny_j, dict) else None
    px = alert.get("entry") or alert.get("price")
    try:
        pxf = float(px)
    except (TypeError, ValueError):
        return book or ""
    if isinstance(bk, dict) and pxf > 0:
        labels = [("TIER_100", "$100"), ("TIER_200", "$200"), ("TIER_500", "$500")]
        parts = []
        for key, lab in labels:
            node = bk.get(key) or bk.get(lab) or {}
            q = None
            if isinstance(node, dict):
                for p in node.get("open") or []:
                    if isinstance(p, dict) and p.get("symbol") == alert.get("symbol"):
                        q = p.get("qty")
                        break
            if q is not None:
                parts.append("%s: %s sh" % (lab, q))
        if parts:
            return "; ".join(parts)
    return book or ""


def dil_note(alert):
    bits = []
    if alert.get("dilution"):
        bits.append("dilution " + str(alert["dilution"]))
    filings = alert.get("filings") or []
    if filings:
        bits.append("filings " + ", ".join(str(x) for x in filings[:4]))
    if alert.get("recent_split"):
        bits.append("reverse-split/split note: " + str(alert["recent_split"]))
    return "; ".join(bits)


def fmt_penny_alert(key, alert):
    sym = alert.get("symbol") or str(key).split("|")[0]
    px = alert.get("price") or alert.get("entry")
    chg = alert.get("chg_pct")
    setup = alert.get("setup") or ""
    entry = alert.get("entry") or px
    stop = alert.get("stop")
    stop_pct = alert.get("stop_pct")
    t1 = alert.get("t1_+50%")
    t2 = alert.get("t2_+100%")
    rvol = alert.get("rvol")
    if isinstance(chg, (int, float)):
        chg_s = "+%s%%" % chg if chg >= 0 else "%s%%" % chg
    elif chg not in (None, ""):
        chg_s = str(chg) + "%"
    else:
        chg_s = ""
    if setup == "GAP_FLAG" or "alert-only" in str(alert.get("book") or "").lower():
        msg = "PENNY RUNNER (PAPER) %s $%s %s — %s (alert only, no paper entry)" % (
            sym, num(px), chg_s, setup or "GAP_FLAG",
        )
        plan = alert.get("plan")
        if plan:
            msg += ". " + plan
    else:
        volbit = " on %sx volume" % num(rvol, 1) if rvol not in (None, "") else ""
        msg = "PENNY RUNNER (PAPER) %s $%s %s — new day high%s." % (sym, num(px), chg_s, volbit)
        msg += " Entry ~%s," % num(entry)
        if stop not in (None, ""):
            if stop_pct not in (None, ""):
                msg += " stop %s (-%s%%)," % (num(stop), num(stop_pct, 1))
            else:
                msg += " stop %s," % num(stop)
        t1s = "$%s" % num(t1) if t1 not in (None, "") else "+50%"
        t2s = "$%s" % num(t2) if t2 not in (None, "") else "+100%"
        msg += " sell 1/3 at +50%% (%s), 1/3 at +100%% (%s), trail rest under 10-min low." % (t1s, t2s)
    sh = share_plan(alert)
    if sh:
        msg += " " + sh + "."
    dn = dil_note(alert)
    if dn:
        msg += " Note: " + dn + "."
    return msg


new_delivered = []
for key in undelivered:
    alert = pr.get(key) if isinstance(pr.get(key), dict) else None
    if alert is None and isinstance(penny_j, dict):
        for a in penny_j.get("alerts") or []:
            if isinstance(a, dict) and (a.get("key") or a.get("symbol")) == key:
                alert = a
                break
    if not isinstance(alert, dict):
        alert = {"symbol": str(key).split("|")[0], "key": key}
    messages.append(fmt_penny_alert(key, alert))
    new_delivered.append(key)

evs = []
if isinstance(rep.get("penny_trade_events"), list):
    evs.extend([e for e in rep["penny_trade_events"] if isinstance(e, dict)])
if isinstance(penny_j, dict):
    for e in (penny_j.get("opened") or []) + (penny_j.get("events") or []):
        if isinstance(e, dict):
            evs.append(e)


def event_key(e):
    if e.get("key"):
        return str(e["key"])
    return "|".join(str(e.get(k, "")) for k in ("time", "tier", "strategy", "symbol", "event", "qty", "price"))


new_event_keys = []
pending_ev = []
seen_ek = set(events_delivered)
for e in evs:
    k = event_key(e)
    if k in seen_ek:
        continue
    seen_ek.add(k)
    pending_ev.append(e)
    new_event_keys.append(k)

egroups = []
for e in pending_ev:
    k2 = (e.get("symbol"), e.get("event") or e.get("side"), (e.get("time") or "")[:16])
    if egroups and egroups[-1][0] == k2:
        egroups[-1][1].append(e)
    else:
        egroups.append([k2, [e]])

for _, recs in egroups:
    ev = (recs[0].get("event") or recs[0].get("side") or "?").upper()
    msg = fmt_tier_group([{**r, "strategy": r.get("strategy") or "PENNY_RUNNER"} for r in recs])
    messages.append(msg or "PAPER: PENNY_RUNNER %s %s" % (recs[0].get("symbol"), ev))

if new_delivered or new_event_keys:
    try:
        if REPORTED.exists():
            rep = json.loads(REPORTED.read_text())
        else:
            rep = {"tickers": [], "reported": {}, "delivered_to_rahul": []}
        pd = list(rep.get("penny_delivered_to_rahul") or [])
        for k in new_delivered:
            if k not in pd:
                pd.append(k)
        rep["penny_delivered_to_rahul"] = pd
        ed = list(rep.get("penny_events_delivered_to_rahul") or [])
        for k in new_event_keys:
            if k not in ed:
                ed.append(k)
        rep["penny_events_delivered_to_rahul"] = ed
        tmp = Path(str(REPORTED) + ".tmp")
        tmp.write_text(json.dumps(rep, indent=2) + "\n")
        os.replace(tmp, REPORTED)
    except Exception as e:
        errors.append("failed to update %s: %s" % (REPORTED.name, e))

paper_after = file_lines(PAPER_CSV)
tier_after = file_lines(TIER_CSV)

OUT_STATE.write_text(json.dumps({
    "paper_trades_lines": paper_after,
    "tier_trades_lines": tier_after,
    "last_backfill_date": last_backfill,
    "last_run": TS,
    "messages": messages,
    "errors": errors,
}))

for m in messages:
    print(m)
for e in errors:
    print("PAPER error: " + e)
