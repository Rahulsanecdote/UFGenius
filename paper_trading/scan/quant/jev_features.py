"""Point-in-time Jev (TypeSafe jev-1.14) features per symbol-day for the continuation model.
Headlines: Google News RSS restricted to items dated BEFORE the event day (after:D-4 before:D), titles mentioning the ticker,
so nothing published during/after the move can leak in. SEC history isn't available point-in-time, so it's marked unavailable.
Uses the existing lib/jev_client (key loaded from env/.env, never printed)."""
import sys, re, time, json, html, urllib.parse, urllib.request
sys.path.insert(0, "/workspace/scan/lib")
import pandas as pd
import jev_client as j

Q = "/workspace/scan/quant"
SEC_NA = "SEC filing history not available for this historical replay (point-in-time)."

def headlines(sym, day):
    d = pd.Timestamp(day)
    q = f'"{sym}" stock after:{(d - pd.Timedelta(days=4)).date()} before:{d.date()}'
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    for k in range(3):
        try:
            t = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read().decode("utf8", "ignore")
            break
        except Exception:
            time.sleep(2 + 3 * k); t = ""
    items = re.findall(r"<item>.*?<title>(.*?)</title>.*?<pubDate>(.*?)</pubDate>", t, re.S)
    out = []
    for title, pub in items:
        title = html.unescape(title)
        if pd.Timestamp(pub).tz_convert("America/New_York").date() >= d.date():
            continue
        if re.search(rf"\b{re.escape(sym)}\b", title):
            out.append(title)
    return out[:8], bool(t)

if __name__ == "__main__":
    ev = pd.read_pickle(f"{Q}/events.pkl")
    sd = ev[["sym", "day"]].drop_duplicates().values.tolist()
    path = f"{Q}/jev_features.json"
    try: done = json.load(open(path))
    except Exception: done = {}
    for n, (s, dy) in enumerate(sd):
        k = f"{s}|{dy}"
        if k in done: continue
        hl, fetched = headlines(s, dy)
        r = j.evaluate_catalyst_and_dilution(s, hl, SEC_NA)
        done[k] = dict(n_headlines=len(hl), fetched=fetched, fallback=bool(r.get("fallback")), reason=r.get("fallback_reason"),
                       cat=r.get("catalyst_quality"), dil=r.get("dilution_risk"), cont=r.get("continuation_score"),
                       trap=r.get("p_offering_or_trap"), headlines=hl)
        if n % 25 == 0:
            json.dump(done, open(path, "w")); print(n, len(sd), k, len(hl), r.get("fallback_reason"), flush=True)
        time.sleep(0.4)
    json.dump(done, open(path, "w"))
    ok = sum(not v["fallback"] for v in done.values())
    print("done", len(done), "jev_ok", ok, "with_headlines", sum(v["n_headlines"] > 0 for v in done.values()))
