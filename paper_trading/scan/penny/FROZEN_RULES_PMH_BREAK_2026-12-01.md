# PMH_BREAK — frozen rules (PAPER), effective 2026-12-01

Frozen per the 2026-12-01 outside review, approved by Rahul ("Yes, apply the whole plan"). **Do not change anything below until the
review's sample is complete (300+ trades on these exact rules; see `penny/review/gate_check.py`).** Every other idea, including
GAP_PMH, post-noon entries, chase caps, a wider price band, and exit tweaks, is a separate pre-registered hypothesis in `penny/review/hypotheses.csv`
and adds to `penny/review/trial_counter.json`.

Integrity: sha256 of `inspect.getsource(sig_pmh) + inspect.getsource(_mk) + inspect.getsource(_ok_time)` in `penny_runner.py` =
`5a0fff21f313890b661073898b4d85ae1f10d49298cf986607583a9ac70c5a5a` (checked by `tests/test_penny_review_2026_12_01.py`).

## Signal (penny_runner.sig_pmh)
- Universe the signal sees: listed US commons (`penny/data/universe_symbols.csv`), prior close $0.10–$2.00 (`P.min_pc/max_pc`).
  Candidate screen: Yahoo percent change > 8%, intraday price < $5, day volume > 100K (+ Nasdaq "most advanced"); fast loop keeps up to 80 names, refreshed every 300 s.
- Opening gap: first RTH bar open ≥ +15% over the prior close.
- Window: RTH bars 09:30–10:30 ET (half days: same window; `last_entry`/`eod` shift).
- Trigger: the FIRST 1-min bar that CLOSES above the premarket high AND above every earlier high of the day (premarket included),
  with ≥ $50K RTH dollar volume so far, and signal close ≤ $5.00 (`P.max_px`).
- Signal price = that bar's close. Stop = lowest RTH low so far, clamped to 5%–25% below the signal price (`min_stop` 0.05 / `max_stop` 0.25).
- Once per symbol per day (the fast loop marks it "signaled"); max 2 entries per symbol per day; no re-entry (`reentry` False).

## Entry
- 1-minute PAPER loop (`penny_runner.py fast --loop --until 11:00`, started ~09:20–09:28 ET) checks completed bars every 60 s;
  a signal older than 150 s is not entered (`FAST_CFG.fresh_sec`). The 5-minute `live` pass can also enter a fresh signal (≤ 10 min).
- No chase cap (`chase_cap` / `chase_cap_r` = null). Last entry 15:45 ET.
- One open penny position per tier; daily lockout after 1 losing trade (`max_losses_day` 1).
- SEC tender/fixed-price-deal skip (`sec_skip` true).

## Exit — C_thirds50_100_trail10
- Initial stop is close-based for PMH_BREAK (`close_stop_setups`): exit at the next bar's open after a 1-min CLOSE below the stop;
  hard intrabar stop 25% below entry (`disaster_pct` 0.25).
- Sell 1/3 at +50% and 1/3 at +100% (resting limits); after +50% move the stop to breakeven and trail under the lowest low of the
  last 10 minutes; anything left is sold at 15:55 ET.

## What changed on 2026-12-01 (process, NOT the signal)
Sizing (0.5% risk), fills (pessimistic model), entry gates (universe $1–$10 prior close / gap ≥ 15% / premarket $ volume ≥ $1M /
spread ≤ 1%, hard vetoes, fail closed on halt feed), loss limits (weekly −3R, 15% program drawdown). Because the frozen signal only
looks at prior close $0.10–$2.00, the effective entry universe is prior close **$1.00–$2.00**. Widening the scan to $10 is logged
as hypothesis H-007 and is not applied.
