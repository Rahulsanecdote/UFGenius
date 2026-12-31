# Review plan applied to the penny PAPER system — 2026-12-01 (~14:50 ET)

Rahul approved it ("Yes, apply the whole plan"). Everything is still PAPER (LIVE_TRADING_ENABLED = False). No orders were placed, nothing was bought, and the automated-vs-manual decision was not made.
Full detail: `/workspace/scan/penny/REVIEW_PLAN_2026-12-01.md`.

## What changed
- **Sizing.** Each trade risks 0.5% of the tier, never more than 1%. A position is capped at 25% of equity and at 1% of the last 5 minutes' dollar volume. A trade is skipped (and logged) when whole shares don't fit. Risk per trade: $100 → $0.35, $200 → $0.69, $500 → $1.73 at today's equity.
- **Entries fail closed.** No entry when the halt feed is down or unknown, when there's no usable live quote, when the spread is over 1%, when premarket data is missing, or when the SEC lookup fails. Hard vetoes: tender or deal price; S-1/F-1/424B within 30 days; an S-3/F-3 shelf on file; ATM, warrant or reverse-split language in a recent 8-K; a reverse split within 90 days. Alerts still go out and show the skip reason.
- **Universe.** Prior close $1–$10, gap at least 15%, premarket dollar volume at least $1M, spread at most 1%. PMH_BREAK is frozen at a prior-close band of $0.10–$2, so the band that actually trades is $1–$2.
- **PMH_BREAK frozen.** The rules are in `scan/penny/FROZEN_RULES_PMH_BREAK_2026-12-01.md`, and a test checks the source hash. Nightly research now only logs results and adds to the trial counter (932). GAP_PMH is now alert-only, logged as hypothesis H-002.
- **Pessimistic fills.** Buy at the ask plus a size cost. Limit exits fill only on a one-tick trade-through. Stops fill at the bid minus half the spread, or at the reopen after a pause. Sale fees are charged, prices are rounded to the tick, and cash is kept to the cent.
- **Loss limits.** The daily one-loss lockout stays. New: a weekly stop at −3R and a program stop at a 15% drawdown, with the peak measured from today's equity.
- **Signal log.** Every book signal goes to `/workspace/trading/penny_signal_log.csv`, with bid, ask, sizes, spread, source and signal-to-fill seconds. The quote comes from the nasdaq.com real-time quote, because there are no Alpaca keys.
- **New go-live gates.** `scan/penny/review/gate_check.py`.
- **Cash reconciled to the cent.** $69.06 / $138.70 / $345.19. Realized P&L is now −$30.94 / −$61.30 / −$154.81, which was −$30.92 / −$61.27 / −$154.73. The 2–8¢ drift was rounding: the book kept unrounded fills while the CSV keeps 4-decimal prices. GLAS cost $1.58 (1 × $1.5779) on both the $200 and $500 books; the $1.61 and $1.66 figures don't appear in our files.

## Re-run of past PMH_BREAK trades (cache only)
| set | tier | OLD (bar fills, full BP) | PESS fills, full BP | NEW (pess + 0.5% risk) | NEW + universe/vetoes/limits | NEW, spread ×2 + 10 s late |
|---|---|---|---|---|---|---|
| 20 days (11-02..11-30) | $100 | 16 tr, +$90.10, +0.15R, PF 1.91 | 16, +$11.26, −0.23R, PF 1.08 | 16, −$3.42, −0.44R, PF 0.44 | 3, −$1.00, −0.87R | 16, −$5.52, −0.68R |
| | $200 | 16, +$182.98, +0.15R, PF 1.93 | 16, +$23.12, −0.23R, 1.08 | 16, −$4.29, −0.29R, 0.65 | 3, −$2.55, −0.86R | 16, −$6.81, −0.48R |
| | $500 | 16, +$459.72, +0.15R, PF 1.93 | 16, +$63.60, −0.22R, 1.09 | 16, −$11.14, −0.27R, 0.64 | 3, −$6.15, −0.86R | 16, −$20.29, −0.48R |
| 29 sessions (10-20..11-30) | $100 | 24, +$151.62, +0.29R, PF 2.21 | 24, +$73.86, +0.02R, 1.42 | 24, −$1.92, −0.13R, 0.75 | 3, −$1.00, −0.87R | 24, −$4.65, −0.37R |
| | $200 | 24, +$305.85, +0.30R, 2.22 | 24, +$150.07, +0.02R, 1.42 | 24, −$1.41, −0.03R, 0.91 | 3, −$2.55, −0.86R | 24, −$5.27, −0.24R |
| | $500 | 24, +$767.27, +0.30R, 2.23 | 24, +$381.61, +0.02R, 1.43 | 24, −$2.37, −0.01R, 0.94 | 3, −$6.15, −0.86R | 24, −$15.04, −0.23R |

- **Sanity check passed.** The pessimistic model cuts profit in every set and tier; it never raises it.
- **The vetoes remove most trades.** 19–20 of the 29-session trades hit a veto, mostly S-3 shelves or recent offerings, and 4 more fall outside the $1+ band on $100. The premarket-volume and spread gates can't be checked on history, because Yahoo has no premarket volume or quotes. Under the price-band spread proxy (1.75–2.64%), the ≤1% spread gate would reject every historical trade. Live spreads on gappers can be tighter; GLAS was 0.43% today.

## Gate check (`gate_check.py`, sample: 29 sessions, NEW + vetoes, $500)
NOT READY. All 10 gates fail:
- Sample: 3 trades, not 300.
- Significance: −0.86R average, t −0.98.
- Deflated Sharpe: needs more trades (0.000 on the 24-trade NEW sample with 932 trials).
- PBO: 0.36, needs under 0.2.
- Stability: one quarter only.
- Outlier: fails.
- Costs: −0.23R.
- Forward: 0 trades.
- Micro-live: not started.
- Sign-off: none.

## For Rahul to decide
1. Quote and premarket data. A missing quote or missing premarket volume now blocks entries. The free nasdaq.com quote works today; if it breaks, paper entries stop. The ~$199/mo data is still his call.
2. Automated vs manual execution (unchanged; not decided).
3. Whether to reset the paper books to $100/$200/$500 for a clean frozen-rules forward sample. They now sit at $69.06/$138.70/$345.19, and the drawdown stop is measured from today.
4. Expect very few or no paper entries. Sub-$2 names with no shelf and no recent offering are rare, and at 0.5% risk the $100 book often rounds to 1 share or skips.

## Book reset (14:56 ET, Rahul: "Yes, reset the penny books to $100/$200/$500")
Archived the pre-reset book at `/workspace/trading/penny_runner_book.json.bak_2026-12-01_prereset` (cash was $69.06 / $138.70 / $345.19, realized −$30.94 / −$61.30 / −$154.81). New balances: **$100 / $200 / $500**, realized $0, no open positions. Weekly R and drawdown peaks were re-baselined to the new start equity. `forward_sample_since` is 2026-12-01T14:56:00-05:00; `gate_check.py` counts only review-plan paper trades after that time. Today's daily lockout was kept (WKHS and VHUB already lost; market still open). Trade CSV history was not deleted; three RESET marker rows were appended.
