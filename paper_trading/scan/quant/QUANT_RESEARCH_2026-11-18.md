# Quant research layer: penny runners & gappers (2026-11-18, PAPER research only)

Data: 20-session Yahoo 1-min cache (2026-10-20 … 11-18), 2,264 penny symbol-days (prior close $0.10–$2) plus 123 gapper events ($2–$10.5 prior close),
costs as in penny_runner (half-spread + 0.5% slippage per side, +1% on stop fills). $100 full buying power. No orders, no keys printed,
`LIVE_TRADING_ENABLED = False`, live config **unchanged** (nothing passed the adoption bar → no `.bak_20261118_quant` needed).

Reproduce (all with `/workspace/scan/.venv/bin/python`, scipy + scikit-learn were added to that venv):
`quant/stats_validate.py`, `quant/build_events.py`, `quant/continuation.py`, `quant/model_pnl.py [col] [preds.pkl]`,
`quant/exits.py`, `quant/exit_book.py`, `quant/kelly.py`, `quant/selection_effect.py`, `quant/jev_features.py`, `quant/jev_lift.py`.
Every number below is in the matching `*.json` next to the script.

## 1. Is PMH_BREAK's edge statistically real?  → **Not yet.** Suggestive, not significant.

| PMH_BREAK book (19 trades, exit C) | value |
|---|---|
| Total / mean per trade | +$160.18 / +$8.43 (sd $25.89), +0.47R |
| Bootstrap 95% CI, mean P&L per trade | **−$2.29 … +$20.21** (P(mean ≤ 0) = 6.7%) |
| Day-block bootstrap 95% CI, 20-day total | −$46 … +$380 (P ≤ 0 = 6.8%) |
| One-sided t-test p / Wilcoxon p / sign test p | 0.087 / 0.199 / 0.50 |
| Without best trade: mean, t-test p | +$5.18, p = 0.17 |
| Per-trade Sharpe, PSR(SR>0) | 0.33, 0.94 |
| **Deflated Sharpe** (N = 60 variants in tonight's matrix / 337 penny configs ever tried / 921 incl. gapper sweeps) | **0.048 / 0.007 / 0.002** (expected max SR of noise = 0.68 / 0.85 / 0.94) |
| **CSCV probability of backtest overfitting** (60 variants × 20 days, 10 blocks, 252 splits) | **PBO 0.66** by total P&L (0.34 by Sharpe); in-sample winner's average OOS = −$31; IS→OOS slope −0.73 |
| Minimum trades for p < 0.05 at 80% power (at the current mean/sd) | **≈ 59 trades** (we have 19) |

Key finding: **every PMH_BREAK signal traded standalone (42 trades) loses −$49.77** (mean −$1.18, PF < 1, Kelly f* = 0).
The +$160 comes from the book rule "one position at a time, first alert of the day wins, stop after a loss".
First-of-day PMH breaks: 19 trades +$158; later ones: 23 trades −$208. Within-day permutation test p = 0.016 (only 9 days had
several signals; this is a post-hoc test, so treat as a hypothesis, but it supports keeping the current book rule).
Signals before 09:45 ET: +$65 (29); after: −$115 (13).
GAP_PMH (gapper, 7 trades, H1 −$2.82, ex-best −$10) is statistically indistinguishable from zero; it stays provisional.

## 2. Continuation model  P(+50% / +100% before −25%)

1,248 "momentum events" (1-min close at a new day high, ≥ +15% vs prior close, ≥ $50K traded, max one per 30 min per symbol; all 48 PMH signals included).
Labels from bars after a next-bar-open entry; same-bar ties counted as losses. Base rates: **+50% first: 5.1% (64)**, **+100% first: 2.1% (26)**.
Features at signal time only: gap, % up, % above open, log $ volume, relative volume vs 20-day ADV, minutes since open, distance from VWAP and day high,
15-min realized vol, 5-min momentum, distance above PM high, 1-min volume burst, log price, position in day range. (Float not available from the cache.)
CV: 5 contiguous date blocks, 1-day embargo each side (purged/embargoed).

| OOS | Brier | log-loss | AUC | Brier skill vs base rate |
|---|---|---|---|---|
| y50 base rate | 0.04878 | 0.2036 | 0.50 | 0 |
| y50 logistic (L2) | 0.04808 | **0.1897** | **0.737** | +1.4% (day-bootstrap 95% CI of Brier gain −0.0021…+0.0041, P(no gain)=0.34) |
| y50 gradient boosting | 0.04867 | 0.1931 | 0.741 | +0.2% |
| y100 logistic | 0.02088 | 0.0983 | 0.696 | −2.1% |
| y100 gradient boosting | 0.02034 | 0.1004 | 0.744 | +0.5% |

Reliability (y50 logistic): predicted 1.4% → 0.9% hit, 3.3% → 3.9%, 6.8% → 8.9%, 13.5% → 15.0%, but 25% → 11%, 50% → 33% (over-confident at the top; small bins).
Strongest standardized coefficients: volume burst +0.46, minutes since open −0.39, gap +0.33, distance below day high −0.31 (closer to HOD = better), realized vol +0.28.
Interpretation: **the model ranks events genuinely better than chance (AUC ≈ 0.74 OOS), but the calibrated probability gain is small and not significant.**

P&L use (OOS probabilities, a-priori thresholds = multiples of the training base rate, no tuning):

| $100 book | trades | total | H1 | H2 | ex-best |
|---|---|---|---|---|---|
| Current PMH_BREAK + exit C | 19 | **+$160.18** | +94.08 | +66.10 | +93.27 |
| PMH filtered p ≥ base rate | 17 | +$117.51 | +51.29 | +66.22 | +50.60 |
| PMH filtered p ≥ 1.5× base | 13 | +$128.18 | +61.42 | +66.76 | +61.27 |
| Model-selected momentum events (k = 0/1/2/3 × base) | 20–25 | +57.88 / +21.05 / −11.28 / +22.31 | | | all negative ex-best |
→ Filtering removed winners (NUWE/BURU-type) as often as losers. **Not adopted.**

Hawkes/self-exciting volume model: not fitted (Yahoo shows zero premarket volume and 1-min bars only); the volume-burst feature being the top
coefficient is consistent with self-excitation and is the natural next step once a tick/premarket-volume feed is available.

## 3. Exits from the path model

Post-entry 1-min log returns (183K bars): robust σ 0.86%/min, excess kurtosis ≈ 1,292, Student-t df = 1.66, **Hill tail index α ≈ 2.1**
(variance barely finite). Merton jump-diffusion (method of moments, jump = |r| > 4σ): jump probability 5.8%/min, jump sd 8%,
**77% of variance comes from jumps** → stop slippage like CHSN is structural: price gaps through stops; no stop rule can guarantee its level.
Variance ratios (Lo–MacKinlay): VR(10) = 0.55, VR(30) = 0.50, lag-1 autocorr −0.17 → strong short-horizon **mean reversion** on average;
after a stock is already +50%: VR(10) = 0.81, VR(30) = 0.74 → closer to a random walk (runners trend more, but still not persistent at 1-min scale).

Policy search by log-growth (full capital per trade, objective E[log(1+r)]) over exit C, 4 existing exits and 20 volatility-scaled
chandelier trails (stop = highest high × (1 − k·σ₁ₘ·√10), armed at +25%/+50%, optional ⅓ scale at +50%):
- On all 1,248 events every policy has **negative** mean log-growth (≈ −0.05/trade): the generic momentum entry has no edge; exits only reshape losses.
- Purged CV picks `Q_chand_k2_a0.25` in all 5 folds; OOS log-growth −0.0488 vs −0.0523 for exit C (diff +0.0035, t = 2.1).
- **But on the actual PMH book it is far worse:** +$30.47 (H2 −$3.14, ex-best −$12.57) vs +$160.18, because it cuts LABT (−$68), NUWE (−$32), BURU (−$30), TTEC (−$19).
  The closest alternative, k2 armed at +50% with ⅓ scale, made +$152.31 (H1 77.54 / H2 74.77) — still below exit C.
→ **Exit C kept.** The math agrees with the intuition: on average these stocks mean-revert, so tight trails look good on the average event,
but the P&L lives in the fat right tail (α ≈ 2), and only the loose 10-min-low trail holds through it.

## 4. Kelly sizing (information only; full buying power stays)

PMH book per-trade return on capital: mean +8.5%, sd 26%, worst −27%, best +67%.
- Full Kelly f* = **1.65** (μ/σ² ≈ 1.26); capped at 1 (no margin) → **full buying power is below full Kelly** if the 19-trade sample is the truth.
- Estimation risk dominates: bootstrap f* percentiles 5/25/50/75/95 = **0.00 / 0.95 / 1.69 / 2.39 / 3.0**; P(f* = 0) = 7%; t = 1.43.
- On the unbiased sample (all 42 PMH signals) f* = **0**.
- Drawdown-constrained (P(max DD > 30% over 60 trades) ≤ 5%): **f ≈ 0.20**. At f = 1, P(DD > 30%) ≈ 99% over 60 trades; median growth 27× / 5th pct 1.6× (optimistic: assumes the sample is the true distribution).
- Suggested option if Rahul ever wants it: ¼–½ Kelly ≈ 0.25–0.5 of buying power until 60 trades confirm the edge. Not applied.

## 5. Jev (TypeSafe jev-1.14) as features

Key loaded from `/workspace/scan/.env` via `lib/jev_client.py` (never printed). 788 symbol-days queried; **784 OK, 4 timeouts**.
Point-in-time inputs only: Google News RSS headlines dated **before** the event day and mentioning the ticker (453 symbol-days had any),
SEC history marked unavailable (the client's SEC summary is current-day, not point-in-time). Same-day premarket headlines were excluded to avoid leakage,
so this tests Jev's view of the prior-days news flow, not the live morning catalyst.

| OOS, 1,243 events | y50 log-loss | y50 AUC | y100 log-loss | y100 AUC |
|---|---|---|---|---|
| market features (logit) | 0.1902 | 0.737 | 0.0987 | 0.696 |
| market + Jev (logit) | 0.1971 | 0.703 | 0.0978 | 0.737 |
| Jev only (logit) | 0.2063 | 0.538 | 0.1006 | 0.522 |
Paired day-bootstrap: y50 log-loss gain from Jev = **−0.0069** (95% CI −0.018…+0.001, P(no gain) = 0.95); Brier gain −0.0007. y100: +0.0008 (CI −0.0016…+0.0035), not significant.
Univariate: high-"hard catalyst" tercile hit +50% 2.7% vs 6.0–6.8% for the others; prior news present 4.8% vs none 5.7%.
P&L: PMH filtered by market+Jev p ≥ base → +$70.95 (ex-best +$4.04) vs market-only +$117.51 vs current +$160.18.
→ **Jev features add no out-of-sample lift for the continuation model with point-in-time (prior-day) news; not adopted as a feature.**
Its existing live role (dilution/offering veto on early-mover alerts) is untouched; a fair test of the same-day catalyst view needs timestamped premarket headlines logged live going forward.

## Adoption decision
Nothing passed the bar (beat current OOS in both halves, survive without best trade, keep big runners). Live config and penny_runner.py unchanged.

## What to do next (math-driven)
1. Keep collecting live PMH_BREAK paper trades to reach ~60; re-run `stats_validate.py` weekly (DSR & PBO with the full trial count).
2. Log live Jev answers + same-day headlines with timestamps at signal time so a leakage-free same-day Jev test is possible in ~4–6 weeks.
3. Faster entries (the 5-min polling cost: $160 → ~$60) remain the biggest measurable lever; the first-of-day and before-09:45 effects say speed matters.
