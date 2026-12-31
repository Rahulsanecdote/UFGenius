# /workspace/scan — penny-momentum toolkit
Python: /workspace/scan/.venv/bin/python (system python3 has no yfinance/pandas). Tests: `.venv/bin/python -m pytest -q tests`.
- `scan.py [--mode early|change]` — scanner (any cwd), writes latest.csv; `--mode change` = old behaviour. Backup: scan.py.bak_20261021
- `python -m lib.check TICKER --bars bars.csv | --yf [--overnight-ok]` — JSON verdict; exit 0 qualifies / 1 no / 3 error
- `python -m lib.halts --check T [T..] | --list` — Nasdaq halt feed; exit 2 if unsafe
- `python -m lib.breaker status|error --context ..|reset|halt|resume` — kill switch = /workspace/trading/HALT
- `python -m lib.backtest --symbols ... [--early]` — replay with costs. Results: bt_*.csv
Modules: bars, features, early, strategy, risk, outcomes, halts, breaker, check, backtest (ported/adapted from UFGenius).
- 2026-12-01 NYSE calendar: `/workspace/trading/market_calendar.py` (stdlib; shim `lib/market_calendar.py`). `python3 /workspace/trading/market_calendar.py --check [DATE]` -> JSON, exit 0 trading day / 3 closed. Half days (13:00 close) shift close-anchored cutoffs 3h earlier (flatten 15:50->12:50). Wired: lib.tiers (run-tiers), lib.gap_books, lib.strategy_lab (scan-movers, options-check `session` block), penny_runner (live, research holiday skip unless --force, replay/research per-day eod), scan.py, trading/autotrader_routine_fire.py. Tests: tests/test_market_calendar.py; pmc cross-check: `.venv-calcheck/bin/python -m pytest tests/test_market_calendar.py -k pandas_market`.

## 2026-12-01 jemfix (penny_runner, PAPER)
- `penny_runner.py fast --loop` also checks GAP_PMH / GAP_RUN every minute on the day's flagged gappers (`gapper/flagged_<day>.json`) and writes **alert-only** entries (key `SYM|SETUP`, same key as the 5-min `live` pass, so dedupe holds) into `reported_<day>.json` → undelivered_alerts. No entry rules or live_setups changed.
- Paper book: one open position per tier (`_paper_enter` skips any tier with an open position; leftover cash is not enough), matching the research `_book`.
- Backups: `*.bak_2026-12-01_jemfix`. Review: `penny/jem_review_2026-12-01.md`.

## 2026-12-01 review plan (penny_runner, PAPER; Rahul: "Yes, apply the whole plan")
- Full write-up: `penny/REVIEW_PLAN_2026-12-01.md`. Helpers: `lib/penny_review.py`. Frozen spec: `penny/FROZEN_RULES_PMH_BREAK_2026-12-01.md`.
- Paper entries: 0.5% risk sizing (no more full buying power); fail closed on halt feed / quote / premarket data / SEC lookup; universe $1-$10 prior close (effective $1-$2 with the frozen signal), gap >= 15%, premarket $ vol >= $1M, spread <= 1%; hard dilution/split/tender vetoes; weekly -3R and 15% drawdown stops; GAP_PMH now alert-only.
- `fill_mode` "pess" (ask + size cost, limit exits on a 1-tick trade-through, stops at the bid minus half spread, sale fees, cents ledger).
- Signal log: `/workspace/trading/penny_signal_log.csv`. Gates: `.venv/bin/python penny/review/gate_check.py`. Re-run: `.venv/bin/python penny/review/rerun_2026-12-01.py`.
- `research` is frozen: it logs `penny/review/research_proposal_<day>.json` + trial counter and never rewrites live_config.
- Tests: `tests/test_penny_review_2026_12_01.py`. Backups: `*.bak_2026-12-01_review`.
