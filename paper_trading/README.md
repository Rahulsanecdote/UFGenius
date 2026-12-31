# Paper trading system

A snapshot of the stock scanner, strategy lab, paper trading books, and crypto bot. It is separate from the existing application in `src/`.

**This system is paper only. Live trading is disabled.** `LIVE_TRADING_ENABLED = False` in the code, and `live_trading_enabled` is `false` in `trading/strategy_lab.json`. Options are paper only. The crypto bot accepts only `SIMULATED` and `PAPER` modes.

## Contents

| Path | Purpose |
| --- | --- |
| `scan/` | Scanners for early movers, runners, outliers, penny stocks, and gappers. |
| `scan/lib/` | Market data, alert tiers, SEC dilution checks, halt detection, circuit breaker, backtesting, strategy lab, tier books, and gap books. |
| `scan/penny/`, `scan/runners/` | Penny-stock configuration and SEC filing filter, plus runner research. |
| `scan/quant/` | Research on position sizing, exits, and signal quality. |
| `scan/tests/` | Scanner and strategy tests. |
| `trading/` | Paper auto-trader, book state, options rules, NYSE market calendar, grading scripts, and weekly scorecards. |
| `crypto_bot/` | Crypto scanner and trading bot, configuration, tests, and the saved crypto tier book in `crypto_bot/logs/tier_books.json`. |
| `data/` | Paper trade history, options history, scorecards, trade ideas, daily strategy lab notes, and log-only signals. |
| `research/` | First-pullback backtest code and summaries from December 29, 2026, and grading scripts from December 29 and 30. |

Brokerage account identifiers were removed from this public copy.

## Configuration

Set the environment variables you need in your shell. `.env.example` lists the supported names.

```bash
export TYPESAFE_API_KEY="<your key>"
export SEC_USER_AGENT="Your Name your-email@example.com"
export ALPACA_API_KEY="<Alpaca paper key>"
export ALPACA_SECRET_KEY="<Alpaca paper secret>"
```

The crypto bot also loads `crypto_bot/.env`; copy `paper_trading/.env.example` there and write each setting as `NAME=value`. The scanner does not automatically load `paper_trading/.env`, so export its variables in the shell. The scanner can read `scan/.env` for the TypeSafe key. The original absolute scanner paths are also checked for Alpaca credentials (see `scan/lib/data.py`). Use only paper brokerage keys, and never commit `.env` files.

## Running

This snapshot preserves the original layout: `scan/`, `trading/`, and `crypto_bot/` are sibling directories. Some scripts and configurations still use absolute paths under `/workspace`, and the running system kept its trade CSVs in `/workspace/trading` rather than in `data/`. Adjust those paths, or copy the data files into the corresponding working directories, before running elsewhere. Avoid running against an active installation's working directories.

```bash
cd paper_trading/scan
./bootstrap.sh
./py -m pytest -q tests

cd ../crypto_bot
python3 -m pip install -r requirements.txt pytest
python3 -m pytest -q tests
```

The repository-wide pytest run skips these bundled suites because they need their own working directories and dependencies.
