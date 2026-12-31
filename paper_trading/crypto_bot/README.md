# Beginner Crypto Paper-Trading Bot (PAPER / SIMULATED only)

**No real money.** Two modes:
- **SIMULATED**: no keys needed. Uses real public 15-minute prices from Alpaca's market-data API and fills trades locally (pretend $10,000 account).
- **PAPER**: sends orders to Alpaca's *paper* account (`https://paper-api.alpaca.markets`). The bot refuses to start if the URL is anything else or the key doesn't start with `PK` (paper keys start with PK).

## Setup (one time)
1. Install Python 3.10+ from https://python.org (on Linux/macOS it's often already installed: `python3 --version`).
2. Open a terminal in this folder: `cd crypto_bot`
3. Create a virtual environment: `python3 -m venv .venv`
4. Activate it: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
5. Install packages: `pip install -r requirements.txt`
6. Copy settings: `cp .env.example .env`. For PAPER mode, put your Alpaca **paper** key and secret in `.env` (from the Alpaca dashboard → Paper account → API Keys) and set `MODE=PAPER`.

## Run
- One scan cycle: `python -m bot.scanner --once` (add `--mode SIMULATED` or `--mode PAPER` to override `.env`)
- Keep running, scanning every 15 min (while terminal is open): `python -m bot.scanner`
- Daily summary: `python -m bot.summary` (or `python -m bot.summary 2026-10-23`)
- Tests: `pytest -q`

## Kill switch
- Create a file named `KILL` in this folder (`touch KILL`) → bot stops at next cycle. Delete it to resume.
- If today's realized loss reaches `MAX_DAILY_LOSS_PCT` (default 5%) of `STARTING_EQUITY`, the bot stops.

## Strategy (plain English)
Every 15 minutes, for BTC, ETH, SOL, XRP, ADA, DOGE, AVAX, LINK, LTC, DOT (vs USD):
- **Buy** when the fast average (EMA 9) crosses above the slow average (EMA 21) *and* RSI is between 50 and 70 (rising but not overheated).
- **Stop-loss** 2% below entry; **take-profit** 4% above (2:1 reward:risk).
- Position size is set so hitting the stop loses at most **2%** of the account (and never more than the account's cash).
- **Exit** at stop, take-profit, or when EMA 9 crosses back below EMA 21.
- Fees+slippage estimate: 0.30% per side, subtracted from P&L.

## Files explained
- `bot/config.py` – all settings (coins, EMA/RSI numbers, risk %, fees) and loads `.env`.
- `bot/data.py` – downloads real 15-minute price bars (public, no keys).
- `bot/analyst.py` – calculates EMA and RSI and decides BUY / SELL / HOLD.
- `bot/risk.py` – Risk Manager: checks stop-loss/take-profit exist, ≥2:1, sizes trade to 2% risk.
- `bot/executor.py` – places trades: PAPER (Alpaca paper API, with safety checks) or SIMULATED (local). Keeps open positions in `logs/sim_state.json`.
- `bot/scanner.py` – the main loop: kill-switch check → fetch data → Analyst → Risk Manager → Executor.
- `bot/logger.py` – writes `logs/trades.csv` (each closed trade) and `logs/events.csv` (errors, downtime, missed trades, kill switch).
- `bot/summary.py` – daily stats (trades, win rate, avg win/loss, P&L, max drawdown) vs buy-and-hold of the same coins that day.
- `tests/test_bot.py` – automatic checks of the math and safety rules.
- `.env.example` – template for your keys; copy to `.env` (never share `.env`).
- `.gitignore` – keeps `.env`, logs and the venv out of git.
- `requirements.txt` – Python packages to install. `pytest.ini` – test config.

Notes: times in logs are UTC. In PAPER mode, open positions are tracked by the bot; stops/targets are checked each 15-min cycle (not as live exchange orders), so price can move past them between checks.
