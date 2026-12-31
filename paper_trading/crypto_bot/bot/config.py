"""Central configuration. Mode defaults to SIMULATED and must be changed explicitly."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MODE = os.getenv("BOT_MODE", "SIMULATED").upper()  # SIMULATED | PAPER
LIVE_TRADING_ENABLED = False
assert MODE in {"SIMULATED", "PAPER"}, f"Only SIMULATED and PAPER modes are allowed; invalid BOT_MODE={MODE}"

SYMBOLS = [
    "BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "ADA/USD",
    "DOGE/USD", "AVAX/USD", "LINK/USD", "LTC/USD", "DOT/USD",
]
TIMEFRAME = os.getenv("BOT_TIMEFRAME", "15Min")  # "15Min" or "1Day"
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "900"))  # 15 min

# Strategy parameters
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
RSI_MIN = 50.0
RSI_MAX = 70.0

# Hard risk limits (enforced by RiskManager; cannot be overridden by Analyst)
RISK_PER_TRADE = 0.02        # 2% of equity max risk per trade
MAX_POSITION_PCT = float(os.getenv("MAX_POSITION_PCT", "0.20"))  # 20% max equity/cash notional per coin
BUYING_POWER_BUFFER = float(os.getenv("BUYING_POWER_BUFFER", "0.95"))  # 5% reserve for Alpaca market-order collar + fees
MIN_REWARD_RISK = 2.0        # minimum 2:1 reward-to-risk
STOP_PCT = 0.02              # default 2% stop distance below entry
FEE_RATE = float(os.getenv("FEE_RATE", "0.0015"))  # 2026-11-09: 0.15%/side maker fee (limit-order entries); was 0.25% taker
SLIPPAGE_RATE = 0.0005       # 0.05% per side estimated slippage

STARTING_EQUITY = float(os.getenv("STARTING_EQUITY", "10000"))

ALPACA_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_TRADING_URL = (
    "https://paper-api.alpaca.markets"
)
ALPACA_DATA_URL = "https://data.alpaca.markets"

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
CRYPTO_LAB_FILE = LOG_DIR / "crypto_lab.json"
DATA_URL = f"{ALPACA_DATA_URL}/v1beta3/crypto/us/bars"

# 2026-11-09 (research_2026-11-09.md, Rahul approved) -- PAPER ONLY
LIMIT_ENTRY = True                 # enter with a limit at the signal-bar close; skip if ask is above it (no chasing)
BAR_LOOKBACK_HOURS = int(os.getenv("BAR_LOOKBACK_HOURS", "96"))   # >=72h so EMA200 on 15m bars is warmed
USE_LAST_CLOSED_BAR = True         # evaluate signals on the last *completed* 15m bar, never the forming bar
PAUSED_STRATEGIES = {"RS_LEADER_PULLBACK", "VWAP_TREND"}
