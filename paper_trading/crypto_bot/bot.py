#!/usr/bin/env python3
"""Top-level CLI entry point for /workspace/crypto_bot/bot.py."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot.scanner import main

if __name__ == "__main__":
    main()
