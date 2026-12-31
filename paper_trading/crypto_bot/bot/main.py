"""Alias entry point so both `python -m bot.main --once` and `python -m bot.scanner --once` work."""
from .scanner import main

if __name__ == "__main__":
    main()
