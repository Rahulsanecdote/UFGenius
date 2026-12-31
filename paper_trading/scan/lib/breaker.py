"""Broker-agnostic circuit breaker (port of UFGenius src/alpaca/circuit_breaker.py).
State file: /workspace/trading/breaker_state.json. Manual kill switch: touch /workspace/trading/HALT."""
from __future__ import annotations
import argparse, json, os, sys
from datetime import datetime, timedelta, timezone
from typing import Optional

STATE = os.environ.get("BREAKER_STATE", "/workspace/trading/breaker_state.json")
HALT_FILE = os.environ.get("BREAKER_HALT_FILE", "/workspace/trading/HALT")
ERROR_WINDOW_MIN = 30
MAX_ERRORS = 3
MAX_DATA_AGE_SEC = 600   # quotes/bars older than 10 min block entries


def _now():
    return datetime.now(timezone.utc)


class Breaker:
    def __init__(self, state_path: str = STATE, halt_file: str = HALT_FILE):
        self.state_path, self.halt_file = state_path, halt_file
        self.errors: list[dict] = []
        try:
            with open(state_path) as fh:
                self.errors = json.load(fh).get("errors", [])
        except Exception:
            self.errors = []

    def _save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"errors": self.errors}, fh)
        os.replace(tmp, self.state_path)

    def _prune(self, now):
        cut = now - timedelta(minutes=ERROR_WINDOW_MIN)
        self.errors = [e for e in self.errors if datetime.fromisoformat(e["at"]) >= cut]

    def record_error(self, context: str = "", now: Optional[datetime] = None):
        now = now or _now()
        self.errors.append({"at": now.isoformat(), "context": context[:200]})
        self._prune(now)
        self._save()

    def reset(self):
        self.errors = []
        self._save()

    def manual_halt(self) -> bool:
        return os.path.exists(self.halt_file)

    def error_count(self, now=None) -> int:
        self._prune(now or _now())
        return len(self.errors)

    def blocks_entry(self, data_time: Optional[datetime] = None, now: Optional[datetime] = None) -> tuple[bool, str]:
        now = now or _now()
        if self.manual_halt():
            return True, f"manual HALT file present ({self.halt_file})"
        n = self.error_count(now)
        if n >= MAX_ERRORS:
            return True, f"{n} broker errors in last {ERROR_WINDOW_MIN} min"
        if data_time is not None:
            if data_time.tzinfo is None:
                data_time = data_time.replace(tzinfo=timezone.utc)
            age = (now - data_time).total_seconds()
            if age > MAX_DATA_AGE_SEC:
                return True, f"stale data: {age/60:.0f} min old"
        return False, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.breaker")
    ap.add_argument("cmd", choices=["status", "error", "reset", "halt", "resume"])
    ap.add_argument("--context", default="")
    a = ap.parse_args(argv)
    b = Breaker()
    if a.cmd == "error":
        b.record_error(a.context)
    elif a.cmd == "reset":
        b.reset()
    elif a.cmd == "halt":
        open(b.halt_file, "w").write(_now().isoformat())
    elif a.cmd == "resume" and b.manual_halt():
        os.remove(b.halt_file)
    blocked, why = b.blocks_entry()
    print(json.dumps({"blocked": blocked, "reason": why, "errors": b.error_count()}))
    return 2 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
