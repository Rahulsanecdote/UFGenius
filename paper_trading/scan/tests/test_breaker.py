from datetime import datetime, timedelta, timezone
from lib.breaker import Breaker


def test_breaker(tmp_path):
    b = Breaker(str(tmp_path / "s.json"), str(tmp_path / "HALT"))
    now = datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc)
    assert b.blocks_entry(now=now) == (False, "ok")
    for _ in range(3):
        b.record_error("rejected", now=now)
    assert b.blocks_entry(now=now)[0]
    assert not Breaker(str(tmp_path / "s.json"), str(tmp_path / "HALT")).blocks_entry(now=now + timedelta(minutes=31))[0]
    (tmp_path / "HALT").write_text("x")
    assert "HALT" in b.blocks_entry(now=now + timedelta(hours=2))[1]


def test_stale_data(tmp_path):
    b = Breaker(str(tmp_path / "s.json"), str(tmp_path / "HALT"))
    now = datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc)
    assert b.blocks_entry(now - timedelta(minutes=11), now)[0]
    assert not b.blocks_entry(now - timedelta(minutes=2), now)[0]
