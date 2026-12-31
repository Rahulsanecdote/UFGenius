from datetime import datetime
from lib.halts import parse_feed, status
from lib.bars import ET

XML = """<?xml version="1.0"?><rss xmlns:ndaq="http://www.nasdaqtrader.com/"><channel>
<item><ndaq:HaltDate>10/21/2026</ndaq:HaltDate><ndaq:HaltTime>10:00:00</ndaq:HaltTime>
<ndaq:IssueSymbol>ABCD</ndaq:IssueSymbol><ndaq:ReasonCode>LUDP</ndaq:ReasonCode>
<ndaq:ResumptionDate>10/21/2026</ndaq:ResumptionDate><ndaq:ResumptionTradeTime>10:05:00</ndaq:ResumptionTradeTime></item>
<item><ndaq:HaltDate>10/21/2026</ndaq:HaltDate><ndaq:HaltTime>11:00:00</ndaq:HaltTime>
<ndaq:IssueSymbol>WXYZ</ndaq:IssueSymbol><ndaq:ReasonCode>T1</ndaq:ReasonCode>
<ndaq:ResumptionDate></ndaq:ResumptionDate><ndaq:ResumptionTradeTime></ndaq:ResumptionTradeTime></item>
</channel></rss>"""


def t(h, m):
    return datetime(2026, 10, 21, h, m, tzinfo=ET)


def test_parse():
    r = parse_feed(XML)
    assert {x.symbol for x in r} == {"ABCD", "WXYZ"}
    assert parse_feed("garbage") == []


def test_status_active_recent_clear():
    r = parse_feed(XML)
    assert status("WXYZ", r, t(12, 0))["halted"]
    s = status("ABCD", r, t(10, 10))
    assert s["recently_resumed"] and not s["safe_to_enter"]
    s = status("ABCD", r, t(11, 0))
    assert s["safe_to_enter"] and s["halts_today"] == 1
    assert status("ZZZZ", r, t(11, 0))["safe_to_enter"]
    assert not status("ZZZZ", [], t(11, 0), feed_ok=False)["safe_to_enter"]


def test_bom_and_millis():
    raw = ("\ufeff" + XML.replace("10:00:00</ndaq:HaltTime>", "10:00:00.910</ndaq:HaltTime>")).encode("utf-8")
    r = parse_feed(raw)
    a = [x for x in r if x.symbol == "ABCD"][0]
    assert a.halted_at is not None and a.halted_at.hour == 10
    assert len(parse_feed("\u00ef\u00bb\u00bf" + XML)) == 2   # mis-decoded BOM (requests .text)
