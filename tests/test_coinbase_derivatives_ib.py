from collect_coinbase_derivatives_ib import (
    Session,
    interval_end_ms,
    merge_closed_bar,
    next_expected_start_ms,
    read_jsonl,
    trailing_contiguous_count,
    verify_intervals,
)


def test_session_edge_uses_short_interval_not_synthetic_five_minutes():
    sessions = [Session(61_000, 600_000)]  # 00:01:01 .. 00:10:00
    assert interval_end_ms(61_000, sessions) == 300_000
    assert next_expected_start_ms(61_000, sessions) == 300_000


def test_session_break_is_expected_not_a_gap():
    sessions = [Session(0, 10 * 60_000), Session(20 * 60_000, 30 * 60_000)]
    starts = [0, 5 * 60_000, 20 * 60_000, 25 * 60_000]
    assert verify_intervals(starts, sessions) == []


def test_true_missing_interval_is_reported():
    sessions = [Session(0, 20 * 60_000)]
    assert verify_intervals([0, 10 * 60_000, 15 * 60_000], sessions) == [{
        "previous_start_ms": 0, "expected_start_ms": 5 * 60_000,
        "actual_start_ms": 10 * 60_000,
    }]
    assert trailing_contiguous_count([0, 10 * 60_000, 15 * 60_000], sessions) == 2


def test_old_bars_outside_rolling_calendar_do_not_abort_coverage():
    sessions = [Session(600_000, 1_800_000)]
    starts = [0, 300_000, 600_000, 900_000, 1_500_000]
    assert verify_intervals(starts, sessions) == [{
        'previous_start_ms': 900_000, 'expected_start_ms': 1_200_000,
        'actual_start_ms': 1_500_000,
    }]
    assert trailing_contiguous_count(starts, sessions) == 1
    assert trailing_contiguous_count([0, 300_000, 600_000, 900_000], sessions) == 2


def test_closed_bar_merge_is_idempotent_and_stream_wins(tmp_path):
    path = tmp_path / "bars.jsonl"
    historical = {"interval_start_ms": 1, "source": "ibkr_historical_bid_ask", "close": 1.0}
    streamed = {"interval_start_ms": 1, "source": "ibkr_polled_closed_bid_ask", "close": 2.0}
    merge_closed_bar(path, historical)
    merge_closed_bar(path, historical)
    merge_closed_bar(path, streamed)
    assert read_jsonl(path) == {1: streamed}


def test_live_maintenance_yields_to_ib_event_loop_for_quotes(tmp_path):
    import json
    from types import SimpleNamespace

    from collect_coinbase_derivatives_ib import Collector

    collector = Collector(tmp_path, 1, "10 D", "2 D", "localhost", 4002, 999)
    collector.reconcile_latest_closed_bars = lambda *_: None

    class FakeIB:
        calls = 0

        def isConnected(self):
            return True

        def sleep(self, seconds):
            self.calls += 1
            collector.quote_handler("BTC", SimpleNamespace(
                bid=100.0, ask=101.0, bidSize=1, askSize=2, last=100.5,
                marketDataType=1))
            collector.stop.set()

    ib = FakeIB()
    collector.maintain_live(ib, {}, [])
    files = list((tmp_path / "quotes" / "BTC").glob("*.jsonl"))
    assert ib.calls == 1
    assert len(files) == 1
    quote = json.loads(files[0].read_text())
    assert (quote["bid"], quote["ask"], quote["market_data_type"]) == (100.0, 101.0, 1)


def test_bar_reconciliation_error_does_not_stop_quote_callbacks(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import collect_coinbase_derivatives_ib as module

    collector = module.Collector(tmp_path, 1, '10 D', '2 D', 'localhost', 4002, 999)
    monkeypatch.setattr(module.time, 'time', lambda: 305.0)
    def fail(*_):
        raise ValueError('historical bars unavailable')
    collector.reconcile_latest_closed_bars = fail

    class FakeIB:
        calls = 0
        def isConnected(self):
            return True
        def sleep(self, _seconds):
            self.calls += 1
            if self.calls == 2:
                collector.quote_handler('BTC', SimpleNamespace(
                    bid=100, ask=101, bidSize=1, askSize=1, last=100,
                    marketDataType=1))
                collector.stop.set()

    collector.maintain_live(FakeIB(), {}, [])
    assert 'historical bars unavailable' in collector.status['last_bar_reconciliation_error']
    assert list((tmp_path / 'quotes' / 'BTC').glob('*.jsonl'))
