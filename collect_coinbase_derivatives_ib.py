#!/usr/bin/env python3
"""Public Coinbase Derivatives market data from a read-only IBKR Gateway.

The process subscribes only to public market data for the five Coinbase
Derivatives perpetual-style futures.  It never requests account, position,
execution, PnL, or order data.  It preserves the venue's US/Eastern session
metadata, including the Friday maintenance pause, rather than assuming a
Binance-style 24/7 UTC grid.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
from typing import Any, Iterable

import pandas as pd


BAR_MS = 300_000
CONTRACTS = {
    "BTC": {"local_symbol": "BIPZ89", "con_id": 805366677, "multiplier": 0.01},
    "ETH": {"local_symbol": "ETPZ89", "con_id": 805366682, "multiplier": 0.10},
    "SOL": {"local_symbol": "SLPZ89", "con_id": 897521563, "multiplier": 5.0},
    "XRP": {"local_symbol": "XPPZ89", "con_id": 897060131, "multiplier": 500.0},
    "LINK": {"local_symbol": "LNPZ89", "con_id": 897526106, "multiplier": 50.0},
}


def epoch_ms(value: Any, timezone_name: str = "UTC") -> int:
    """Convert IB's datetime/string timestamp to UTC milliseconds."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(timezone_name)
    return int(stamp.tz_convert("UTC").timestamp() * 1000)


@dataclass(frozen=True)
class Session:
    start_ms: int
    end_ms: int


def sessions_from_ib(sessions: Iterable[Any], timezone_name: str) -> list[Session]:
    out = [Session(epoch_ms(item.startDateTime, timezone_name),
                   epoch_ms(item.endDateTime, timezone_name)) for item in sessions]
    return sorted(out, key=lambda item: item.start_ms)


def session_for(start_ms: int, sessions: Iterable[Session]) -> Session | None:
    return next((item for item in sessions if item.start_ms <= start_ms < item.end_ms), None)


def interval_end_ms(start_ms: int, sessions: Iterable[Session]) -> int:
    """IB can begin a session at :01; its first 5m bar is then a short bar."""
    session = session_for(start_ms, sessions)
    if session is None:
        raise ValueError(f"bar {start_ms} falls outside the published IB session calendar")
    next_boundary = ((start_ms // BAR_MS) + 1) * BAR_MS
    return min(next_boundary, session.end_ms)


def next_expected_start_ms(start_ms: int, sessions: list[Session]) -> int | None:
    end_ms = interval_end_ms(start_ms, sessions)
    active = session_for(start_ms, sessions)
    assert active is not None
    if end_ms < active.end_ms:
        return end_ms
    later = [item.start_ms for item in sessions if item.start_ms >= active.end_ms]
    return min(later) if later else None


def verify_intervals(starts: list[int], sessions: list[Session]) -> list[dict[str, int]]:
    """Return explicit missing/invalid transitions; never manufacture a bar."""
    starts = [start for start in starts if session_for(start, sessions) is not None]
    problems: list[dict[str, int]] = []
    for previous, current in zip(starts, starts[1:]):
        expected = next_expected_start_ms(previous, sessions)
        if expected is not None and current != expected:
            problems.append({"previous_start_ms": previous, "expected_start_ms": expected,
                             "actual_start_ms": current})
    return problems


def trailing_contiguous_count(starts: list[int], sessions: list[Session]) -> int:
    """Number of current-end intervals usable without crossing a data gap."""
    if not starts or session_for(starts[-1], sessions) is None:
        return 0
    count = 1
    for previous, current in zip(reversed(starts[:-1]), reversed(starts[1:])):
        if session_for(previous, sessions) is None:
            break
        if next_expected_start_ms(previous, sessions) != current:
            break
        count += 1
    return count


def utc_day(start_ms: int) -> str:
    return datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).date().isoformat()


def read_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {int((row := json.loads(line))["interval_start_ms"]): row
                for line in handle if line.strip()}


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    temporary.replace(path)


def source_rank(row: dict[str, Any]) -> int:
    return {"ibkr_historical_bid_ask": 1, "ibkr_reconciled_bid_ask": 2,
            "ibkr_polled_closed_bid_ask": 3}.get(str(row.get("source")), 0)


def merge_closed_bars(path: Path, additions: Iterable[dict[str, Any]]) -> None:
    """One interval key per date; a confirmed stream bar beats history."""
    rows = read_jsonl(path)
    for row in additions:
        key = int(row["interval_start_ms"])
        if key not in rows or source_rank(row) >= source_rank(rows[key]):
            rows[key] = row
    write_jsonl_atomic(path, (rows[key] for key in sorted(rows)))


def merge_closed_bar(path: Path, row: dict[str, Any]) -> None:
    merge_closed_bars(path, [row])


class Collector:
    def __init__(self, output: Path, quote_interval_seconds: float, bootstrap_duration: str,
                 reconcile_duration: str, host: str, port: int, client_id: int) -> None:
        self.output, self.quote_interval_ms = output, int(quote_interval_seconds * 1000)
        self.bootstrap_duration, self.reconcile_duration = bootstrap_duration, reconcile_duration
        self.host, self.port, self.client_id = host, port, client_id
        self.stop, self.lock = Event(), Lock()
        self.sessions: list[Session] = []
        self.last_quote_write: dict[str, int] = {}
        self.status: dict[str, Any] = {"contracts": CONTRACTS, "state": "starting"}

    def status_path(self) -> Path:
        return self.output / "status.json"

    def save_status(self) -> None:
        with self.lock:
            self.status["updated_at_ms"] = int(time.time() * 1000)
            temporary = self.status_path().with_suffix(".tmp")
            temporary.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(self.status, indent=2, sort_keys=True) + "\n")
            temporary.replace(self.status_path())

    def save_sessions(self, ib, contract) -> None:
        schedule = ib.reqHistoricalSchedule(contract, 14, "", False)
        self.sessions = sessions_from_ib(schedule.sessions, schedule.timeZone)
        payload = {"timezone": schedule.timeZone,
                   "retrieved_at_ms": int(time.time() * 1000),
                   "sessions": [{"start_ms": item.start_ms, "end_ms": item.end_ms}
                                for item in self.sessions]}
        path = self.output / "session_calendar.json"
        temporary = path.with_suffix(".tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)

    def bar_row(self, name: str, bar: Any, source: str, received_ms: int) -> dict[str, Any] | None:
        start_ms = epoch_ms(bar.date)
        try:
            end_ms = interval_end_ms(start_ms, self.sessions)
        except ValueError:
            # Do not write data whose venue session context is unknown.
            return None
        return {"symbol": name, "local_symbol": CONTRACTS[name]["local_symbol"],
                "con_id": CONTRACTS[name]["con_id"], "interval_start_ms": start_ms,
                "interval_end_ms": end_ms, "received_ms": received_ms,
                "open": float(bar.open), "high": float(bar.high), "low": float(bar.low),
                "close": float(bar.close), "volume": float(bar.volume), "price_basis": "BID_ASK",
                "bar_count": int(getattr(bar, "barCount", 0) or 0),
                "source": source, "partial_session_interval": end_ms - start_ms != BAR_MS}

    def write_bar(self, row: dict[str, Any]) -> None:
        path = self.output / "closed_bars" / row["symbol"] / f"{utc_day(row['interval_start_ms'])}.jsonl"
        merge_closed_bar(path, row)
        with self.lock:
            self.status.setdefault("last_closed_bar_received_ms", {})[row["symbol"]] = row["received_ms"]
        self.save_status()

    def bootstrap(self, ib, qualified: dict[str, Any], source: str, duration: str) -> None:
        now_ms = int(time.time() * 1000)
        coverage: dict[str, Any] = {}
        for name, contract in qualified.items():
            # CDE TRADES bars omit quiet but tradable intervals.  BID_ASK is
            # IB's own quote-derived bar type and remains continuous; it is
            # labelled as such rather than being passed off as a trade close.
            bars = ib.reqHistoricalData(contract, "", duration, "5 mins", "BID_ASK", False, 2, False, [])
            # The final bar is in-progress when endDateTime is blank.
            rows = [self.bar_row(name, bar, source, now_ms) for bar in bars[:-1]]
            rows = [row for row in rows if row is not None]
            by_path: dict[Path, list[dict[str, Any]]] = {}
            for row in rows:
                path = self.output / "closed_bars" / name / f"{utc_day(row['interval_start_ms'])}.jsonl"
                by_path.setdefault(path, []).append(row)
            for path, day_rows in by_path.items():
                merge_closed_bars(path, day_rows)
            persisted = {}
            for path in (self.output / "closed_bars" / name).glob("*.jsonl"):
                persisted.update(read_jsonl(path))
            all_rows = [persisted[key] for key in sorted(persisted)]
            starts = [row["interval_start_ms"] for row in all_rows]
            usable = sum(not row["partial_session_interval"] for row in all_rows)
            trailing_usable = trailing_contiguous_count(starts, self.sessions)
            coverage[name] = {"bars_returned": len(rows), "persisted_bars": len(all_rows), "usable_bars": usable,
                              "trailing_contiguous_bars": trailing_usable,
                              "bars_outside_session_calendar": sum(session_for(start, self.sessions) is None for start in starts),
                              "first_interval_start_ms": starts[0] if starts else None,
                              "last_interval_start_ms": starts[-1] if starts else None,
                              "interval_problems": verify_intervals(starts, self.sessions)}
        with self.lock:
            self.status["coverage"] = coverage
        self.save_status()

    def quote_handler(self, name: str, ticker: Any) -> None:
        received_ms = int(time.time() * 1000)
        bid, ask = getattr(ticker, "bid", None), getattr(ticker, "ask", None)
        if bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
            return
        with self.lock:
            if received_ms - self.last_quote_write.get(name, 0) < self.quote_interval_ms:
                return
            self.last_quote_write[name] = received_ms
        row = {"symbol": name, "local_symbol": CONTRACTS[name]["local_symbol"],
               "con_id": CONTRACTS[name]["con_id"], "received_ms": received_ms,
               "bid": float(bid), "bid_size": float(getattr(ticker, "bidSize", 0) or 0),
               "ask": float(ask), "ask_size": float(getattr(ticker, "askSize", 0) or 0),
               "last": float(getattr(ticker, "last", 0) or 0),
               "market_data_type": int(getattr(ticker, "marketDataType", 0) or 0)}
        path = self.output / "quotes" / name / f"{utc_day(received_ms)}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        with self.lock:
            self.status.setdefault("last_quote_received_ms", {})[name] = received_ms
        self.save_status()

    def subscribe_quotes(self, ib, qualified: dict[str, Any]) -> list[Any]:
        subscriptions = []
        ib.reqMarketDataType(3)  # live where entitled, delayed otherwise; status records which.
        for name, contract in qualified.items():
            ticker = ib.reqMktData(contract, "", False, False)
            ticker.updateEvent += lambda item, n=name: self.quote_handler(n, item)
            subscriptions.append((contract, ticker))
        return subscriptions

    def reconcile_latest_closed_bars(self, ib, qualified: dict[str, Any]) -> None:
        """Fetch the latest completed venue-provided BBO bar for every contract.

        IBKR rejects BID_ASK with keepUpToDate=True.  A five-minute paced
        historical request is therefore the supported path for finalized
        quote-derived bars.  The row is de-duplicated by interval start.
        """
        received_ms = int(time.time() * 1000)
        for name, contract in qualified.items():
            bars = ib.reqHistoricalData(contract, "", "1 D", "5 mins", "BID_ASK", False, 2, False, [])
            if len(bars) < 2:
                continue
            row = self.bar_row(name, bars[-2], "ibkr_polled_closed_bid_ask", received_ms)
            if row is not None:
                self.write_bar(row)

    def maintain_live(self, ib, qualified: dict[str, Any], errors: list[dict[str, Any]]) -> None:
        """Yield to ib_async so market-data callbacks keep flowing.

        ``threading.Event.wait`` blocks the asyncio loop used by ib_async and
        leaves BBO callbacks stale while this process is otherwise healthy.
        ``ib.sleep`` pumps that loop while retaining a one-second cadence.
        """
        last_reconcile_bucket: int | None = None
        while ib.isConnected() and not self.stop.is_set():
            ib.sleep(1)
            if self.stop.is_set():
                break
            now_ms = int(time.time() * 1000)
            bucket = now_ms // BAR_MS
            # A small delay after the boundary lets IB make the preceding
            # historical candle final. This is 5 requests per 5 minutes.
            if now_ms % BAR_MS >= 5_000 and bucket != last_reconcile_bucket:
                try:
                    self.reconcile_latest_closed_bars(ib, qualified)
                except Exception as error:
                    with self.lock:
                        self.status['last_bar_reconciliation_error'] = repr(error)
                    self.save_status()
                last_reconcile_bucket = bucket
            if errors:
                with self.lock:
                    self.status["last_errors"] = errors[-20:]
                self.save_status()
                errors.clear()

    def run_once(self) -> None:
        from ib_async import IB, Future
        ib = IB()
        ib.RequestTimeout = 90
        ib.TimezoneTWS = "UTC"
        errors: list[dict[str, Any]] = []
        ib.errorEvent += lambda req, code, message, *_: errors.append({"req_id": req, "code": code, "message": message}) if code not in {2104, 2106, 2107, 2108, 2158, 2119} else None
        try:
            ib.connect(self.host, self.port, clientId=self.client_id, timeout=20, readonly=True)
            qualified = {}
            for name, spec in CONTRACTS.items():
                contracts = ib.qualifyContracts(Future(conId=spec["con_id"], exchange="COINDERIV", currency="USD"))
                if len(contracts) != 1:
                    raise RuntimeError(f"{name}: IBKR did not uniquely qualify conId {spec['con_id']}")
                qualified[name] = contracts[0]
            # Live quotes must continue even when historical coverage or the
            # session calendar cannot be refreshed.
            subscriptions = self.subscribe_quotes(ib, qualified)
            try:
                self.save_sessions(ib, qualified["BTC"])
            except Exception as error:
                with self.lock:
                    self.status['last_session_calendar_error'] = repr(error)
                self.save_status()
            has_history = any(any((self.output / "closed_bars" / name).glob("*.jsonl"))
                              for name in CONTRACTS)
            duration = self.reconcile_duration if has_history else self.bootstrap_duration
            source = "ibkr_reconciled_bid_ask" if has_history else "ibkr_historical_bid_ask"
            try:
                self.bootstrap(ib, qualified, source, duration)
            except Exception as error:
                with self.lock:
                    self.status['last_bootstrap_error'] = repr(error)
                self.save_status()
            self.status.update({"state": "live", "connected_at_ms": int(time.time() * 1000), "last_errors": errors})
            self.save_status()
            self.maintain_live(ib, qualified, errors)
            for contract, _ in subscriptions:
                ib.cancelMktData(contract)
        finally:
            if ib.isConnected():
                ib.disconnect()

    def run(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        while not self.stop.is_set():
            try:
                self.run_once()
            except Exception as error:
                with self.lock:
                    self.status.update({"state": "reconnecting", "last_exception": repr(error)})
                self.save_status()
            if not self.stop.is_set():
                self.stop.wait(5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("minute_data/coinbase_derivatives_ib"))
    parser.add_argument("--host", default=os.environ.get("IBKR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("IBKR_PORT", "4002")))
    parser.add_argument("--client-id", type=int, default=961)
    parser.add_argument("--quote-interval-seconds", type=float, default=1.0)
    parser.add_argument("--bootstrap-duration", default="10 D")
    parser.add_argument("--reconcile-duration", default="2 D")
    args = parser.parse_args()
    if args.port in (4001, 7496):
        raise SystemExit("Refusing conventional live IBKR ports; use a paper gateway")
    if args.quote_interval_seconds <= 0:
        raise SystemExit("--quote-interval-seconds must be positive")
    collector = Collector(args.output_dir, args.quote_interval_seconds, args.bootstrap_duration,
                          args.reconcile_duration, args.host, args.port, args.client_id)
    signal.signal(signal.SIGINT, lambda *_: collector.stop.set())
    signal.signal(signal.SIGTERM, lambda *_: collector.stop.set())
    collector.run()


if __name__ == "__main__":
    main()
