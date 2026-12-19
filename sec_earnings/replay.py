"""Join audited filing evidence to a dated stock universe for a historical decision."""

import csv
import json
from collections import defaultdict
from datetime import date, datetime
from hashlib import sha256

from .calendar import select
from .filings import ET


class ReleaseCalendar:
    def __init__(self, directory, links):
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("errors", 0):
            raise ValueError(
                "Incomplete ingestion. Resolve failed accessions before replay."
            )
        path = directory / "ledger.csv"
        if sha256(path.read_bytes()).hexdigest() != manifest["ledger_sha256"]:
            raise ValueError("Ledger checksum mismatch")
        self.first = date.fromisoformat(manifest["first"])
        self.last = date.fromisoformat(manifest["last"])
        self.intervals = defaultdict(list)
        for r in links:
            if r["cik"]:
                self.intervals[r["symbol"]].append(
                    (
                        date.fromisoformat(r["start"]),
                        date.fromisoformat(r["stop"]),
                        int(r["cik"]),
                    )
                )
        self.filings = defaultdict(list)
        with path.open() as f:
            for row in csv.DictReader(f):
                self.filings[int(row["cik"])].append(row)

    def decision(self, symbol, as_of: datetime, sessions):
        """sessions contains exchange dates through the formation close, inclusive."""
        if as_of.tzinfo is None:
            raise ValueError("Pass an explicit market close including timezone")
        day = as_of.astimezone(ET).date()
        if not self.first <= day <= self.last:
            raise ValueError("Outside filing archive coverage")
        active = [
            (start, cik)
            for start, stop, cik in self.intervals.get(symbol, [])
            if start <= day < stop
        ]
        if len(active) != 1:
            return "ambiguous_identity" if active else "unmapped", None
        start, cik = active[0]
        reason, row = select(self.filings.get(cik, ()), as_of, sessions)
        if reason == "eligible" and date.fromisoformat(row["day"]) < start:
            return "before_identity", row
        return reason, row
