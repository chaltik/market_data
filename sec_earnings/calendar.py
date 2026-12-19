"""Point-in-time state machine for one CIK. Never forward-fill through a newer unresolved report."""

import itertools
from bisect import bisect_left
from datetime import date, datetime, timedelta

from .filings import ET


def select(records, as_of, sessions, max_age=180):
    """Pass records for ONE issuer, an aware timestamp, and sorted exchange dates through today's close.

    Returns (reason, record). Only 'eligible' permits a score. Sessions must include
    the last four closes around any eligible announcement. No future rows are used.
    """
    if (
        as_of.tzinfo is None
        or not sessions
        or sessions[-1] != as_of.astimezone(ET).date()
    ):
        raise ValueError(
            "Need an aware decision time and exchange calendar through the decision"
        )
    if any(x >= y for x, y in itertools.pairwise(sessions)):
        raise ValueError("Sessions must be strictly increasing")
    known = []
    for row in records:
        stamp = datetime.fromisoformat(row.get("available", row["accepted"]))
        if stamp.tzinfo is None:
            raise ValueError("Naive acceptance timestamp")
        if stamp <= as_of:
            known.append((stamp, row))
    if len({int(x["cik"]) for _, x in known}) > 1:
        raise ValueError("Ambiguous issuer")
    events = [
        (date.fromisoformat(x["day"]), t, x)
        for t, x in known
        if x["status"] == "release"
    ]
    if not events:
        return (
            "unresolved"
            if any(x["status"] in {"review", "withheld"} for _, x in known)
            else "no_release"
        ), None
    day, stamp, row = max(events, key=lambda v: (v[0], -v[1].timestamp()))
    for t, x in known:
        if (
            x["status"] == "periodic"
            and x.get("report")
            and date.fromisoformat(x["report"]) >= day
        ):
            return "newer_period", x
        if x["status"] in {"review", "withheld"} and t >= stamp:
            return ("withheld" if x["status"] == "withheld" else "unresolved"), x
    idx = bisect_left(sessions, day)
    if idx < 2:
        return "missing_history", row
    if idx + 1 >= len(sessions) - 1:
        return "defer", row
    if sessions[-1] - sessions[idx + 1] > timedelta(days=max_age):
        return "expired", row
    return "eligible", row
