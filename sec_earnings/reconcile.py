"""Apply evidence from an explicitly reviewed set of accessions to a new snapshot."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from .__main__ import write_csv
from .filings import ET


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply(rows, decisions):
    """Match one decision per source filing. Unchanged rows retain their original status."""
    keys = {(str(r["cik"]), r["accession"]): r for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate filing")
    out = []
    seen = set()
    for review in decisions:
        key = str(review["cik"]), review["accession"]
        if key not in keys or key in seen:
            raise ValueError(f"Unmatched or repeated review {key}")
        seen.add(key)
        original = keys[key]
        if (
            review["sha256"] != original.get("sha256", "")
            or review["filed"] != original["filed"]
            or review["form"] != original["form"]
            or not review["reason"].strip()
            or not review["url"].startswith("https://")
        ):
            raise ValueError(f"Evidence mismatch {key}")
        action = review["action"]
        day = review["day"]
        if action not in ("release", "other", "withheld", "issuer") or bool(day) != (
            action in ("release", "issuer")
        ):
            raise ValueError(f"Invalid action or date {key}")
        if day and date.fromisoformat(day) > date.fromisoformat(original["filed"]):
            raise ValueError(f"Future event {key}")
        if action == "issuer":
            # Independent IR source, tied to a real periodic report. Keep the periodic row intact.
            if (
                original["status"] != "periodic"
                or original["report"] != review["period"]
                or not original["report"] < day
            ):
                raise ValueError(f"Wrong periodic filing {key}")
            midnight = datetime.combine(
                date.fromisoformat(day) + timedelta(days=1), datetime.min.time(), ET
            )
            available = max(
                midnight, datetime.fromisoformat(original["available"])
            ).astimezone(UTC)
            out.append(
                {
                    "cik": key[0],
                    "accession": "IR-" + key[1],
                    "form": "IR",
                    "report": review["period"],
                    "day": day,
                    "status": "release",
                    "available": available.isoformat(),
                    "accepted": original["accepted"],
                    "filed": original["filed"],
                    "url": review["url"],
                    "reason": review["reason"],
                    "linked_accession": key[1],
                    "review_period": review["period"],
                    "prior_status": "external",
                }
            )
        else:
            if (
                not original.get("sha256")
                or original["url"] != review["url"]
                or original["status"] == "periodic"
            ):
                raise ValueError(f"Missing SEC document identity {key}")
            keys[key] = dict(
                original,
                prior_status=original["status"],
                prior_day=original.get("day", ""),
                prior_reason=original["reason"],
                status=action,
                day=day,
                reason=review["reason"],
                review_period=review["period"],
            )
    out.extend(keys.values())
    return sorted(out, key=lambda r: (r["available"], r["accession"]))


def reconcile(source, decisions, output):
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((source / "manifest.json").read_text())
    if meta["errors"] or digest(source / "ledger.csv") != meta["ledger_sha256"]:
        raise ValueError("Incomplete or modified source")
    with (source / "ledger.csv").open() as a, decisions.open() as b:
        rows = apply(list(csv.DictReader(a)), list(csv.DictReader(b)))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        write_csv(root / "ledger.csv", rows)
        for status, name in [
            ("review", "review"),
            ("release", "release_evidence"),
            ("withheld", "withheld"),
        ]:
            subset = [r for r in rows if r["status"] == status]
            if subset:
                write_csv(root / (name + ".csv"), subset)
            else:
                (root / (name + ".csv")).write_text("cik,accession,status,reason\n")
        meta.update(
            source_ledger_sha256=meta["ledger_sha256"],
            ledger_sha256=digest(root / "ledger.csv"),
            decisions_sha256=digest(decisions),
            reconcile_sha256=digest(Path(__file__)),
            counts=Counter(r["status"] for r in rows),
            records=len(rows),
        )
        (root / "manifest.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n"
        )
        root.rename(output)
    return meta["counts"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "decisions", "output"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(reconcile(a.source, a.decisions, a.output))
