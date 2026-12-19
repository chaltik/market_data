"""Build an auditable ledger from SEC submissions pages and immutable accession files."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from .archive import CACHE, url
from .evidence import classify
from .filings import ET, ITEM, PERIODIC, extract, inventory


def available(accepted, filed):
    # EDGAR can hold late filings overnight, even when already accepted.
    opens = datetime.fromisoformat(filed + "T06:00:00").replace(tzinfo=ET)
    return max(datetime.fromisoformat(accepted), opens).astimezone(UTC).isoformat()


def decide(row, cache, online):
    result = dict(
        row, url=url(row["cik"], row["accession"]), submission_time=row["accepted"]
    )
    result["available"] = available(row["accepted"], row["filed"])
    if row["form"] in PERIODIC:
        result.update(
            status="periodic" if row["report"] else "review", reason="periodic filing"
        )
        return result
    try:
        doc = extract(row, cache, online)
        result.update(accepted=doc["accepted"], sha256=doc["sha256"])
        result["available"] = available(doc["accepted"], row["filed"])
        if doc.get("cofiler"):
            result.update(status="review", reason="secondary filer")
            return result
        tagged = bool(ITEM.search(row["items"]))
        result.update(
            classify(doc["documents"], result["available"], row["form"], tagged=tagged)
        )
    except Exception as e:  # noqa: BLE001 - record the failing accession and reject the build.
        result.update(
            status="review",
            reason="ingestion failure",
            error=f"{type(e).__name__}: {str(e)[:200]}",
        )
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for x in rows for k in x))
        )
        writer.writeheader()
        writer.writerows(rows)


def build(rows, output, *, first, last, cache=CACHE, online=False):
    if output.exists():
        raise FileExistsError(f"Use a new output directory to preserve {output}")
    if not rows:
        raise ValueError("Empty inventory")
    ledger = [decide(row, cache, online) for row in rows]
    ledger.sort(key=lambda r: (r["accepted"], r["accession"]))
    counts = Counter(r["status"] for r in ledger)
    failures = sum("error" in r for r in ledger)
    manifest = {
        "first": first,
        "last": last,
        "edgartools": version("edgartools"),
        "counts": counts,
        "errors": failures,
        "issuers": len({r["cik"] for r in rows}),
        "filings": len(rows),
        "inventory_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest(),
        "code": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(__file__).parent.glob("*.py")
        },
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        tmp = Path(temp)
        write_csv(tmp / "ledger.csv", ledger)
        write_csv(tmp / "review.csv", [r for r in ledger if r["status"] == "review"])
        write_csv(
            tmp / "release_evidence.csv",
            [r for r in ledger if r["status"] == "release"],
        )
        manifest["ledger_sha256"] = hashlib.sha256(
            (tmp / "ledger.csv").read_bytes()
        ).hexdigest()
        (tmp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        tmp.rename(output)
    print(dict(counts), "ingestion errors", failures)
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--submissions", type=Path, action="append", required=True)
    p.add_argument(
        "--issuers",
        type=Path,
        required=True,
        help="CSV with cik field, one or more rows per issuer",
    )
    p.add_argument("--first", required=True)
    p.add_argument("--last", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument(
        "--online", action="store_true", help="Allow SEC requests on cache misses only"
    )
    a = p.parse_args()
    with a.issuers.open() as f:
        ciks = [row["cik"] for row in csv.DictReader(f)]
    rows = inventory(a.submissions, ciks, a.first, a.last)
    if build(rows, a.out, first=a.first, last=a.last, cache=a.cache, online=a.online):
        raise SystemExit("Incomplete accessions. See review.csv before use.")


if __name__ == "__main__":
    main()
