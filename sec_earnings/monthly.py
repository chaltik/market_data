"""Publish dated SEC evidence, issuer links, SIC and FF49 for a monthly consumer."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import exchange_calendars as xc
import pandas as pd
import requests

from db_config import config
from export_accounting_ml_industries import RemoteZip

from . import archive
from .__main__ import decide
from .filings import ET, ITEM, inventory, submission

FF49 = "49_Industry_Portfolios_Daily_CSV.zip"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/" + FF49
TICKERS = "https://www.sec.gov/files/company_tickers.json"
INDUSTRIES = "industry_history.csv.gz"
UNIVERSES = {"ndx": 90, "sp500": 450, "r1000": 900}
OPEN = "2099-12-31"


def fetch(url):
    for i in range(4):
        archive.throttle()
        try:
            r = requests.get(
                url,
                headers={"User-Agent": os.environ["SEC_USER_AGENT"]},
                timeout=(10, 70),
            )
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:
            if i == 3 or (exc.response is not None and exc.response.status_code == 404):
                raise
            archive.throttle(2**i)


def refresh_pages(root, ciks, first, last):
    """Cache complete, identity-checked submissions by run date. A failed page stops publication."""

    def download(cik):
        def page(name):
            path = root / (name + ".gz")
            if not path.exists():
                body = fetch("https://data.sec.gov/submissions/" + name)
                obj = json.loads(body)
                if int(obj.get("cik", cik)) != cik:
                    raise ValueError(f"SEC issuer mismatch for {name}")
                archive.store(path, body)
            return submission([root], name)

        head = page(f"CIK{cik:010}.json")
        if int(head["cik"]) != cik:
            raise ValueError("Cached SEC issuer mismatch")
        for p in head["filings"]["files"]:
            if p["filingTo"] >= first and p["filingFrom"] <= last:
                page(p["name"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, sorted(ciks)))


def snapshots(conn, start, end):
    result = {}
    with conn.cursor() as cur:
        for u, minimum in UNIVERSES.items():
            cur.execute(
                """select s.as_of_date,s.symbol from market_indices.seed_snapshots s
                join market_indices.indices i using(index_id)
                where i.code=%s and s.as_of_date>%s and s.as_of_date<=%s order by 1,2""",
                (u.upper(), start, end),
            )
            data = {}
            for day, symbol in cur:
                data.setdefault(day.isoformat(), set()).add(symbol)
            if not data or min(map(len, data.values())) < minimum:
                raise ValueError(f"Missing or incomplete {u} membership after {start}")
            if (date.fromisoformat(end) - date.fromisoformat(max(data))).days > 10:
                raise ValueError(f"Stale {u} membership")
            result[u] = data
    return result


def write_links(seed, dest, history, tickers, changes):
    """Retain dated predecessor links. Never backfill a recycled ticker over its predecessor."""
    ciks = {}
    for u, observations in history.items():
        links = pd.read_csv(seed / f"{u}_links.csv")
        links.loc[links.stop == "2027-01-01", "stop"] = OPEN
        for change in changes:
            s = change["symbol"]
            prior = (
                (links.symbol == s)
                & (links.cik == int(change["old_cik"]))
                & (links.stop == OPEN)
            )
            if prior.any():
                links.loc[prior, "stop"] = change["effective"]
                links.loc[len(links)] = [
                    s,
                    int(change["new_cik"]),
                    change["effective"],
                    OPEN,
                ]
        current = links[links.stop == OPEN]
        if current.symbol.duplicated().any():
            raise ValueError("Ambiguous active issuer links")
        ids = dict(zip(current.symbol, current.cik))
        active = observations[max(observations)]
        for symbol in sorted(set.union(*observations.values())):
            if symbol not in ids:
                if symbol not in tickers:
                    if symbol in active:
                        raise ValueError(f"Unmapped new member {symbol}")
                    continue
                first = min(d for d, names in observations.items() if symbol in names)
                ids[symbol] = tickers[symbol]
                links.loc[len(links)] = [symbol, ids[symbol], first, OPEN]
            if (
                symbol in active
                and symbol in tickers
                and ids[symbol] != tickers[symbol]
            ):
                raise ValueError(
                    f"Review issuer change for {symbol}: {ids[symbol]} -> {tickers[symbol]}"
                )
        links.to_csv(dest / f"{u}_links.csv", index=False)
        ciks[u] = set(links.cik.astype(int))

    members = pd.read_csv(seed / "ndx.csv")
    members.loc[members.stop == "2027-01-01", "stop"] = OPEN
    for day, names in sorted(history["ndx"].items()):
        old = set(members.loc[members.stop == OPEN, "symbol"])
        members.loc[(members.stop == OPEN) & ~members.symbol.isin(names), "stop"] = day
        for s in sorted(names - old):
            members.loc[len(members)] = [s, day, OPEN]
    members.to_csv(dest / "ndx.csv", index=False)
    return ciks


def update_sic(seed, dest, cache, end):
    """Extend the dated SEC SUB history only with published quarterly archives."""
    prior = pd.read_csv(seed / INDUSTRIES, dtype=str, keep_default_na=False)
    start = pd.Timestamp(prior.accepted.max()).to_period("Q") + 1
    stop = pd.Timestamp(end).to_period("Q")
    tables = [prior]
    cache.mkdir(exist_ok=True, parents=True)
    with requests.Session() as session:
        session.headers["User-Agent"] = os.environ["SEC_USER_AGENT"]
        for q in pd.period_range(start=start, end=stop - 1, freq="Q"):
            name = f"{q.year}q{q.quarter}"
            path = cache / (name + ".tsv.gz")
            if not path.exists():
                url = f"https://www.sec.gov/files/dera/data/financial-statement-data-sets/{name}.zip"
                try:
                    with zipfile.ZipFile(RemoteZip(url, session)) as source:
                        archive.store(path, source.read("sub.txt"))
                except requests.HTTPError as exc:
                    if exc.response.status_code == 404 and q == stop - 1:
                        print(f"{name} SUB not yet published")
                        break
                    raise
            tables.append(
                pd.read_csv(
                    path,
                    sep="\t",
                    dtype=str,
                    keep_default_na=False,
                    usecols=prior.columns,
                )
            )
    history = pd.concat(tables, ignore_index=True).drop_duplicates()
    if history.adsh.duplicated().any() or history.accepted.max()[:10] > end:
        raise ValueError("Conflicting or future SEC SIC evidence")
    history.to_csv(
        dest / INDUSTRIES, index=False, compression={"method": "gzip", "mtime": 0}
    )
    shutil.copyfile(seed / "ranges.csv", dest / "ranges.csv")
    return history.accepted.max()


def calendar_files(seed, dest, items, ndx, after, cache):
    # The seed already includes accession-level adjudications. Never reinterpret
    # those dates or infer a date from market moves. Preserve ambiguous records
    # separately; only positive documentary evidence can contribute to CAR.
    broad = [
        r
        for r in items
        if r["report"]
        and (
            r["form"] in ("10-Q", "10-K")
            or (r["form"] == "8-K" and ITEM.search(r["items"]))
        )
    ]
    if not broad:
        raise ValueError("Empty periodic and Item 2.02 inventory")
    pd.DataFrame(broad).to_csv(dest / "raw.csv.gz", index=False)
    more = [
        r
        for r in items
        if r["cik"] in ndx
        and datetime.fromisoformat(r["accepted"]).astimezone(ET).date().isoformat()
        > after
    ]
    evidence = [decide(r, cache, True) for r in more]
    errors = [r["accession"] for r in evidence if r.get("error")]
    if errors:
        raise ValueError(f"Failed SEC evidence extraction: {errors[:10]}")
    extra = pd.DataFrame(evidence)
    ledger = pd.read_csv(seed / "ledger.csv")
    if len(extra):
        extra.to_csv(dest / "evidence.csv", index=False)
        extra[extra.status == "review"].to_csv(dest / "review.csv", index=False)
        ledger = pd.concat(
            [ledger, extra.reindex(columns=ledger.columns)], ignore_index=True
        )
    positive = ledger[ledger.status == "release"]
    if positive[["cik", "day", "available"]].isna().any().any():
        raise ValueError("Incomplete release evidence")
    ledger.to_csv(dest / "ledger.csv", index=False)
    return sum(r["status"] == "review" for r in evidence)


def industry_returns(dest):
    body = fetch(FRENCH)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        lines = z.read(z.namelist()[0]).decode("ascii").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(",Agric,"))
    stop = next(i for i in range(start + 1, len(lines)) if not lines[i][:8].isdigit())
    last = datetime.strptime(lines[stop - 1][:8], "%Y%m%d").date()
    if len(lines[start].split(",")) != 50 or stop - start < 506:
        raise ValueError("Invalid FF49 daily file")
    (dest / FF49).write_bytes(body)
    return str(last)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(seed, dest, day, db, cache):
    import psycopg2

    after = json.loads((seed / "manifest.json").read_text())["reviewed_through"]
    if day <= after:
        raise ValueError("Refresh must follow the audited starting inventory")
    with closing(
        psycopg2.connect(connect_timeout=10, **config(str(db.resolve())))
    ) as conn:
        conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
        history = snapshots(conn, after, day)
    ticker_file = dest / "tickers.json"
    ticker_file.write_bytes(fetch(TICKERS))
    tickers = {
        r["ticker"].replace("-", "."): r["cik_str"]
        for r in json.loads(ticker_file.read_bytes()).values()
    }
    with Path(__file__).with_name("issuer_changes.csv").open() as f:
        changes = list(csv.DictReader(f))
    ciks = write_links(seed, dest, history, tickers, changes)
    first = (date.fromisoformat(day) - timedelta(days=480)).isoformat()
    universe = set.union(*ciks.values())
    pages = cache / "submissions" / day
    refresh_pages(pages, universe, first, day)
    items = inventory([pages], universe, first, day)
    if (
        not items
        or (
            date.fromisoformat(day) - date.fromisoformat(max(r["filed"] for r in items))
        ).days
        > 7
    ):
        raise ValueError("Stale SEC submission inventory")
    reviews = calendar_files(seed, dest, items, ciks["ndx"], after, cache / "documents")
    sic = update_sic(seed, dest, cache / "quarters", day)
    ff = industry_returns(dest)
    meta = {
        "as_of": day,
        "issuers": len(universe),
        "filings": len(items),
        "ff49_through": ff,
        "last_sic": sic,
        "withheld_for_review": reviews,
        "inventory_after": after,
        "latest_membership": {u: max(obs) for u, obs in history.items()},
        "sha256": {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()},
    }
    print(json.dumps({k: v for k, v in meta.items() if k != "sha256"}), flush=True)
    return meta


def due(now):
    """Collect after the final US filing evening. The next open is a hard data boundary."""
    local = now.tz_convert(ET).tz_localize(None).normalize()
    grid = xc.get_calendar(
        "XNYS", start=local - pd.Timedelta(days=75), end=local + pd.Timedelta(days=45)
    ).schedule
    closes = grid.index[
        (grid.index.month != grid.index.to_series().shift(-1).dt.month.to_numpy())
        & (grid.index <= local)
    ]
    for day in reversed(closes):
        if now >= day.tz_localize(ET) + pd.Timedelta(hours=22, minutes=15):
            next_open = grid.open.iloc[grid.index.get_loc(day) + 1]
            return day.date().isoformat(), next_open - pd.Timedelta(minutes=15)
    raise ValueError("No completed month")


def validate_packet(path, day):
    packet = pd.read_csv(path)
    if (
        set(packet.universe) != set(UNIVERSES)
        or packet.isna().any().any()
        or not packet.formation.eq(day).all()
        or packet.duplicated(["universe", "symbol", "start"]).any()
        or (packet.known > day).any()
        or (packet.end > day).any()
        or not packet.x.map(math.isfinite).all()
    ):
        raise ValueError("Invalid monthly adjustment packet")
    return packet.groupby("universe").symbol.nunique().to_dict()


def publish(args, day, deadline, now=lambda: pd.Timestamp.now(tz="UTC")):
    filename = day + ".csv.gz"
    target = args.output / filename
    bundle = args.work / "published" / day
    if target.exists():
        if (
            not bundle.is_dir()
            or digest(target)
            != json.loads((bundle / "manifest.json").read_text())["packet_sha256"]
        ):
            raise ValueError("Published file differs from its audit record")
        return "already published"
    if now() >= deadline:
        raise ValueError(f"{day} publication missed its decision deadline")
    if not bundle.exists():
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bundle.parent) as tmp:
            stage = Path(tmp)
            meta = collect(args.seed, stage, day, args.database, args.work / "cache")
            # This is an automated source review. Ambiguous releases never
            # enter the signal. The consumer checks precise FF49 window coverage.
            meta.update(
                reviewed_through=day,
                review_method="automated",
                consumer=str(args.consumer),
            )
            (stage / "manifest.json").write_text(json.dumps(meta, indent=2))
            subprocess.run(
                [
                    str(args.python),
                    "-m",
                    "scripts.build_momentum_earnings",
                    day,
                    str(stage),
                    "--output-dir",
                    str(stage),
                ],
                cwd=args.consumer,
                check=True,
            )
            counts = validate_packet(stage / filename, day)
            # Guard against a truncated source inventory, independently of
            # portfolio scores. The seed predates the first live decision.
            baseline = json.loads((args.seed / "manifest.json").read_text())["symbols"]
            if any(counts[u] < baseline[u] / 2 for u in UNIVERSES):
                raise ValueError(f"Partial earnings coverage: {counts}")
            meta.update(
                symbols=counts,
                packet_sha256=digest(stage / filename),
                built_at=now().isoformat(),
            )
            (stage / "manifest.json").write_text(json.dumps(meta, indent=2))
            stage.rename(bundle)
    if now() >= deadline:
        raise ValueError("Decision cutoff passed during build")
    args.output.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.output) as tmp:
        shutil.copyfile(bundle / filename, tmp.name)
        if (
            digest(Path(tmp.name))
            != json.loads((bundle / "manifest.json").read_text())["packet_sha256"]
        ):
            raise ValueError("Publication checksum mismatch")
        os.link(tmp.name, target)
    return "published"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("seed", "work", "database", "python", "consumer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--preview",
        help="Fetch evidence through this ISO date, no review stamp or publication",
    )
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        now = pd.Timestamp.now(tz="UTC")
        day, deadline = due(now)
        if args.preview:
            day = date.fromisoformat(args.preview).isoformat()
            if day >= str(now.tz_convert(ET).date()):
                raise ValueError("Preview requires a completed day")
            dest = Path(tempfile.mkdtemp(prefix="preview-" + day + "-", dir=args.work))
            meta = collect(args.seed, dest, day, args.database, args.work / "cache")
            (dest / "preview.json").write_text(json.dumps(meta, indent=2))
            print(dest)
            return
        if (
            day
            <= json.loads((args.seed / "manifest.json").read_text())["reviewed_through"]
        ):
            print(f"{day} covered by seed")
            return
        status = {"formation": day, "checked": now.isoformat()}
        try:
            status["result"] = publish(args, day, deadline)
        except Exception as exc:
            status.update(result="failed", reason=str(exc))
            raise
        finally:
            path = args.work / "status.tmp"
            path.write_text(json.dumps(status, indent=2))
            path.replace(args.work / "status.json")
            print(json.dumps(status))


if __name__ == "__main__":
    main()
