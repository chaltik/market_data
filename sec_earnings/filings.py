"""Offline accession inventory from SEC submissions, plus full SGML extraction."""

import gzip
import json
import re
from contextlib import ExitStack
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from . import archive

ET = ZoneInfo("America/New_York")
ITEM = re.compile(r"(?:^|[,;\s])2\.02(?:$|[,;\s])")
PERIODIC = {"10-Q", "10-K", "20-F", "40-F"}


def fallback(items):
    # Some issuers index a genuine Item 2.02 as 2.01 or list only its exhibits.
    tags = set(re.findall(r"\d+\.\d+", items or ""))
    return not tags or tags == {"9.01"} or "2.01" in tags


def submission(roots, name):
    if not re.fullmatch(r"CIK\d{10}(?:-submissions-\d+)?\.json", name):
        raise ValueError(f"Bad SEC page name {name}")
    for root in roots:
        if isinstance(root, ZipFile):
            try:
                with root.open(name) as source:
                    return json.load(source)
            except KeyError:
                continue
        for suffix in (".gz", ""):
            path = Path(root) / (name + suffix)
            if path.exists():
                with (gzip.open if suffix else open)(path, "rt") as file:
                    return json.load(file)
    raise FileNotFoundError(f"Missing SEC submissions page {name}")


def inventory(roots, ciks, first, last):
    """Range is inclusive in local acceptance days. Missing pages are errors."""
    if date.fromisoformat(first) > date.fromisoformat(last):
        raise ValueError("Reversed date range")
    with ExitStack() as stack:
        sources = [
            stack.enter_context(ZipFile(root)) if Path(root).suffix == ".zip" else root
            for root in roots
        ]
        return _inventory(sources, ciks, first, last)


def _inventory(roots, ciks, first, last):
    found = {}
    for cik in sorted(set(map(int, ciks))):
        obj = submission(roots, f"CIK{cik:010}.json")
        if int(obj["cik"]) != cik:
            raise ValueError(f"Wrong CIK in submissions for {cik}")
        bundle = obj["filings"]
        pages = [
            a["name"]
            for a in bundle["files"]
            if a["filingTo"] >= first and a["filingFrom"] <= last
        ]
        for page in [bundle["recent"], *(submission(roots, name) for name in pages)]:
            keys = (
                "form",
                "items",
                "acceptanceDateTime",
                "accessionNumber",
                "reportDate",
                "filingDate",
            )
            for form, items, stamp, acc, report, filed in zip(
                *(page[k] for k in keys), strict=True
            ):
                if not (
                    form in PERIODIC
                    or form in {"6-K", "6-K/A"}
                    or (
                        form in {"8-K", "8-K/A"}
                        and (ITEM.search(items or "") or fallback(items))
                    )
                ):
                    continue
                dt = datetime.fromisoformat(stamp)
                if dt.tzinfo is None:
                    raise ValueError(f"Missing timestamp zone for {acc}")
                day = dt.astimezone(ET).date().isoformat()
                if not first <= day <= last:
                    continue
                date.fromisoformat(filed)
                record = {
                    "cik": cik,
                    "accession": acc,
                    "form": form,
                    "report": report or "",
                    "filed": filed,
                    "items": items or "",
                    "accepted": dt.astimezone(UTC).isoformat(),
                }
                if found.setdefault((cik, acc), record) != record:
                    raise ValueError(f"Conflicting snapshots for {acc}")
    return sorted(
        found.values(), key=lambda r: (r["accepted"], r["cik"], r["accession"])
    )


def documents(row, raw):
    """Use the filing's own acceptance clock. No online fallback inside the parser."""
    from edgar.sgml import FilingSGML
    from lxml import html

    filing = FilingSGML.from_text(raw.decode("utf-8", "replace"))
    if (
        filing.accession_number != row["accession"]
        or filing.form != row["form"]
        or int(row["cik"])
        not in {int(f.company_information.cik) for f in filing.header.filers}
    ):
        raise ValueError("Filing header identity mismatch")
    accepted = filing.header.acceptance_datetime
    if not accepted:
        raise ValueError("Missing acceptance time")
    if accepted.tzinfo is None:
        accepted = accepted.replace(tzinfo=ET)
    docs = []
    for item in filing.attachments:
        kind, name = item.document_type.upper(), item.document
        if kind != filing.form and not kind.startswith(("EX-99", "99.")):
            continue
        if not name or not name.lower().endswith((".htm", ".html", ".txt", ".xhtml")):
            continue
        src = filing.get_content(name)
        if not isinstance(src, str) or not src.strip():
            continue
        tree = html.fromstring(
            src.encode("utf-8"),
            parser=html.HTMLParser(encoding="utf-8", no_network=True),
        )
        for tag in tree.xpath(
            '//*[self::script or self::style or name()="ix:header" or name()="ix:hidden"]'
        ):
            tag.drop_tree()
        text = " ".join(" ".join(tree.itertext()).split())
        docs.append({"kind": kind, "name": name, "text": text})
    if not docs:
        raise ValueError("No readable filing or exhibit")
    return {
        "cofiler": int(filing.cik) != int(row["cik"]),
        "accepted": accepted.astimezone(UTC).isoformat(),
        "sha256": sha256(raw).hexdigest(),
        "documents": docs,
    }


def extract(row, cache=archive.CACHE, online=False):
    """Versioned document cache. Keep raw bytes so classification can be replayed."""
    raw = archive.load(row["cik"], row["accession"], online=online, cache=cache)
    path = cache / "documents-v1" / str(row["cik"]) / (row["accession"] + ".json.gz")
    if path.exists():
        with gzip.open(path, "rt") as file:
            data = json.load(file)
        if data["sha256"] != sha256(raw).hexdigest():
            raise ValueError("Filing checksum mismatch")
        if data["form"] != row["form"]:
            raise ValueError("Cached form mismatch")
        return data
    data = documents(row, raw)
    data["form"] = row["form"]
    archive.store(path, json.dumps(data, ensure_ascii=False).encode())
    return data
