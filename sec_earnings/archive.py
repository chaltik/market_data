"""Accessions are immutable. Never cache block pages, partial responses or mismatched filings."""

import gzip
import os
import re
import threading
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

CACHE = Path("dev_cache/edgar_release_files")
_lock = threading.Lock()
_next_request = 0.0


def url(cik, accession):
    if not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", accession):
        raise ValueError(f"Invalid accession {accession}")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}.txt"


def validate(raw, accession):
    if accession.encode() not in raw[:320] or not raw.rstrip().endswith(
        b"</SEC-DOCUMENT>"
    ):
        raise ValueError(f"Invalid SEC response for {accession}")


def throttle(delay=0):
    global _next_request
    with _lock:
        _next_request = max(_next_request, time.monotonic() + delay)
        time.sleep(max(0, _next_request - time.monotonic()))
        _next_request = time.monotonic() + 0.14


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(gzip.compress(data, compresslevel=2, mtime=0))
            tmp.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load(cik, accession, *, online=False, cache=CACHE):
    link = url(cik, accession)
    path = cache / str(int(cik)) / (accession + ".txt.gz")
    if path.exists():
        with gzip.open(path) as source:
            data = source.read()
        validate(data, accession)
        return data
    if not online:
        raise FileNotFoundError(path)
    identity = os.environ.get("SEC_USER_AGENT")
    if not identity:
        raise ValueError("SEC_USER_AGENT is required for network access")
    for attempt in range(4):
        throttle()
        try:
            with requests.get(
                link, headers={"User-Agent": identity}, timeout=(8, 40)
            ) as response:
                if (
                    response.status_code in (403, 429, 500, 502, 503, 504)
                    and attempt < 3
                ):
                    if response.status_code == 504:
                        # EDGAR also serves complete submissions under the flat issuer path.
                        link = link.replace("/" + accession.replace("-", "") + "/", "/")
                    wait = response.headers.get("Retry-After", "")
                    throttle(max(5 * 2**attempt, int(wait) if wait.isdecimal() else 0))
                    continue
                response.raise_for_status()
                data = response.content
                validate(data, accession)
                store(path, data)
                return data
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
