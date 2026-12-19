"""Offline checks of filing identity, release evidence, and as-of state."""

import json
from datetime import date, datetime, timedelta

import pytest

from sec_earnings.archive import load, store
from sec_earnings.calendar import select
from sec_earnings.evidence import classify
from sec_earnings.filings import inventory
from sec_earnings.replay import ReleaseCalendar

STAMP = "2025-11-05T21:02:20+00:00"
ACC = "0001973239-25-000042"
ARM = "Second Quarter Results for fiscal year 2026. Cambridge, England, Nov. 5, 2025. Arm reports results for its second quarter ended September 30, 2025."
DAYS = [date(2025, 11, i) for i in [3, 4, 5, 6, 7, 10]]
END = datetime.fromisoformat("2025-11-10T21:00:00+00:00")


def doc(text, kind="EX-99.1"):
    return {"text": text, "name": "ex.htm", "kind": kind}


@pytest.mark.parametrize(
    "spelling", ["Nov. 5, 2025", "5 November 2025", "November 5 , 2025", "Nov 05 2025"]
)
def test_fiscal_quarter_and_dateline(spelling):
    d = classify([doc(ARM.replace("Nov. 5, 2025", spelling))], STAMP, "6-K")
    assert d["status"] == "release" and d["day"] == "2025-11-05"


@pytest.mark.parametrize(
    "headline",
    [
        "Preliminary revenue for the fourth quarter",
        "Company will announce third quarter financial results",
        "Company announces production and delivery totals for the quarter",
        "Company reports results of the voting at its annual general meeting in Q4",
        "First quarter of 2026. Approval is based on results from a clinical trial",
        "Company announced a narrower guidance range. Net revenue is expected to rise this quarter",
        "Company announced the results of a Phase II trial in the third quarter",
    ],
)
def test_noise(headline):
    assert (
        classify([doc("November 5, 2025. " + headline)], STAMP, "6-K")["status"]
        != "release"
    )


def test_filing_date_is_not_the_event_date():
    x = classify(
        [
            doc(
                "Item 2.02 On November 3, 2025, Example issued a press release announcing financial results for its third quarter.",
                "8-K",
            )
        ],
        STAMP,
        "8-K",
    )
    assert x["day"] == "2025-11-03"
    assert (
        classify([doc(ARM), doc(ARM.replace("Nov. 5", "Nov. 4"))], STAMP, "6-K")[
            "status"
        ]
        == "review"
    )
    assert classify([doc(ARM)], STAMP, "6-K/A")["status"] == "review"
    assert (
        classify([doc("Item 2.02 Results of Operations", "8-K")], STAMP, "8-K")[
            "status"
        ]
        == "review"
    )


def test_decision_as_of_close():
    event = {"status": "release", "day": "2025-11-05", "accepted": STAMP, "cik": 1}
    for k, why in [(3, "no_release"), (4, "defer"), (5, "eligible")]:
        asof = datetime.combine(DAYS[k - 1], END.timetz())
        assert select([event], asof, DAYS[:k])[0] == why
    for status, reason in [
        ("review", "unresolved"),
        ("periodic", "newer_period"),
        ("other", "eligible"),
    ]:
        flag = {
            "cik": 1,
            "status": status,
            "report": "2025-11-06",
            "accepted": END.isoformat(),
        }
        assert select([event, flag], END, DAYS)[0] == reason
        assert select([flag, event], END - timedelta(seconds=1), DAYS)[0] == "eligible"
    assert select([event], END, DAYS, max_age=3)[0] == "expired"
    with pytest.raises(ValueError):
        select([event, dict(event, cik=2)], END, DAYS)


def test_zip_pages_and_conflicting_duplicates(tmp_path):
    recent = {
        "form": ["8-K"],
        "items": ["2.02,9.01"],
        "acceptanceDateTime": [STAMP],
        "accessionNumber": [ACC],
        "reportDate": ["2025-11-01"],
        "filingDate": ["2025-11-05"],
    }
    obj = {
        "cik": 123,
        "filings": {
            "recent": recent,
            "files": [
                {
                    "name": "CIK0000000123-submissions-001.json",
                    "filingFrom": "2024-02-02",
                    "filingTo": "2025-11-05",
                }
            ],
        },
    }
    (tmp_path / "CIK0000000123.json").write_text(json.dumps(obj))
    page = tmp_path / "CIK0000000123-submissions-001.json"

    def rows():
        return inventory([tmp_path], [123], "2024-01-01", "2025-12-31")

    with pytest.raises(FileNotFoundError):
        rows()
    page.write_text(json.dumps(recent))
    assert len(rows()) == 1
    page.write_text(json.dumps(dict(recent, reportDate=["2025-11-02"])))
    with pytest.raises(ValueError):
        rows()


def test_no_truncated_or_unrelated_cache(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(123, ACC, cache=tmp_path)
    path = tmp_path / "123" / (ACC + ".txt.gz")
    for raw in [b"block page", b"Wrong accession</SEC-DOCUMENT>", ACC.encode()]:
        store(path, raw)
        with pytest.raises(ValueError):
            load(123, ACC, cache=tmp_path)


def test_accepted_after_dateline():
    text = (
        "November 3, 2025. Example announces quarterly financial results for Q3 2025."
    )
    row = classify([doc(text)], STAMP, "6-K")
    assert row["day"] == "2025-11-03"
    row.update(cik=1, accepted=STAMP)
    assert (
        select([row], datetime.fromisoformat("2025-11-05T21:00:00+00:00"), DAYS[:3])[0]
        == "no_release"
    )


def test_later_periodic_does_not_backfill():
    old = {"cik": 1, "status": "release", "day": "2025-11-05", "accepted": STAMP}
    periodic = {
        "cik": 1,
        "status": "periodic",
        "report": "2025-10-30",
        "accepted": END.isoformat(),
    }
    assert select([periodic, old], END, DAYS)[0] == "eligible"
    anniversary = dict(periodic, report="2025-11-06")
    assert select([old, anniversary], END, DAYS)[0] == "newer_period"


@pytest.mark.parametrize(
    "text",
    [
        "Q3 2025 Production, Deliveries & Deployments. On Nov. 5, 2025 we will post our financial results for the third quarter.",
        "November 5, 2025. Example reports results of audit committee investigation. Provides preliminary results for first quarter.",
        "November 5, 2025. Annual results for the year ended 2024 of the subsidiary were published. Annual results announcement.",
        "November 5, 2025. Company files integrated report and Form 20-F. Fourth quarter results for the quarter ended March 31.",
    ],
)
def test_unrelated_results(text):
    assert classify([doc(text)], STAMP, "6-K")["status"] != "release"


def test_dated_issuer_guard_and_integrity(tmp_path):
    from hashlib import sha256

    f = tmp_path / "ledger.csv"
    f.write_text(
        f"cik,day,accepted,status,accession\n1,2025-11-05,{STAMP},release,{ACC}\n"
    )
    meta = {
        "first": "2025-11-01",
        "last": "2025-11-10",
        "ledger_sha256": sha256(f.read_bytes()).hexdigest(),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    issuer = {"cik": "1", "symbol": "AAA", "start": "2025-11-06", "stop": "2026-01-01"}
    c = ReleaseCalendar(tmp_path, [issuer])
    assert c.decision("AAA", END, DAYS)[0] == "before_identity"
    assert c.decision("BBB", END, DAYS)[0] == "unmapped"
    assert (
        ReleaseCalendar(tmp_path, [issuer, issuer]).decision("AAA", END, DAYS)[0]
        == "ambiguous_identity"
    )
    f.write_text("changed")
    with pytest.raises(ValueError):
        ReleaseCalendar(tmp_path, [issuer])


def test_official_bulk_zip(tmp_path):
    from zipfile import ZipFile

    page = {
        "form": ["8-K", "6-K", "10-Q", "8-K"],
        "items": ["2.02", "", "", "8.01"],
        "acceptanceDateTime": [STAMP] * 4,
        "accessionNumber": ["a", "b", "c", "d"],
        "reportDate": [""] * 4,
        "filingDate": ["2025-11-05"] * 4,
    }
    p = tmp_path / "submissions.zip"
    with ZipFile(p, "w") as z:
        z.writestr(
            "CIK0000000005.json",
            json.dumps({"cik": 5, "filings": {"recent": page, "files": []}}),
        )
    x = inventory([p], [5], "2025-11-05", "2025-11-05")
    assert {r["form"] for r in x} == {"8-K", "6-K", "10-Q"}
    assert not inventory([p], [5], "2025-11-06", "2025-11-06")


def test_different_primary_and_exhibit_datelines():
    x = classify(
        [
            doc(
                "Item 2.02 On Nov. 4, 2025, Example issued quarterly financial results.",
                "8-K",
            ),
            doc(ARM),
        ],
        STAMP,
        "8-K",
    )
    assert x["status"] == "review" and x["reason"] == "conflicting dates"


def test_next_day_dissemination():
    from sec_earnings.__main__ import available

    stamp = "2025-11-04T23:05:00+00:00"
    public = available(stamp, "2025-11-05")
    assert public == "2025-11-05T11:00:00+00:00"
    assert available(STAMP, "2025-11-05") == STAMP
    text = "Item 2.02. O n November 5, 2025, Example announced financial results for the three and nine months ended September 30, 2025."
    report = classify([doc(text, "8-K")], public, "8-K", tagged=False)
    assert report["day"] == "2025-11-05"
    report.update(available=public, accepted=stamp, cik=1)
    before = datetime.fromisoformat("2025-11-05T10:59:59+00:00")
    assert select([report], before, DAYS[:3])[0] == "no_release"
    assert select([report], END, DAYS)[0] == "eligible"
    assert classify([doc(ARM)], public, "8-K", tagged=False)["status"] == "other"


@pytest.mark.parametrize(
    "headline",
    [
        "Set to Report Third Quarter Financial Results on Wednesday. Production and delivery totals rose sharply.",
        "Company announced that it reiterated its operating income and earnings per share guidance for the fiscal year.",
        "Results of its Annual General Meeting in the third quarter.",
        "Dividend payment timetable. First interim dividend announced with full-year results.",
        "Management’s Discussion and Analysis. Reported results for the third quarter.",
    ],
)
def test_unrelated_disclosures(headline):
    assert (
        classify([doc("November 5, 2025. " + headline)], STAMP, "6-K")["status"]
        != "release"
    )


def test_review_identity_and_suppression():
    from sec_earnings.reconcile import apply

    source = {
        "cik": "1",
        "accession": ACC,
        "form": "8-K",
        "reason": "ambiguous",
        "status": "review",
        "url": "https://www.sec.gov/test",
        "accepted": STAMP,
        "available": STAMP,
        "filed": "2025-11-05",
        "sha256": "a" * 64,
    }
    review = dict(
        source,
        action="release",
        period="2025-09-30",
        reason="dated earnings exhibit",
        day="2025-11-05",
    )
    out = apply([source], [review])
    assert select(out, END, DAYS)[0] == "eligible" and source["status"] == "review"
    for bad in [
        {"sha256": "b" * 64},
        {"day": "2025-11-06"},
        {"cik": "2"},
        {"reason": ""},
        {"url": "https://example.com"},
    ]:
        with pytest.raises(ValueError):
            apply([source], [dict(review, **bad)])
    with pytest.raises(ValueError):
        apply([source], [review, review])
    newer = dict(source, accession="new", available=END.isoformat())
    suppressed = apply(
        [*out, newer], [dict(review, accession="new", day="", action="withheld")]
    )
    assert select(suppressed, END, DAYS)[0] == "withheld"
    assert select(suppressed, END - timedelta(seconds=1), DAYS)[0] == "eligible"


def test_issuer_release_has_distinct_provenance():
    from sec_earnings.reconcile import apply

    row = {
        "cik": "1",
        "accession": ACC,
        "form": "10-Q",
        "filed": "2025-11-05",
        "report": "2025-09-30",
        "accepted": STAMP,
        "available": STAMP,
        "status": "periodic",
    }
    evidence = dict(
        row,
        sha256="",
        action="issuer",
        reason="release date",
        period=row["report"],
        day="2025-11-05",
        url="https://example.com/results",
    )
    result = apply([row], [evidence])
    assert len(result) == 2 and result[0] == row
    assert result[1]["available"] == "2025-11-06T05:00:00+00:00"
    assert result[1]["linked_accession"] == ACC and result[1]["form"] == "IR"
    assert select(result, END, DAYS)[0] == "eligible"
    with pytest.raises(ValueError):
        apply([row], [dict(evidence, period="2025-06-30")])
