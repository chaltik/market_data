import json
from types import SimpleNamespace

import pandas as pd
import pytest

from sec_earnings import monthly as m


def test_after_filing_evening_holiday_and_early_close():
    def due(stamp):
        return m.due(pd.Timestamp(stamp, tz="America/Los_Angeles"))

    assert due("2026-12-31 19:14")[0] == "2026-11-30"
    assert due("2026-12-31 20:15") == ("2026-12-31", pd.Timestamp("2027-01-04 14:15Z"))
    assert due("2027-01-04 05:15")[0] == "2026-12-31"
    assert due("2026-07-31 20:15")[1] == pd.Timestamp("2026-08-03 13:15Z")


def test_link_effective_dates_and_membership_changes(tmp_path):
    output = tmp_path / "links"
    output.mkdir()
    for u in m.UNIVERSES:
        (tmp_path / f"{u}_links.csv").write_text(
            "symbol,cik,start,stop\nA,1,2022-01-01,2027-01-01\n"
        )
    (tmp_path / "ndx.csv").write_text("symbol,start,stop\nA,2024-01-01,2027-01-01\n")
    obs = {u: {"2026-12-05": {"A"}, "2026-12-15": {"B"}} for u in m.UNIVERSES}
    m.write_links(
        tmp_path,
        output,
        obs,
        {"B": 3},
        [{"symbol": "A", "old_cik": 1, "new_cik": 2, "effective": "2026-12-06"}],
    )
    ndx = pd.read_csv(output / "ndx.csv")
    assert ndx.stop.iloc[0] == ndx.start.iloc[1] == "2026-12-15"
    links = pd.read_csv(output / "ndx_links.csv")
    assert links.stop.iloc[0] == links.start.iloc[1] == "2026-12-06"
    assert list(links.cik) == [1, 2, 3]
    with pytest.raises(ValueError, match="Unmapped"):
        m.write_links(tmp_path, output, obs, {}, [])
    obs["ndx"]["2026-12-15"] = {"A"}
    with pytest.raises(ValueError, match="issuer change"):
        m.write_links(tmp_path, output, obs, {"A": 4}, [])


@pytest.fixture
def args(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"symbols": dict.fromkeys(m.UNIVERSES, 2)})
    )
    return SimpleNamespace(
        seed=tmp_path,
        work=tmp_path / "work",
        database=None,
        consumer=tmp_path,
        python="python",
        output=tmp_path / "files",
    )


DAY = "2026-12-31"
DEADLINE = pd.Timestamp("2027-01-04T14:15:00Z")


def run(args):
    return m.publish(args, DAY, DEADLINE, lambda: pd.Timestamp("2027-01-01T05:00:00Z"))


def test_stage_publish_retry_and_checksum(args, monkeypatch):
    monkeypatch.setattr(m, "collect", lambda *a: {})

    def builder(command, **kwargs):
        from pathlib import Path

        dest = Path(command[-1])
        assert (
            json.loads((dest / "manifest.json").read_text())["reviewed_through"] == DAY
        )
        pd.DataFrame(
            {
                "formation": DAY,
                "symbol": "X",
                "universe": list(m.UNIVERSES),
                "known": "2026-10-20",
                "start": "2026-10-16",
                "end": "2026-10-20",
                "x": 0.012,
            }
        ).to_csv(dest / f"{DAY}.csv.gz", index=False)

    monkeypatch.setattr(m.subprocess, "run", builder)
    assert run(args) == "published"
    assert run(args) == "already published"
    file = args.output / f"{DAY}.csv.gz"
    file.unlink()
    assert run(args) == "published"
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        run(args)
    assert file.read_bytes() == b"changed"


def test_no_partial_or_late_publication(args, monkeypatch):
    def fail(*a):
        raise ValueError("FF49 unavailable")

    monkeypatch.setattr(m, "collect", fail)
    with pytest.raises(ValueError, match="FF49"):
        run(args)
    with pytest.raises(ValueError, match="deadline"):
        m.publish(args, DAY, DEADLINE, lambda: DEADLINE)
    assert not args.output.exists()


def test_calendar_excludes_unverified_and_non_202_filings(tmp_path, monkeypatch):
    dest = tmp_path / "built"
    dest.mkdir()
    (tmp_path / "ledger.csv").write_text(
        "cik,available,day,status\n1,2026-10-10T20:00Z,2026-10-10,release\n"
    )
    items = [
        {
            "cik": 1,
            "form": "8-K",
            "items": tag,
            "accepted": "2026-12-01T15:00:00Z",
            "report": "2026-12-01",
            "accession": i,
        }
        for i, tag in enumerate(["2.02,9.01", "9.01"])
    ]
    monkeypatch.setattr(m, "decide", lambda r, *a: dict(r, status="review"))
    assert m.calendar_files(tmp_path, dest, items, {1}, "2026-11-30", tmp_path) == 2
    assert list(pd.read_csv(dest / "raw.csv.gz").accession) == [0]
    assert pd.read_csv(dest / "ledger.csv").status.tolist() == [
        "release",
        "review",
        "review",
    ]
    monkeypatch.setattr(
        m, "decide", lambda r, *a: dict(r, status="review", error="invalid")
    )
    with pytest.raises(ValueError, match="Failed SEC"):
        m.calendar_files(tmp_path, dest, items, {1}, "2026-11-30", tmp_path)


def test_quarter_roll_and_no_future_sic(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    seed.mkdir()
    cache = tmp_path / "quarters"
    cache.mkdir()
    (seed / "ranges.csv").write_text("sic_first,sic_last,short_name\n100,199,Agric\n")
    cols = ["adsh", "cik", "sic", "accepted"]
    pd.DataFrame([["a", 1, 100, "2026-09-30"]], columns=cols).to_csv(
        seed / m.INDUSTRIES, index=False
    )
    pd.DataFrame([["b", 1, 101, "2026-12-31"]], columns=cols).to_csv(
        cache / "2026q4.tsv.gz", sep="\t", index=False
    )
    monkeypatch.setenv("SEC_USER_AGENT", "Test")
    assert m.update_sic(seed, tmp_path, cache, "2026-12-31") == "2026-09-30"
    assert m.update_sic(seed, tmp_path, cache, "2027-01-29") == "2026-12-31"
    assert pd.read_csv(tmp_path / m.INDUSTRIES).sic.tolist() == [100, 101]


def test_french_uses_first_table_and_rejects_html(tmp_path, monkeypatch):
    data = m.io.BytesIO()
    with m.zipfile.ZipFile(data, "w") as z:
        z.writestr(
            "daily.csv",
            ",Agric,"
            + ",".join(str(i) for i in range(48))
            + "\n"
            + "20261030,0\n" * 506
            + "\n20261201,0\n",
        )
    monkeypatch.setattr(m, "fetch", lambda _: data.getvalue())
    assert m.industry_returns(tmp_path) == "2026-10-30"
    monkeypatch.setattr(m, "fetch", lambda _: b"not a ZIP")
    with pytest.raises(m.zipfile.BadZipFile):
        m.industry_returns(tmp_path)
