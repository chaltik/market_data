# SEC earnings calendar

This package builds a research evidence ledger from local [SEC submissions](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) and accession files. It uses [EdgarTools](https://edgartools.readthedocs.io/en/latest/guides/sgml/) to separate filings and exhibits. The [8-K earnings linker](https://github.com/aalemoro/edgar-8k-earnings-linker) solves a different step and expects a list of announcement dates. Here the date must come from the filing text.

## Build

Use an isolated Python 3.12 environment. Supply the SEC bulk submissions ZIP or extracted SEC JSON files, including all referenced historical pages for the requested period. Gzipped pages are supported. Repeat --submissions for supplementary directories in lookup order. The issuer file needs a cik column. Supply a dated CIK crosswalk when querying the ledger.

```sh
uv venv --python 3.12 .venv-sec
uv pip install --python .venv-sec/bin/python -r sec_earnings/requirements.txt
.venv-sec/bin/python -m sec_earnings \
  --submissions /path/to/submissions.zip --issuers /path/to/issuers.csv \
  --first 2022-01-01 --last 2025-12-31 --out /path/to/new-snapshot
```

Default mode is offline. For a first fetch set SEC_USER_AGENT to the application's declared contact identity and add --online. Follow the [SEC fair access guidelines](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data). Use a single downloader. The limiter is process-local. Each SEC submission must already exist in the supplied inventory. An online run only downloads missing accession files. The raw and parsed cache defaults to dev_cache/edgar_release_files. Rerun offline to reproduce from those immutable inputs. Use a new snapshot directory for each rebuild. Archive the issuer map, submissions inputs, cache and code with the output for reproducibility.

The inventory includes 8-K and 8-K/A filings tagged Item 2.02, all 6-K and 6-K/A filings, and periodic 10-Q, 10-K, 20-F and 40-F metadata. It also checks 8-K filings tagged 2.01, only 9.01 or missing tags for an actual Item 2.02 in the primary document. A missing referenced submissions page, malformed timestamp or conflicting duplicate fails the build. A failed accession appears in the review queue and makes the output unusable by ReleaseCalendar. Check the output manifest, which records code, inventory and ledger hashes, counts, errors and the parser version.

## Use at formation

```python
from sec_earnings.replay import ReleaseCalendar

# links has symbol, cik, start and stop (exclusive), dated at the issuer transition.
calendar = ReleaseCalendar(snapshot_directory, links)
status, evidence = calendar.decision(symbol, close_timestamp, session_dates)
if status == "eligible":
    release_day = evidence["day"]
```

Pass a Path, dictionaries of issuer links, an aware exchange close including early closes, and a strictly increasing list of exchange dates through that close. Include enough trailing history for the centered window. Only eligible permits use. Do not score from release_evidence.csv directly. That file contains document evidence, including multiple filings for a single announcement. The selector uses the latest distinct release day available at decision time and the earliest supporting availability on that day. It checks CIK boundaries, strict +1 deferral, maximum age and subsequent disclosures. The downstream price layer still has to validate complete adjusted prices, unique share classes, universe membership and coverage.

## Evidence and limits

* day is the date supported by the release text. accepted is the SEC acceptance timestamp in UTC. filed is the official filing date. available is the later of acceptance and 06:00 Eastern on that filing date. This accounts for [next-business-day dissemination](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing) and is a proxy for availability at market close. Submission metadata, SEC URL, filing hash, document name, evidence excerpt and decision reason remain in ledger.csv. A date alone does not establish the actual time of public dissemination. The parser never uses the 8-K reportDate as a substitute for the announcement date.
* The selector withholds the previous event on a later unresolved filing or a periodic report ending on or after the old announcement. It never requires a future periodic report to approve an already supported release. A subsequent clean announcement can become eligible. Definitively unrelated disclosures do not refresh the signal.
* Inspect review.csv and check issuer-period gaps before accepting coverage. Relevant amendments, conflicting dates and weak evidence require review. Record corrections against accession and documentary evidence, add a regression case and rebuild a separate version. Never revise an archived result in place.
* Text classification is conservative and heuristic. It checks the lead of each readable primary document and Exhibit 99, plus Item 2.02 sections. Image-only, PDF-only, non-English and unusually formatted evidence may be missed. Missing SEC tags, undetected releases and incorrect issuer histories remain possible. The SEC feed alone cannot certify a complete public earnings calendar. Independent issuer or exchange reconciliation remains necessary before production use.


## Reconcile an immutable snapshot

Run from the market_data root. Each reviewed CSV applies to its own inventory. Keep reviewed decision CSVs with the corresponding archived snapshots. The full decision set must match the supplied archive.

```sh
.venv-sec/bin/python -m sec_earnings.reconcile /path/to/archive /path/to/decisions.csv /path/to/new-reviewed-snapshot
.venv-sec/bin/python -m pytest -q test_sec_earnings.py
```

The adjudicator validates CIK, accession, filing date, form, URL and document digest for SEC decisions. Retain the original raw document. Amendments and subsidiary results do not count as additional parent announcements. The ledger retains the previous status and reason. A withheld event prevents reuse of the older release. A new clean report can supersede it.

For a dated issuer disclosure without a matching 8-K, use action issuer on the linked periodic accession. This adds a separate IR row with a source URL. Its accepted field is the linked filing timestamp. Its available field is the later of the periodic filing availability and midnight Eastern following the release date. Do not use the original acceptance as a trading timestamp. Reviewed snapshots retain the base ingestion code hashes and separately record the decision and reconciliation hashes.

Review new ambiguous documents independently. A calendar timestamp controls what was public, while a retrospective human interpretation is a separate source of research uncertainty.

## Scheduled monthly SEC and FF49 refresh

The collector in `sec_earnings.monthly` runs under the market_data user
timer. It reads the dated constituent database and the reference inventory,
refreshes SEC submissions and release evidence, extends SEC SUB classifications
as each quarter is published, and retrieves the [French daily value-weighted
industry returns](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip).
A separate consumer process builds the monthly file from this snapshot and
the read-only price database. Both broker adapters consume the same file.

The initial reference is the November 30, 2026 SEC evidence archive. The seed
manifest contains `reviewed_through` and the independently reproduced counts
under `symbols` (ndx 109, sp500 499, r1000 991). Keep the reference immutable.
Supply the three dated *_links.csv files, ndx.csv membership, ledger.csv,
industry_history.csv.gz and ranges.csv. The old 2027-01-01 boundaries in
that snapshot denote the study horizon. The collector extends those open
intervals, applies documented issuer successions in issuer_changes.csv and
dates new names from their first observed snapshot. An unresolved active
issuer change requires review. Retain all issuer transition sources.

The collector automatically validates the inventory, evidence, filing dates,
industry files and packet. It records the review method and input hashes.
Ambiguous Nasdaq announcements stay in review.csv and do not contribute to
the score. Missing evidence downloads, conflicting mappings, incomplete
factor coverage, malformed packets and coverage below half of the seed's
symbol count in any universe block publication. Inspect the actual source
of a failure before retrying. Never relabel an old month.

### Installation and monitoring

Use a pinned checkout and an isolated Python 3.12 environment with
`sec_earnings/requirements.txt`. The service reads a private, mode 600 file
at `~/.config/market-data/earnings.env`. Set COLLECTOR and COLLECTOR_PYTHON
to the checkout and its interpreter, DATABASE to database.ini, SEED and WORK
to separate absolute directories, and SEC_USER_AGENT to a declared identity
with email. CONSUMER_UNIT supplies the active release working directory,
CONSUMER_PYTHON runs that release's builder, and OUTPUT names its shared
momentum_earnings directory. Install the two systemd units from
`sec_earnings/systemd/` under `~/.config/systemd/user/`.

```sh
systemctl --user daemon-reload
systemctl --user enable --now market-data-earnings.timer
systemctl --user start market-data-earnings.service
systemctl --user list-timers market-data-earnings.timer
journalctl --user -u market-data-earnings.service -n 40
```

The timer checks at 00:15, 04:15, 05:15, 12:15 and 20:15 Pacific. The first
eligible check is after 22:15 Eastern on the last NYSE session of the month.
Retries stop publishing 15 minutes before the next regular open. An already
published month is checksum-verified and skipped. The service reports
failures to the journal, WORK/status.json and a desktop notification if the
session supports notifications. Run the service again after correcting a
source outage within the available window. A late or conflicting output is
never overwritten. A missed deadline needs operational review.

For a read-only rehearsal, run the configured launcher with
`--preview YYYY-MM-DD` for a completed day after the reference. This writes
source evidence to WORK only. Published bundles live under WORK/published
and include the original sources, manifest, counts and packet checksum.
