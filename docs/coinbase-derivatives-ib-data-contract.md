# Coinbase Derivatives / IBKR public market-data contract

The public data root is `minute_data/coinbase_derivatives_ib`. It contains no
account, order, execution, PnL, Flex report, or credential data.

## Contracts

| asset | CDE / IBKR local symbol | conId | multiplier |
| --- | --- | ---: | ---: |
| BTC | BIPZ89 | 805366677 | 0.01 BTC |
| ETH | ETPZ89 | 805366682 | 0.10 ETH |
| SOL | SLPZ89 | 897521563 | 5 SOL |
| XRP | XPPZ89 | 897060131 | 500 XRP |
| LINK | LNPZ89 | 897526106 | 50 LINK |

## Closed bars

`closed_bars/<ASSET>/YYYY-MM-DD.jsonl` contains one JSON row per interval.
The key is `interval_start_ms` (UTC epoch milliseconds). Required market
fields are `open`, `low`, `close`, `interval_start_ms`, `interval_end_ms`, and
`received_ms`; rows also carry high, volume, bar_count, local symbol, conId,
source, and `partial_session_interval`.

Candles use IBKR's venue-provided `BID_ASK` bar type, because CDE `TRADES` bars
legitimately omit quiet intervals. They are explicitly labelled
`price_basis="BID_ASK"`; they are not trade closes. Historical bootstrap and
reconciliation records use `ibkr_historical_bid_ask` or
`ibkr_reconciled_bid_ask`. `ibkr_polled_closed_bid_ask` is fetched after each
five-minute boundary, once IB has finalized the preceding candle. Merge is
idempotent on `interval_start_ms`; the post-boundary row has priority over
bootstrap history. Missing intervals are never fabricated.

IBKR does not support `BID_ASK` with its `keepUpToDate` subscription. The
collector therefore performs a paced post-boundary reconciliation, rather than
using an unsupported pseudo-stream.

## Quotes and freshness

`quotes/<ASSET>/YYYY-MM-DD.jsonl` records sampled executable BBO observations:
`received_ms`, bid, bid_size, ask, ask_size, last, and `market_data_type`.
`status.json` records latest quote/bar receipt times, coverage, and IB errors.
`market_data_type=1` means live IBKR data.

## Sessions and continuity

`session_calendar.json` is refreshed from `reqHistoricalSchedule`; it is the
sole source for expected boundaries. CDE uses US/Eastern sessions and includes
scheduled maintenance; a short first session interval is flagged rather than
being expanded to a made-up five-minute candle. `status.json.coverage` reports
persisted, usable, and trailing-contiguous bar counts plus any interval
discontinuities. Consumers set their own history and freshness thresholds.

## Scope

Account-specific funding, settlements, positions, and P&L are not public
market data and are intentionally outside this repository.
