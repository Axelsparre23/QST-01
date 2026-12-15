# Point-in-Time European Data Requirements

## Why this is the next blocker

The current research universe is a list of securities that are listed today. Downloading ten years of history for those securities does not reconstruct the securities that were actually investable at each historical date. Companies that were acquired, failed, changed ticker, or were delisted are missing. This creates survivorship bias and can overstate strategy performance.

The latest European swing experiment is therefore a diagnostic result, not a valid survivorship-bias-free profitability estimate. Increasing the number of current tickers does not solve this problem.

## Separate requirements

A provider or combined data pipeline must satisfy both requirements below.

1. **Historical security coverage:** daily OHLCV history for active and delisted ordinary shares across the exchanges we intend to test. Delisted instruments must retain stable identity and their actual last-trading/terminal event information. Ticker reuse and corporate actions must not join two different securities into one series.
2. **Point-in-time eligibility:** a dated record of when each security was eligible for the selected universe. For an index strategy this means historical constituent membership with effective dates. For an exchange-wide strategy it means historical listing and delisting dates plus point-in-time filters that use only information available on each decision date.

A list of today's constituents plus old prices is not sufficient. A current/delisted ticker list without dated eligibility is also not sufficient.

## Provider investigation (December 2026)

### EOD Historical Data (EODHD) — first candidate to evaluate

Official documentation describes:
- exchange-specific delisted-symbol discovery using the `delisted=1` parameter;
- EOD price history endpoints for delisted symbols;
- historical index constituent data through the `HistoricalTickerComponents` filter for supported indices.

References:
- https://eodhd.com/financial-apis/delisted-stock-companies-data-2
- https://eodhd.com/financial-academy/financial-faq/survivorship-bias-free-financial-analysis

**Not yet verified:** completeness for each target European exchange, historical membership availability for European indices, corporate-action/terminal-return treatment, exact subscription tier, API limits, redistribution/backtest licensing, and whether the chosen plan covers all required history. Do not assume US examples imply equivalent European coverage.

### Norgate Data — secondary candidate

Official FAQ describes delisted securities, stable asset identifiers, and daily historical index constituent membership for supported markets and integrations:
- https://norgatedata.com/data-package-faq.php

**Not yet verified:** whether the required European exchanges and indices are included in a suitable package, whether data can be consumed in this GitHub Actions/Python environment, licensing restrictions, and total cost. Its documented historical-constituent features are not proof that the required European coverage is available.

### Current Yahoo Finance/yfinance path

The current code uses a hand-maintained list of currently listed tickers and `yfinance`. This is convenient for exploratory research but does not provide the required point-in-time European universe or a dependable archive of delisted securities. Do not label results from this path survivorship-bias-free.

## Required acceptance checks before using a new provider

- Obtain a documented exchange coverage list for every target market.
- Obtain active and delisted security inventories with stable instrument identifiers, listing dates, delisting dates, and ticker/symbol history.
- Obtain point-in-time membership data for any index/breadth filter used.
- Verify representative histories manually, including an acquired company, a bankruptcy/delisting, a ticker change, a reused ticker, a split, and a cash/share merger.
- Confirm whether prices are raw or adjusted and define one consistent corporate-action convention. Avoid double-adjusting prices.
- Preserve terminal proceeds where available; do not silently treat every delisting as a zero return or drop it from the ledger.
- Record missing data, coverage start/end, and provider failures. Fail closed when identity or eligibility cannot be established.
- Store provider, retrieval timestamp, symbol/asset identifier, currency, exchange, adjustment mode, and source metadata with each series.
- Confirm API terms permit the intended personal research use and automated CI downloads. Keep credentials in GitHub Actions secrets; never commit tokens.
- Re-run the same predeclared strategy and cost assumptions without retuning. Keep the existing test slice untouched; use a new forward paper period or a genuinely new time period for final validation.

## Promotion gate

No candidate may be called robustly profitable or promoted based only on the current-listing universe. A candidate must show positive net expectancy and profit factor above 1 after the base and stressed cost models, acceptable drawdown, and consistent out-of-sample results on a point-in-time universe. Report benchmark-relative performance and the number of independent trades. A larger trade count alone is not a pass.

## Current decision

Do not change the active scanner, risk limits, or execution behavior. Do not add a paid provider or make API calls until the provider, exchange coverage, licensing, and budget have been confirmed. This document records the data acceptance gate; it does not claim that a survivorship-bias-free dataset has been obtained.
