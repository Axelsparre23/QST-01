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


## Pricing and provider comparison (checked 15 December 2026)

### EODHD
- Personal EOD Historical All-World: USD 19.99/month or USD 199/year (listed annual equivalent USD 16.58/month).
- Includes 30+ years of EOD history, global stocks/indices/FX, splits and dividends, and delisted tickers.
- Free tier: 20 API calls/day and one year of EOD history; useful for limited endpoint/schema checks, not a complete historical backtest.
- EODHD help states personal-plan prices include VAT and no additional exchange/non-display fees.
- EODHD advertises a 50% student discount for 12 months for educational use, subject to proof of current enrolment and its stated billing procedure.
- Its separate Indices Historical Constituents Marketplace product is advertised at USD 29.99/month (promotional price at time checked), with 100+ S&P/Dow Jones indices and dated constituent changes since 2012. This does not establish historical constituent coverage for European benchmarks.
- EODHD's ordinary Fundamentals plan has historical membership only for the S&P 500; other indices require the separate Marketplace dataset. The CBOE Europe indices/constituents row on the pricing table is not evidence of point-in-time European constituent history.

References:
- https://eodhd.com/pricing/
- https://eodhd.com/help/plans
- https://eodhd.com/financial-apis/exchanges-api-list-of-tickers-and-trading-hours
- https://eodhd.com/financial-apis/delisted-stock-companies-data-2
- https://eodhd.com/financial-apis/stock-etfs-fundamental-data-feeds
- https://eodhd.com/lp/spglobal

### Norgate Data
- Norgate's current stock package comparison lists US, Australian and Canadian stock packages, plus futures and forex; it does not establish a European-equity package for the target exchanges.
- Its US Platinum package is USD 630/year and Diamond USD 787.50/year; these prices are not relevant alternatives for QST-01's European equity universe.
- Norgate documents daily historical index membership and delisted securities in eligible packages, but its FAQ's detailed coverage/completeness claims are market-specific and should not be extrapolated to Europe.
- Do not purchase Norgate for this project unless the vendor confirms in writing that the required European equities and historical universe data are actually included.

References:
- https://norgatedata.com/stockmarketpackages.php
- https://norgatedata.com/prices.php
- https://norgatedata.com/data-package-faq.php

### Current conclusion
EODHD is the only one of these two providers worth a low-cost technical evaluation for European daily prices and delisted-symbol coverage. Its USD 19.99/month EOD plan is not yet a complete point-in-time European-universe solution. Before purchase, verify actual coverage for the 11 target countries, obtain representative delisted histories, and ask EODHD whether dated listing/delisting metadata is complete enough to reconstruct an exchange-wide universe. If an index-membership strategy is required, ask for a specific European constituent-history product and pricing; do not assume the S&P/Dow Marketplace add-on solves it.

A free EODHD account can be used for limited API/schema checks first. A student discount may reduce the personal educational subscription price, but eligibility and billing conditions must be confirmed directly with EODHD. No subscription has been purchased and no API key has been added to the repository.
