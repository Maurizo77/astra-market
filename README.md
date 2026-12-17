# Astra Market

[Open the public dashboard](https://maurizo-astra-market.streamlit.app/) · [Open the running laptop app](http://127.0.0.1:8517)

A Streamlit research app for estimating the chance that a price or reference rate will rise over 1, 3 or 7 sessions. Choose **Forecasts**, then select **Crypto markets**, **Forex pairs** or **Metals** under **Price source**. Each forecast appears alongside an interactive price chart and a historical comparison with simple benchmarks.

**All orders are simulated.** The app uses public prices and requires no exchange account, wallet or API key. The reported balances have no cash value. Probability estimates and historical results do not establish that a strategy would make money.

## Run on Windows

1. Install Python 3.14 and make sure the `python` command is available.
2. Double-click **start_astra.bat**. On the first run it creates a local `.venv` and installs the packages from `requirements.txt`.
3. Open [Astra Market on this computer](http://127.0.0.1:8517). Keep the terminal open for automatic checks. Press **Ctrl+C** in that terminal to stop the server and checks.

To edit in Visual Studio Code, open **Astra Market.code-workspace**, install the recommended Microsoft Python extensions if needed, and press **F5** after setup. Use one launch method at a time. Both use port 8517.

### Manual setup in PowerShell

Run these commands in the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_local.py
```

On macOS or Linux, substitute `python3` for the first command's interpreter and `.venv/bin/python` for the Windows interpreter path.

## Paper account on your laptop

The local launcher starts a **$1,000 virtual BTC/USD spot account** in automatic mode and binds Streamlit to this computer only. It saves balances, operating mode, marks and simulated fills to `local/virtual.sqlite3`, which Git ignores. The public app has no access to this file. Do not expose the local port to other people. The laptop interface is intended for a single user.

The worker runs with the local server even when the browser tab is closed. The laptop must remain awake, online and running the server. After a restart, reopen the launcher. The account resumes from its saved state. Missed checks are never filled retrospectively. Closing the server leaves the virtual position open without active protection.

| Control | What happens |
| --- | --- |
| Check now | Request the next price check immediately. A duplicate quote cannot create a second fill. |
| Pause buys | Block new positions, keeping forecast and risk exits active. |
| Resume buys | Re-enable entries, subject to the daily lock and cooldown. |
| Close position & pause | Request a simulated sale at the next verified quote, then keep buys paused. |
| Trade log and Price checks | Download virtual fills and the most recent 8,640 marks as CSV files. |

### Default simulation rules

- Once per UTC day, estimate the chance that BTC/USD closes above the previous completed close. Sample the public spot ticker every five minutes. The forecast refers to the daily close, so it cannot be read as the probability of a profit from a later entry price.
- At 55% or above, spend 20% of available virtual cash including the entry fee. Hold at most one long position with no leverage. At 45% or below, exit it. A sale blocks another entry that UTC day.
- Sell if an observed price drops 3% below the entry fill or rises 6% above it. A 2% loss of total account value relative to the previous UTC day's last mark triggers an exit and blocks buys for the rest of the day. These thresholds can be exceeded between checks or during a data outage.
- Apply a 0.10% fee and 0.05% adverse slippage on each side. These are assumptions for the experiment. Mark open positions at the observed price without estimating a future selling fee.
- A stale or unavailable quote prevents fills. The worker retries failed checks after a minute. Missing daily forecasts block entries while price-based exits can still run on verified quotes. Public ticker sources are [Bitstamp](https://www.bitstamp.net/api/) and [Coinbase Exchange](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-ticker).

## Paper replay on both dashboards

Choose **Paper replay** for a separate historical simulation on any of the six crypto pairs. Change the period and expand **Adjust replay rules** to experiment. Every replay begins with a new $1,000 virtual balance. Each visitor's choices are independent of the private account. Selecting a different market in Forecasts or Paper replay never changes the automatic BTC/USD worker.

The replay uses walk-forward one-day forecasts from the preceding close. Simulated orders fill at the next open and risk checks run only at opens and closes. The replay cannot capture intraday price paths or reproduce the laptop worker's five-minute checks. The chart compares the strategy with investing the full balance at the first open, including purchase costs. Both portfolios mark any open positions at the last close.

## Price sources

- **Crypto markets** covers BTC, ETH, SOL, XRP, ADA and LTC in US dollars. The app requests completed daily candles from [Bitstamp](https://www.bitstamp.net/api/), [Kraken](https://docs.kraken.com/api-reference/market-data/get-ohlc-data) or [Coinbase Exchange](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles), in that order. A single provider must supply an uninterrupted history ending on yesterday's UTC date. The data source is shown above the chart. Exchanges can report different prices.
- **Forex pairs** covers EUR/USD, GBP/USD, USD/JPY, USD/CHF, USD/CAD, AUD/USD, NZD/USD, EUR/GBP, EUR/JPY, GBP/JPY and USD/NGN. A rise in USD/NGN means one US dollar buys more Nigerian naira.
- **Metals** covers gold (XAU/USD), silver (XAG/USD), platinum (XPT/USD) and palladium (XPD/USD). Prices are in US dollars per troy ounce.
- **Upload CSV** accepts other markets. Use a UTF-8 comma-separated file up to 2 MiB with 250 to 5,000 completed sessions. Include one row per date. Required columns are `date` in YYYY-MM-DD format and a positive numeric `close`. Optional columns are `open`, `high`, `low` and `volume`. Do not use currency signs or thousands separators. Use consistent split-adjusted prices where appropriate. Gaps count as non-trading days. The uploader offers a synthetic example.
- **Offline demo** uses generated data. An unavailable feed never triggers a silent change to simulated prices.

Forex and metals use [Frankfurter's daily blended reference rates](https://frankfurter.dev/) for forecasts only. These rates may be revised and can differ from broker quotes. Their line charts show up to three years of published weekdays before the current UTC date. Each available weekday counts as one session. The app skips missing dates, flags delayed data and withholds a forecast if the last rate is more than five weekdays old. Check the date above the chart.

Forecasts and replays fetch data on a run or interaction and cache successful market responses for up to 15 minutes within each UTC day. **Refresh** requests fresh data. The laptop account worker runs separately on its own schedule.

On Community Cloud, uploaded data travels to the app server. Use public market data only. For private data, run locally. Application code processes uploads in memory, without writing them to disk or caching them across sessions. Keep local exports and credentials out of source control.

## Evaluating forecasts

The model uses log returns over 1, 3, 7 and 21 sessions, 14-session volatility and the 14-session share of positive moves. It standardizes the inputs and fits regularized logistic regression using only available outcomes. A training set with one outcome uses a smoothed historical rate.

The walk-forward test uses the last half of labeled observations, up to 365. It retrains every 30 observations, removing any label that would still have been unknown on the prediction date. The current forecast refits on all resolved examples. Three- and seven-session tests have overlapping outcomes.

| Measure | Interpretation | Comparison |
| --- | --- | --- |
| Direction accuracy | Fraction correct using a 50% cutoff for higher | Always predict an increase |
| Brier score | Mean squared probability error, lower is better | Fraction of increases in each training window |

Past forecasts are reconstructions from historical closes or reference rates. The downloadable test results record both dates, probabilities, outcome (1 for higher, 0 for flat or lower), decimal price return and direction correctness. These metrics omit fees, slippage, spreads, liquidity and position size. See the [CFTC advisory on trading bots](https://www.cftc.gov/PressRoom/PressReleases/8854-24).

## Deploy on Streamlit Community Cloud

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that has administrative access to the repository.
2. Choose **Create app** and select deployment from GitHub. Set the repository to `Maurizo77/astra-market`, the branch to `main` and the entry point to `app.py`.
3. In **Advanced settings**, use Python 3.14. No secrets are needed. Select **Deploy**.
4. Check the latest closed date, Track record tab and Paper replay after the build. If market data is inaccessible in the hosting region, try a CSV or the labeled forecast demo. Public deployments use `app.py` directly, which never starts the private worker.

Keep the repository and deployed app public only if all source files are intended for public access. Changes pushed to the connected branch update the deployed app. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).
