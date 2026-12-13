# Astra Market

A Streamlit research app for estimating the chance that a future closing price will be higher than the latest completed close. Choose 1, 3 or 7 sessions ahead. Each forecast appears alongside an interactive price chart and a historical comparison with simple benchmarks.

**This app cannot place trades.** It uses public prices and requires no exchange account, wallet or API key. Probability estimates are uncertain. They do not establish that a trading strategy would make money.

## Run on Windows

1. Install Python 3.14 and make sure the `python` command is available.
2. Double-click **start_astra.bat**. On the first run it creates a local `.venv` and installs the packages from `requirements.txt`.
3. Open [Astra Market on this computer](http://127.0.0.1:8517). Keep the terminal open. Press **Ctrl+C** in that terminal to stop it.

To edit in Visual Studio Code, open **Astra Market.code-workspace**, install the recommended Microsoft Python extensions if needed, and press **F5** after setup. Use one launch method at a time. Both use port 8517.

### Manual setup in PowerShell

Run these commands in the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8517
```

On macOS or Linux, substitute `python3` for the first command's interpreter and `.venv/bin/python` for the Windows interpreter path.

## Price sources

- **Crypto markets** covers BTC, ETH, SOL, XRP, ADA and LTC in US dollars. The app requests completed daily candles from [Bitstamp](https://www.bitstamp.net/api/), [Kraken](https://docs.kraken.com/api-reference/market-data/get-ohlc-data) or [Coinbase Exchange](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles), in that order. A single provider must supply an uninterrupted history ending on yesterday's UTC date. The data source is shown above the chart. Exchanges can report different prices.
- **Upload CSV** accepts other markets. Use a UTF-8 comma-separated file up to 2 MiB with 250 to 5,000 completed sessions. Include one row per date. Required columns are `date` in YYYY-MM-DD format and a positive numeric `close`. Optional columns are `open`, `high`, `low` and `volume`. Do not use currency signs or thousands separators. Use consistent split-adjusted prices where appropriate. Gaps count as non-trading days. The uploader offers a synthetic example.
- **Offline demo** uses generated data. An unavailable feed never triggers a silent change to simulated prices.

The app checks data on a run or interaction and caches successful market responses for up to 15 minutes within each UTC day. **Refresh** requests fresh data. An idle tab does not continuously poll. The latest forecast is based on completed closes, even during active trading.

On Community Cloud, uploaded data travels to the app server. Use public market data only. For private data, run locally. Application code processes uploads in memory, without writing them to disk or caching them across sessions. Keep local exports and credentials out of source control.

## Evaluating forecasts

The model uses log returns over 1, 3, 7 and 21 sessions, 14-session volatility and the 14-session share of positive moves. It standardizes the inputs and fits regularized logistic regression using only available outcomes. A training set with one outcome uses a smoothed historical rate.

The walk-forward test uses the last half of labeled observations, up to 365. It retrains every 30 observations, removing any label that would still have been unknown on the prediction date. The current forecast refits on all resolved examples. Three- and seven-session tests have overlapping outcomes.

| Measure | Interpretation | Comparison |
| --- | --- | --- |
| Direction accuracy | Fraction correct using a 50% cutoff for higher | Always predict a higher close |
| Brier score | Mean squared probability error, lower is better | Higher-close rate of each training window |

Past forecasts are reconstructions from historical closes. The downloadable test results record both dates, probabilities, outcome (1 for higher, 0 for flat or lower), decimal price return and direction correctness. A flat close is grouped with a lower close. These metrics omit fees, slippage, spreads, liquidity and position size. See the [CFTC advisory on trading bots](https://www.cftc.gov/PressRoom/PressReleases/8854-24).

## Deploy on Streamlit Community Cloud

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that has administrative access to the repository.
2. Choose **Create app** and select deployment from GitHub. Set the repository to `Maurizo77/astra-market`, the branch to `main` and the entry point to `app.py`.
3. In **Advanced settings**, use Python 3.14. No secrets are needed. Select **Deploy**.
4. Check the latest closed date and the Track record tab after the build. If market data is inaccessible in the hosting region, try a CSV or the labeled demo.

Keep the repository and deployed app public only if all source files are intended for public access. Changes pushed to the connected branch update the deployed app. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).
