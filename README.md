# Astra Market

[Open the public dashboard](https://maurizo-astra-market.streamlit.app/) · [Open the running laptop app](http://127.0.0.1:8517)

A Streamlit research app for estimating the chance that a price or reference rate will rise over 1, 3 or 7 sessions. Choose **Forecasts**, then select **Crypto markets**, **Forex pairs** or **Metals** under **Price source**. Each forecast appears alongside an interactive price chart and a historical comparison with simple benchmarks.

**All orders are simulated.** The app uses public prices and requires no exchange account, wallet or API key. The reported balances have no cash value. Probability estimates and historical results do not establish that a strategy would make money.

## Choose a workspace

| Page | What you can do |
| --- | --- |
| Forecasts | Choose **Astra** or **Auto select** on a supported market with enough daily history. Check the direction, reliability, sample count and reason for any **No trade** decision. Under **How it works**, see which models are selected, available or dropped. |
| Direction test | Review all 63 market and horizon comparisons, run a fresh test and compare the probability models against simple rules. On the private laptop, save estimates before the outcomes arrive. |
| Timeframes | Compare completed 1-minute, 5-minute, 15-minute, hourly and daily crypto bars. Each intraday row needs 60 consecutive active candles from one exchange. A missing interval blocks combined trend agreement. Forex and metals have daily reference data only. Intraday trends are descriptive and cannot trigger trades. |
| Model lab | Compare individual forecasts, sentiment and ensemble methods on the same 180 dates. |
| Paper replay | Test either strategy on 30, 90 or 180 days of crypto history using simulated fills and costs. |
| Reports | Compare strategies over matching forecast dates. Laptop owners can review the first forecasts actually saved and see which ones have resolved. |
| Customers | Sign in, create an account or request 30 days of Pro reports. See the [customer and owner guide](CUSTOMER.md). There is no charge or automatic renewal. |
| Paper account | On the laptop, use **Paper strategy** to choose the model for the virtual BTC account. Switching preserves your position, cash, risk limits and pause setting. No other page changes the worker's strategy. |

### Direction test

The exploratory challenger fits a symmetric, regularized logistic regression at each origin. Its inputs are three consecutive volatility-scaled returns, the last sign and the normalized five-session move. It pools mirror-image cases to learn persistence and reversal with less one-sided bias. Only outcomes ending strictly before the origin enter its 720-session training window. The flat probability uses smoothed counts. The blend gives this component 70%, the conditional probabilities from Repeat 20% and Astra 10%. The weights are the same across markets and horizons. No confidence gate removes observations.

**Run comparison** includes every resolved direction, catches of rises and falls, delayed moves, probability scores and changes from Repeat. Majority uses up to 180 settled observations. A delay shifts both prices forward one observation and tests a different target. The crypto stress test uses non-overlapping trades within each of the equally funded start days. Every Higher prediction buys at the next close and exits after the stated horizon, with fees and slippage on both fills. This deliberately simple test is separate from the virtual account.

**Save and check forecasts** is opt-in on the laptop. It adds the first current forecast and checks older entries for the same market, provider and horizon in the private file `local/direction.sqlite3`. Run it again when new prices arrive. Backtests never enter this journal. Revised origins, gaps and same-day reference publication uncertainty are excluded from verified scores. An unresolved entry stays pending if the provider changes. The public page has no journal access.

The frozen **Direction test** covers two 365-origin blocks per market and horizon. The earlier block uses the first 1,120 prices and the recent one uses all 1,500, leaving a gap between scored windows. The 14-calendar-day Bartlett interval aggregates paired differences by forecast date to account for shared shocks and overlap. These exploratory screens were designed after reviewing historical data. The interval is approximate and does not correct for market selection. The 35% recall floor is a diagnostic guard against one-sided forecasts. A Retest label is a research priority only. The strongest initial result failed to replicate across both BTC exchanges. No trading strategy changed.

To repeat the study with your own frozen inputs, run `python direction_study.py PRICES OUTPUT --ecb ECB`. PRICES needs a dated `SYMBOL.csv` for every supported market with 1,500 completed rows, a close column and ascending dates in the first column. Include the lagged, availability-aligned `context.csv` used in that study. The optional ECB directory needs the ten supported non-NGN pairs, constructed as quote divided by base from [daily ECB rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html). The two feeds are refit on common dates. [Blended reference rates](https://frankfurter.dev/methodology/) can be revised and incorporate earlier observations. Results using a later data vintage can differ. The bundled snapshot holds aggregate scores only. Running a fresh test never overwrites it.

### Reading the forecast

**Higher, Flat and Lower** sum to 100% before rounding. Flat means the price is unchanged at the forecast horizon. The chart uses the latest completed close or published reference rate as the starting price.

**Expected move size** is the probability-weighted average size of a move in either direction. **Expected change** includes the sign. For example, a 50% probability of gaining 2% and a 50% probability of losing 2% imply a 2% average size and zero expected change. The implied price multiplies the starting price by one plus expected change. The estimated price range runs from the 10th to the 90th percentile. Actual coverage can differ from 80%. Open **Track record** or **Reports** to check coverage and average size error, including the dates Astra withheld a signal.

Both forecast strategies estimate gain and loss sizes separately over the chosen 1, 3 or 7 sessions. Each origin looks back at up to 365 earlier returns whose ending dates strictly precede it. A trend is rising or falling when the gap between the 8- and 21-session exponential averages exceeds one trailing 14-session standard deviation of log returns. Otherwise it is sideways. Volatility is high when its 14-session measure exceeds the trailing 60-session measure.

The size estimate uses observations with matching trend and volatility if there are at least 36, then the same volatility, then all conditions. Each direction borrows the equivalent of 12 observations from all earlier moves of that sign in the window. The direction probabilities set the weights of these two distributions and an exact zero for flat. A missing direction contributes zero size and prevents a signal. The range describes prices at the end of the horizon. It does not estimate the highest or lowest price along the way.

**High uncertainty** withholds a signal if the leading outcome has under 55% probability or leads by less than 10 percentage points, reliability is below 55% or has fewer than 10 comparisons, or short-term volatility reaches 1.6 times its 60-session level. It also applies with fewer than 36 matching moves after broadening the sample, fewer than six gains or six losses in the whole window, an average change that conflicts with the favored direction, or a missing majority in Auto select. **Lower** requires a lead of at least 25 points and reliability of at least 60% from 20 or more comparisons. Remaining cases are **Moderate**. These are research thresholds. Even a lower-uncertainty forecast can fail the benchmark, flat-market or data-quality checks.

### Automatic selection

**Astra** remains the default. **Auto select** is experimental. It ranks Astra, the probability estimates from Repeat and Drift, EMA, Random Forest, LSTM, XGBoost, LightGBM and CatBoost. The six additional models refit monthly with the price, calendar and EMA features described in Model lab. Only Astra uses the extra market context. The sentiment experiment stays in the lab.

At every forecast date, the selector considers the last 60 forecasts whose outcomes ended strictly earlier. It uses matching trend and volatility when there are at least 12 matches. Otherwise it tries the same volatility, then all conditions. It excludes any model that trails the better benchmark by over 0.02 mean log loss in each of two separate periods, with at least six matches per period. The periods omit intervening dates for overlapping horizons. Every model continues to be scored and can return. The lowest mean log loss among those eligible supplies the three probabilities.

Reliability estimates how often the most likely class was right in similar past cases. It uses matching class, volatility and probability band (below 55% or at least 55%) among up to 90 earlier resolved forecasts, adding five virtual hits and five misses per session of the forecast horizon. Auto select uses past selections after warm-up. A low count pulls the estimate toward 50%. The forecast screen displays **Insufficient history** below 10 matches. Exports retain the calculation alongside `confidence_n`, the number of matches. Use the score to assess forecast accuracy. A correct direction can still lose money after costs.

The automatic filter requires at least 18 earlier selections in similar volatility, at least 10 comparable forecasts, a directional probability and reliability of at least 55% each, majority agreement from eligible models, and a recent log-loss advantage over both benchmarks. The margin is 0.005 for reference rates and zero for crypto. Flat runs or stale prices also block calls. A failed model fit prevents an automatic signal. Virtual risk exits still apply.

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
- With a Higher call and at least 55% chance of rising, spend 20% of available virtual cash including the entry fee. Hold at most one long position with no leverage. Exit on a Lower call when the estimated chance of rising is 45% or less. An abstention leaves price-based exits active. A sale blocks another entry that UTC day.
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

Forex and metals use [Frankfurter's daily blended reference rates](https://frankfurter.dev/) for forecasts only. These rates may be revised and can differ from broker quotes. Their line charts show up to 1,500 published weekdays before the current UTC date. Each available weekday counts as one session. The app skips missing dates, flags delayed data and withholds a forecast if the last rate is more than five weekdays old. Check the date above the chart.

Forecasts and replays fetch data on a run or interaction and cache successful market responses for up to 15 minutes within each UTC day. **Refresh** requests fresh data. The laptop account worker runs separately on its own schedule.

On Community Cloud, uploaded data travels to the app server. Use public market data only. For private data, run locally. Application code processes uploads in memory, without writing them to disk or caching them across sessions. Keep local exports and credentials out of source control.

## Rolling forecasts

**Forecasts**, **Paper replay** and the private worker call the same daily model. Each forecast uses only the price history through its origin and the cross-market inputs eligible on each date. Identical data and market type give the same estimate. A change of source, revisions, missing data or less warm-up history can still change a reconstruction.

- At each origin, label the raw return over 1, 3 or 7 observed sessions as lower (-1), exactly flat (0) or higher (+1). Training, blend weights, calibration and the decision gate exclude targets ending on or after the forecast date. This purges unresolved outcomes and leaves one session of embargo. No test target enters its own forecast.
- Fit a six-feature price logit and three richer regularized direction logits on up to 180, 365 and 720 labeled sessions. Windows expand until full and then roll. The richer models use lagged returns, streaks, short-term autocorrelation, volatility, trend and distance from the moving average. Weekday, Friday, weekend and session-gap effects distinguish continuous crypto trading from weekday references. Context includes a lagged dollar move, rolling correlations and volatility interactions. Missing observations are neutralized at the training mean. Flat probability uses a smoothed class frequency, and the logistic direction model splits the remaining mass.
- **Repeat** predicts the last signed change, including a flat move. For probability scoring it uses earlier outcomes following that sign, shrunk with 20 observations of the training class mix. **Drift** uses half the recent mean log return over up to 60 sessions scaled by 21-session realized volatility and the square root of the horizon. Both are also ensemble candidates.
- Weights are proportional to exp(-0.5 times cumulative out-of-sample log loss divided by the horizon) over the last 90 eligible forecasts. The higher horizon discount reduces the influence of overlapping labels. Calibration uses five bands of higher minus lower probability. A Dirichlet update combines 40 parts current blend, 12 parts training class mix and past resolved class counts from the same band discounted by the horizon.
- **Abstain** suppresses forecast-driven paper orders. The highest directional probability must be at least 55%. The gate requires at least 18 resolved forecasts in the current volatility regime among the last 90 eligible observations. High volatility means the 14-session standard deviation exceeds the trailing 60-session measure. In that regime Astra must beat **both** Repeat and Drift on mean log loss, by more than 0.005 for forex and metals or more than zero for crypto and custom data. Three unchanged prices in succession also block calls. These settings are research assumptions.

### Context and data quality

The online model uses up to 1,500 daily rows. A short or unavailable warm-up page can leave less history. Daily crypto labels must be midnight UTC, contiguous and completed. FX and metals use weekday reference dates. Missing dates stay missing. **Data checks, revisions and cross-market inputs** shows gaps, stale sessions, flat runs, available sources and latest input dates. Delayed reference data disables current calls. The app rejects prolonged outages. No macro inputs are fetched for demos or uploads.

| Input | Source and meaning |
| --- | --- |
| Rates | [US Treasury daily rates](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics), 10-year yield and 10-year minus 2-year spread |
| Dollar strength | Equal-weight log change in EUR, GBP, JPY, CAD and CHF per USD from [Frankfurter](https://frankfurter.dev/). This basket has different weights from DXY. |
| Implied volatility | [Deribit](https://docs.deribit.com/) BTC DVOL by default. To substitute your own authorized equity VIX series, set the environment variable `ASTRA_VIX_CSV` to an absolute local CSV path with DATE and CLOSE columns (MM/DD/YYYY) before launching the private app. |
| Crypto funding pressure | Deribit BTC perpetual premium relative to BTC/USDC spot. USDC moves can affect this proxy. It does not measure actual funding payments, open interest or ETF flows. |

Source date D is eligible starting D+2 UTC. Treasury, the currency basket and local VIX may carry forward at most three more days. Both crypto series require the exact delayed observation. Inputs are cached by UTC date per process. An unavailable source can therefore remain missing until the next day or restart. Providers can revise history, and a conservative publication delay cannot reconstruct original releases.

On the laptop, `local/history.sqlite3` stores the first forecast per symbol, horizon, channel and observation date, and tracks changed quotes separately from provider switches. At startup and hourly while the launcher runs, the worker checks outstanding forecasts against subsequent prices from their original provider. Opening the market also checks it. The ledger preserves the first observed outcome even if later prices change. It cannot reconstruct missing forecasts while the computer is off. Dashboard and paper channels can share a date. Open **Reports → Issued forecasts** to filter and export the history. Public sessions never write to this file.

## Evaluating forecasts

The **Track record** shows up to 365 resolved forecasts for Astra and 180 for Auto select. Compare strategies over identical dates in **Reports**. **Past forecasts** exports the raw return, class, call, probabilities, decision reason and strategy diagnostics. These are reconstructions. Compare with the laptop ledger for predictions that were actually issued.

- All-row accuracy uses the most likely class, except for the raw Repeat rule. Call accuracy includes only explicit directions. Coverage shows how often a call was made. Compare the mean prediction and observed rise frequency in the 55%+ bucket separately.
- Lower three-class Brier (sum of squared errors, 0 to 2) and natural log loss are better. Calibration slope and ten-bin expected calibration error (ECE) evaluate a rise against all other outcomes. Ideal values are 1 and 0 respectively. Unidentified measures are blank.
- Three- and seven-session outcomes overlap. Two-sided, paired walk-forward log-loss tests use Newey-West autocorrelation-robust errors with at least twice the horizon minus one lag. Small samples or negligible variance suppress the p-value. P-values are exploratory and unadjusted for multiple comparisons. They do not measure profits.
- The after-cost comparison models one fixed-notional long or short position at a time. Crypto enters at the next open and exits at the target close. A series without opens enters at the following observation and then holds for the horizon. This is a delayed reference-price illustration. Each side assumes a 0.10% fee and 0.05% adverse slippage. Annualized Sharpe includes idle days, zero cash yield and no carry. **Paper replay** and the **Paper account** use the separate long-only risk rules described above.

Read the [CFTC advisory on trading bots](https://www.cftc.gov/PressRoom/PressReleases/8854-24). Historical tests cannot guarantee future returns.

## Model lab

Open **Model lab**, choose a public market and a horizon, then press **Compare models**. The lab shows a 90-session price chart and fits the alternatives on demand. It runs on the laptop and on Streamlit. It does not submit orders, change the primary forecast or write to the private forecast ledger. Uploaded files and demo prices stay outside this comparison.

- **Accuracy** uses the most likely of three outcomes on the same final 180 resolved forecast dates for every model. The separate calls column counts directions that passed the confidence and recent benchmark checks. Compare the hit rate on those dates with Repeat on those same dates. The main **Track record** can cover 365 forecasts, so its percentages can differ.
- **After costs** assumes one long or short at a time with USD 1,000 fixed notional per trade, 0.10% fee and 0.05% slippage on each side. Gross returns and costs are measured from the next open to the target close, or from the next reference to the reference one horizon later for close-only feeds. There is no reinvestment, borrowing charge or funding charge. Calls while already invested and calls with unresolved exits are excluded. These simulations differ from the private long-only account. Daily reference values cannot establish executable profit.
- **Latest estimates** shows probabilities and constrained stack weights. **Download comparison** includes three paired probability tests. The estimated calibration error (ECE) uses the frequency of a rise within each of ten equal-width bands of predicted Higher probability, weighted by band size.
- **Against Repeat** compares hit rates on the model's call dates. A paired circular bootstrap resamples 1,999 sets of contiguous blocks of at least seven sessions or twice the forecast horizon, whichever is greater. It keeps passes in the time series and recomputes the gap for each resample. The table shows a 95% percentile interval and a two-sided p-value based on centered draws. Fewer than 30 calls, fewer than 10 different hit outcomes, differences in fewer than five time blocks, or unstable resamples suppress the interval and p-value. These are exploratory tests with no adjustment for multiple comparisons.
- **Model audit** traces valid probabilities, missing inputs, the 55% threshold, benchmark screening and final uncertainty checks. Only Astra applies the additional reliability and uncertainty checks in this comparison. The lab also counts raw directions and separately labels every resolved opportunity by whether a long, short or neither would clear both fills. These retrospective labels are excluded from every fit. Comparing the first and last 90 origins can reveal changes in class balance or log loss. **Download dated audit** includes losses, gates and model weights for each evaluated date.

### Experimental models

The primary model still refits daily. Each alternative refits once at the first observed session of each month, using up to 720 training rows. Training targets must finish strictly before that session. All other dates in the month use their own features and that fixed fit. The fitted scaler uses the training window only. Missing feature values map to its mean. Binary models learn up versus all other outcomes, then split the remaining probability according to the smoothed historical fraction of unchanged prices among non-rises.

| Comparison | What to check |
| --- | --- |
| Price control and EMA | Two regularized logistic regressions. The control uses returns, streaks, volatility, trend and calendar effects. The second adds the volatility-scaled log distance to the 8-session exponential moving average and the gap between the 8- and 21-session averages. |
| Trees | [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html), [LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html) and [CatBoost](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier) use the same inputs as EMA. Each uses 32 shallow trees with fixed seeds and one CPU thread. |
| LSTM | A small recurrent neural network trained from scratch in NumPy with eight consecutive observations, six memory units and 32 Adam updates. Unlabeled prices between training and forecasting keep each input sequence continuous. |
| EMA + sentiment | The [Alternative.me Crypto Fear & Greed Index](https://alternative.me/crypto/fear-and-greed-index/) is a Bitcoin sentiment proxy that includes market behavior. All six crypto markets use the same proxy, shifted forward two UTC days. Missing dates stay missing. This comparison uses no headline feed. Check it against EMA for the same crypto market and dates. |

For separate offline research, `sentiment.load_sentiment_csv(path, symbol)` accepts an absolute local CSV path with columns `symbol,published_at,sentiment`. Use one score between −1 and +1 per symbol and UTC date, with a public release timestamp including its time zone. Pass the returned series to `model_lab.run_lab` as `sentiment`. The adapter applies the same two-day delay. The public app never reads this file.

### Ensemble learning

The lab pool contains Astra, Repeat, Drift, EMA, the four tree methods, a regularized eight-step LSTM and two context variants. The LSTM adds a 0.001 L2 gradient penalty to non-bias weights. The original LSTM, price control and sentiment variant remain independent comparisons. A missing sentiment observation or fewer than 60 eligible earlier observations in a monthly training window triggers an EMA fallback. The paired sentiment test omits those fallback dates. If boosting libraries fail to load, the UI labels the smaller pool.

The two context variants keep the EMA logistic and shallow Random Forest settings fixed while adding realized volatility, drawdown, trend and volatility interactions, lagged turnover and illiquidity when volume exists, and available publication-delayed macro and basis inputs. Features are standardized within each monthly training fold. Public-data feature matrices and unchanged monthly fits are cached in bounded memory. Revised inputs invalidate affected entries.

**Constrained stack** is the main lab experiment. At each origin it minimizes the mean negative log of the mixture probability of the actual outcome on the last 60 out-of-sample forecasts ending strictly before the origin. Each member has a weight between zero and 50%, and weights sum to one. Equal warm-up weights apply before 60 examples exist. The evaluation and its 90-session gate history have complete warm-up. No row can supply its own training outcome. The three controls use the same member pool.

1. **Equal blend** gives each member the same share.
2. **Adaptive blend** scores the last 60 outcomes that finished before each forecast. Each observation loses half its influence after 30 sessions. Weights are proportional to exp(−0.5 × weighted log loss sum / horizon).
3. **Regime blend** doubles the influence of prior results with matching volatility and trend, then normalizes the total influence to the same size as the adaptive blend. A log gap between EMA 8 and EMA 21 greater than one trailing 14-session standard deviation of log returns indicates a rising trend. A gap below minus one indicates a falling trend. The rest are labeled range.

These are historical reconstructions. No model wins a permanent place in the primary forecast by ranking first on a single past sample.

## Deploy on Streamlit Community Cloud

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that has administrative access to the repository.
2. Choose **Create app** and select deployment from GitHub. Set the repository to `Maurizo77/astra-market`, the branch to `main` and the entry point to `app.py`.
3. In **Advanced settings**, use Python 3.14. Forecasting needs no credentials. To enable customer accounts, configure the private PostgreSQL connection as described in [the customer guide](CUSTOMER.md). Select **Deploy**.
4. Check the latest closed date, Track record tab and Paper replay after the build. If market data is inaccessible in the hosting region, try a CSV or the labeled forecast demo. Public deployments use `app.py` directly, which never starts the private worker.

Keep the repository and deployed app public only if all source files are intended for public access. Changes pushed to the connected branch update the deployed app. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).
