"""Keyless cross-market inputs. The index is the first eligible UTC day.

Use a conservative delay, never a backward fill. Dates are publication
assumptions, not a point-in-time archive of later revisions. Raw data stays
in memory. No broker account, exchange credentials or application secrets.
"""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from market_data import _today


_DAYS = 2350
_DAY = pd.Timedelta(days=1)
_BASKET = ("EUR", "GBP", "JPY", "CAD", "CHF")
_DERIBIT = "https://www.deribit.com/api/v2/public/"
_TREASURY = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"


def _get(url, **params):
    try:
        response = requests.get(url, params=params, timeout=(3, 7), allow_redirects=False)
    except requests.ConnectionError:
        # A transient DNS/reset error should not drop an entire day of context.
        response = requests.get(url, params=params, timeout=(2, 5), allow_redirects=False)
    if response.status_code != 200:
        raise ValueError("Missing public history")
    return response


def _csv(data, columns):
    frame = pd.read_csv(data, usecols=columns)
    frame.index = pd.to_datetime(frame.pop(columns[0]), format="%m/%d/%Y")
    return frame


def _yields(year):
    source = _get(
        f"{_TREASURY}daily-treasury-rates.csv/{year}/all",
        type="daily_treasury_yield_curve", field_tdr_date_value=year, page="", _format="csv",
    )
    rates = _csv(BytesIO(source.content), ["Date", "10 Yr", "2 Yr"]).astype(float)
    if not (rates.index.year == year).all():
        raise ValueError("Wrong Treasury year")
    return pd.DataFrame({"yield_10y": rates["10 Yr"], "yield_curve": rates["10 Yr"] - rates["2 Yr"]})


def _dollar(start, stop):
    rows = _get(
        "https://api.frankfurter.dev/v2/rates", base="USD", quotes=",".join(_BASKET),
        **{"from": start.date().isoformat(), "to": (stop - _DAY).date().isoformat()},
    ).json()
    frame = pd.DataFrame(rows)
    if not frame["base"].eq("USD").all() or set(frame["quote"]) != set(_BASKET):
        raise ValueError("Unexpected dollar basket")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    prices = frame.pivot(index="date", columns="quote", values="rate").astype(float).sort_index()
    prices = prices.loc[prices.index.dayofweek < 5]
    # Keep the same weights on every date. Never treat the remaining currencies
    # as a new basket when one cross is missing, or jump across a long outage.
    level = np.log(prices.where(prices > 0)).mean(axis=1, skipna=False)
    change = level.diff().where(level.index.diff() <= 4 * _DAY)
    return change.to_frame("dollar_return")


def _deribit(method, start, stop, **params):
    result = _get(
        _DERIBIT + method, start_timestamp=start.value // 1_000_000,
        end_timestamp=stop.value // 1_000_000 - 1, resolution="1D", **params,
    ).json()
    if result.get("testnet") or "error" in result:
        raise ValueError("Unexpected Deribit response")
    return result["result"]


def _dvol(start, stop):
    rows = _deribit("get_volatility_index_data", start, stop, currency="BTC")["data"]
    raw = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])
    raw.index = pd.to_datetime(raw.pop("timestamp"), unit="ms")
    if not raw.index.equals(raw.index.normalize()):
        raise ValueError("Unexpected DVOL daily boundary")
    raw = raw.loc[(raw.index >= start) & (raw.index < stop)]
    return raw[["close"]].rename(columns={"close": "implied_vol"})


def _licensed_vix(path):
    # Only a deliberately configured private installation can use its own
    # licensed equity-index CSV. Never request or redistribute the Cboe feed.
    path = Path(path)
    if not path.is_absolute() or path.suffix.lower() != ".csv" or not path.is_file():
        raise ValueError("Expected a local .csv")
    return _csv(path, ["DATE", "CLOSE"]).rename(columns={"CLOSE": "implied_vol"})


def _bitcoin_leg(symbol, start, stop):
    raw = _deribit("get_tradingview_chart_data", start, stop, instrument_name=symbol)
    ticks = pd.to_datetime(raw["ticks"], unit="ms")
    if not ticks.is_unique or not ticks.equals(ticks.normalize() + pd.Timedelta(hours=8)):
        raise ValueError("Unaligned BTC session")
    # The Deribit daily bar opens at 08:00 UTC and finishes the following day
    # at 08:00. Delay to the following midnight before using either leg.
    data = pd.DataFrame({"price": raw["close"], "volume": raw["volume"]}, index=ticks).astype(float)
    data.index = data.index.normalize()
    return data.price.where((data.price > 0) & (data.volume > 0))


def _align(raw, days, max_age):
    """Index a source day D at D+2. Max age counts days since eligibility."""
    if raw.empty or raw.index.hasnans or not raw.index.is_unique:
        raise ValueError("Missing or duplicate context dates")
    raw = raw.astype(float).sort_index()
    raw = raw.replace([np.inf, -np.inf], np.nan)
    if "implied_vol" in raw:
        raw = raw.where(raw > 0)
    raw.index = raw.index + 2 * _DAY
    if max_age:
        return raw.reindex(days, method="ffill", tolerance=max_age * _DAY)
    return raw.reindex(days)


def fetch_context(crypto: bool) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Return a dense UTC-naive calendar and non-sensitive coverage notes.

    Join by exact date. Unavailable inputs are NaN. Treasury and the dollar
    basket keep the last released value up to three days over non-trading
    days. DVOL and BTC basis require the exact daily bar.
    """
    today = _today()
    days = pd.date_range(end=today - _DAY, periods=_DAYS, name="date")
    start, stop = days[0] - 10 * _DAY, today - 2 * _DAY
    vix = os.environ.get("ASTRA_VIX_CSV") if os.environ.get("ASTRA_LOCAL_PAPER") == "1" else None
    frame = pd.DataFrame(index=days)
    notes = [
        "Context dates show when inputs can be used. Each source date is delayed by two calendar days. "
        "Treasury, dollar basket and any local VIX values carry forward at most three more days. "
        "Historical values may be revised."
    ]
    errors = (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError, requests.RequestException)

    def collect(label, columns, tasks, max_age, basis=False):
        parts = []
        for job in tasks:
            try:
                result = job.result()
                if not result.empty:
                    parts.append(result)
            except errors:
                continue
        frame[list(columns)] = np.nan
        try:
            if basis:
                perp, spot = parts
                # Relative premium is a funding-pressure proxy. USDC deviations
                # also affect this spread. It is not an actual funding payment.
                raw = np.log(perp / spot).to_frame("btc_basis")
            else:
                raw = pd.concat(parts)
            aligned = _align(raw, days, max_age)
            frame[list(columns)] = aligned[list(columns)]
        except errors:
            pass
        valid = frame[list(columns)].notna().all(axis=1)
        status = "unavailable" if not valid.any() else f"{int(valid.sum()):,} days through {days[valid][-1]:%d %b %Y}"
        if valid.any() and not valid.iloc[-1]:
            status += " (latest missing)"
        if len(parts) < len(tasks) and valid.any():
            status += " (partial history)"
        notes.append(f"{label} · {status}")

    with ThreadPoolExecutor(max_workers=7) as pool:
        basket = pool.submit(_dollar, start, stop)
        if crypto:
            legs = [pool.submit(_bitcoin_leg, symbol, start, stop)
                    for symbol in ("BTC-PERPETUAL", "BTC_USDC")]
        if vix:
            vol = [pool.submit(_licensed_vix, vix)]
        else:
            # Deribit returns at most 1,000 daily DVOL observations per call.
            vol = [pool.submit(_dvol, day, min(day + 900 * _DAY, stop))
                   for day in pd.date_range(start, stop, freq="900D", inclusive="left")]
        yields = [pool.submit(_yields, year) for year in range((stop - _DAY).year, start.year - 1, -1)]
        collect("US Treasury 10Y and 10Y minus 2Y", ("yield_10y", "yield_curve"), yields, 3)
        collect("Frankfurter USD basket (EUR, GBP, JPY, CAD, CHF)", ("dollar_return",), [basket], 3)
        collect("Local VIX" if vix else "Deribit BTC implied volatility (DVOL)",
                ("implied_vol",), vol, 3 if vix else 0)
        if crypto:
            collect("Deribit BTC perpetual vs BTC/USDC spot (funding pressure proxy)",
                    ("btc_basis",), legs, 0, basis=True)
    return frame, tuple(notes)
