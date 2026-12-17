"""Forecast-only markets with one published reference rate per session."""

from dataclasses import dataclass

import pandas as pd

import fx_rates
from forecast import MIN_BARS
from market_data import MarketDataError, _today


@dataclass(frozen=True)
class ReferenceMarket:
    symbol: str
    title: str
    digits: int = 5
    metal: bool = False

    @property
    def pair(self):
        return self.symbol.replace("-", "/")

    @property
    def unit(self):
        base, quote = self.symbol.split("-")
        return "USD per troy ounce" if self.metal else f"{quote} per {base}"

    def display(self, value):
        return f"{value:,.{self.digits}f} {self.symbol.split('-')[1]}"


FOREX = (
    ReferenceMarket("EUR-USD", "Euro / US dollar"),
    ReferenceMarket("GBP-USD", "British pound / US dollar"),
    ReferenceMarket("USD-JPY", "US dollar / Japanese yen", 3),
    ReferenceMarket("USD-CHF", "US dollar / Swiss franc"),
    ReferenceMarket("USD-CAD", "US dollar / Canadian dollar"),
    ReferenceMarket("AUD-USD", "Australian dollar / US dollar"),
    ReferenceMarket("NZD-USD", "New Zealand dollar / US dollar"),
    ReferenceMarket("EUR-GBP", "Euro / British pound"),
    ReferenceMarket("EUR-JPY", "Euro / Japanese yen", 3),
    ReferenceMarket("GBP-JPY", "British pound / Japanese yen", 3),
    ReferenceMarket("USD-NGN", "US dollar / Nigerian naira", 2),
)
METALS = (
    ReferenceMarket("XAU-USD", "Gold", 2, metal=True),
    ReferenceMarket("XAG-USD", "Silver", 3, metal=True),
    ReferenceMarket("XPT-USD", "Platinum", 2, metal=True),
    ReferenceMarket("XPD-USD", "Palladium", 2, metal=True),
)
REFERENCES = {market.symbol: market for market in (*FOREX, *METALS)}


def load_reference(symbol: str) -> tuple[pd.DataFrame, str]:
    """Reject stale or incomplete series before caching or forecasting."""
    if symbol not in REFERENCES:
        raise MarketDataError("Choose an available forex pair or metal.")
    bars, provider = fx_rates.fetch_fx(symbol)
    dates = bars.index
    if len(bars) < MIN_BARS:
        raise MarketDataError(f"At least {MIN_BARS} weekday reference rates are required.")
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise MarketDataError("The provider returned conflicting dates.")
    if dates[-1] < _today() - pd.offsets.BDay(5):
        raise MarketDataError(f"The latest rate is out of date ({dates[-1]:%d %b %Y}).")
    # Allow short holiday gaps. A prolonged outage would distort session returns.
    weekdays = pd.bdate_range(dates[0], dates[-1])
    if len(bars) < 0.9 * len(weekdays) or dates.diff().max() > pd.Timedelta(days=10):
        raise MarketDataError("Too many weekday rates are missing.")
    if bars.close.tail(10).nunique() == 1:
        raise MarketDataError("The last ten rates are identical. Check the data source.")
    return bars, provider
