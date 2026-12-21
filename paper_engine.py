"""Pure, single-position simulation. Each observation can produce at most one fill."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from math import isfinite
from numbers import Real


def _finite(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number.")
    return float(value)


@dataclass(frozen=True)
class Rules:
    """All settings are fractions. Allocation includes the fee on entry."""

    buy: float = 0.55
    sell: float = 0.45
    allocation: float = 0.20
    stop_loss: float = 0.03
    take_profit: float = 0.06
    daily_loss: float = 0.02
    fee: float = 0.001
    slippage: float = 0.0005

    def __post_init__(self):
        for name, value in vars(self).items():
            _finite(value, name)
        if not 0 <= self.sell < self.buy <= 1:
            raise ValueError("Require 0 ≤ sell < buy ≤ 1.")
        if not 0 < self.allocation <= 1:
            raise ValueError("Allocation must be positive and at most 100%.")
        if not (0 < self.stop_loss <= 1 and 0 < self.daily_loss <= 1 and self.take_profit > 0):
            raise ValueError("Risk limits must be positive and loss limits cannot exceed 100%.")
        if not (0 <= self.fee < 1 and 0 <= self.slippage < 1):
            raise ValueError("Fees and slippage must be nonnegative and below 100%.")


@dataclass(frozen=True)
class Account:
    cash: float = 1000.0
    qty: float = 0.0
    cost: float = 0.0
    entry: float = 0.0
    fees: float = 0.0
    realized: float = 0.0
    day: str = ""
    day_open: float = 1000.0
    locked: bool = False
    last_price: float = 0.0
    last_time: str = ""
    last_trade_day: str = ""

    def __post_init__(self):
        for name in ("cash", "qty", "cost", "entry", "fees", "day_open", "last_price"):
            if _finite(getattr(self, name), name) < 0:
                raise ValueError(f"{name} cannot be negative.")
        _finite(self.realized, "realized")
        _finite(self.equity, "equity")
        if (self.qty > 0) != (self.entry > 0) or (self.qty > 0) != (self.cost > 0):
            raise ValueError("Position size, entry price and cost basis must agree.")
        if not isinstance(self.locked, bool):
            raise ValueError("Account lock must be a boolean.")

    @property
    def equity(self) -> float:
        return self.cash + self.qty * self.last_price

    @property
    def unrealized(self) -> float:
        return self.qty * self.last_price - self.cost


@dataclass(frozen=True)
class Trade:
    time: str
    side: str
    price: float
    qty: float
    fee: float
    pnl: float
    reason: str


def step(
    account: Account,
    when: datetime,
    price: float,
    probability: float | None,
    rules: Rules = Rules(),
    *,
    allow_entry: bool = True,
    force_exit: bool = False,
    abstain: bool = False,
) -> tuple[Account, Trade | None, str]:
    """Mark one UTC quote and simulate a decision using only information supplied.

    Evaluate exits even when new entries are paused or a forecast is unavailable.
    Stops fill at the observed market price with adverse slippage, so gaps matter.
    """
    if not isinstance(when, datetime) or when.utcoffset() != timedelta(0):
        raise ValueError("Supply a timezone-aware UTC timestamp.")
    when = when.astimezone(timezone.utc)
    if account.last_time:
        previous = datetime.fromisoformat(account.last_time)
        if previous.utcoffset() != timedelta(0) or when <= previous:
            raise ValueError("Each quote must be newer than the last UTC observation.")
    price = _finite(price, "price")
    if price <= 0:
        raise ValueError("Price must be positive.")
    if probability is not None:
        probability = _finite(probability, "probability")
        if not 0 <= probability <= 1:
            raise ValueError("Probability must be between 0 and 1.")
    if not isinstance(allow_entry, bool) or not isinstance(force_exit, bool):
        raise ValueError("Entry and exit switches must be booleans.")

    stamp, day = when.isoformat(), when.date().isoformat()
    # Use the previous mark so a gap over midnight counts toward today's loss.
    new_day = day != account.day
    opening = account.equity if new_day else account.day_open
    floor = opening * (1 - rules.daily_loss)
    equity = account.cash + account.qty * price
    locked = (account.locked and not new_day) or equity <= floor
    marked = replace(account, last_time=stamp, last_price=price, day=day,
                     day_open=opening, locked=locked)

    if account.qty:
        if force_exit:
            reason = "Manual exit"
        elif locked:
            reason = "Daily loss limit"
        elif price <= account.entry * (1 - rules.stop_loss):
            reason = "Stop loss"
        elif price >= account.entry * (1 + rules.take_profit):
            reason = "Take profit"
        elif not abstain and probability is not None and probability <= rules.sell:
            reason = "Forecast exit"
        else:
            return marked, None, "Holding position"

        fill = price * (1 - rules.slippage)
        gross = account.qty * fill
        fee = gross * rules.fee
        proceeds = gross - fee
        pnl = proceeds - account.cost
        cash = account.cash + proceeds
        closed = replace(marked, cash=cash, qty=0.0, entry=0.0, cost=0.0,
                         fees=account.fees + fee, realized=account.realized + pnl,
                         last_trade_day=day, locked=locked or cash <= floor)
        return closed, Trade(stamp, "SELL", fill, account.qty, fee, pnl, reason), reason

    if force_exit:
        return marked, None, "No open position"
    if locked:
        return marked, None, "Daily loss limit"
    if not allow_entry:
        return marked, None, "Entries paused"
    if day == account.last_trade_day:
        return marked, None, "Waiting until next UTC day"
    if probability is None:
        return marked, None, "Waiting for forecast"
    if abstain:
        return marked, None, "Model abstained"
    if probability < rules.buy:
        return marked, None, "Below entry threshold"

    fill = price * (1 + rules.slippage)
    budget = account.cash * rules.allocation
    notional = budget / (1 + rules.fee)
    fee = notional * rules.fee
    qty = notional / fill
    if account.cash - budget + qty * price <= floor:
        return marked, None, "Entry costs would breach the daily loss limit"
    opened = replace(marked, cash=account.cash - budget, qty=qty, entry=fill,
                     cost=budget, fees=account.fees + fee, last_trade_day=day)
    reason = "Forecast entry"
    return opened, Trade(stamp, "BUY", fill, qty, fee, 0.0, reason), reason
