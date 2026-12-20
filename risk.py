"""
Per-trade risk limit for long entries.

Kept free of exchange and config imports so it can be tested on its own.
"""

import math


def cap_position_fraction(
    fraction: float,
    entry_price: float,
    stop_price: float,
    max_risk_pct: float,
    max_position_size: float,
) -> float:
    """
    Return the fraction of cash to spend on a long entry.

    The result is the requested fraction, shrunk so that:
      - it is at most max_position_size, and
      - selling at stop_price loses at most max_risk_pct of the cash.

    Returns 0.0 (no trade) when the trade can't be sized safely: a stop at or
    above entry, a non-positive risk limit, or any non-finite or negative input.

    Risk is measured at the stop price; fees, slippage and gaps through the
    stop are not included.
    """
    values = (fraction, entry_price, stop_price, max_risk_pct, max_position_size)
    if not all(math.isfinite(v) for v in values):
        return 0.0
    if fraction <= 0 or entry_price <= 0 or max_risk_pct <= 0 or max_position_size <= 0:
        return 0.0
    if stop_price >= entry_price:
        return 0.0

    stop_distance = (entry_price - stop_price) / entry_price
    return min(fraction, max_position_size, max_risk_pct / stop_distance)


def cap_scale_in_notional(
    requested_notional: float,
    existing_cost: float,
    stop_distance: float,
    equity: float,
    max_risk_pct: float,
) -> float:
    """
    Return how much to add (in quote currency) to an open long.

    stop_distance is the stop's distance below the position's average entry,
    as a fraction (0.02 = 2%), and is assumed to hold after the add. The add is
    shrunk so that the whole position's loss at the stop,
    (existing_cost + add) * stop_distance, is at most max_risk_pct of equity.

    Returns 0.0 when there is no room left or any input is invalid.
    """
    values = (requested_notional, existing_cost, stop_distance, equity, max_risk_pct)
    if not all(math.isfinite(v) for v in values):
        return 0.0
    if (requested_notional <= 0 or existing_cost < 0 or stop_distance <= 0
            or equity <= 0 or max_risk_pct <= 0):
        return 0.0

    budget = max_risk_pct * equity / stop_distance
    room = budget - existing_cost
    # Rounding can leave ~1e-14 of room after a position opened at the limit;
    # treat anything below a billionth of the budget as none, not a dust buy.
    if room <= budget * 1e-9:
        return 0.0
    return min(requested_notional, room)
