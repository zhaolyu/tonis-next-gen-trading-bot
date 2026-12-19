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
