"""
Tests for risk.cap_position_fraction: the per-trade risk limit.

Contract: given the fraction of cash a strategy wants to spend on a long,
return the fraction actually spent, such that
  - it never exceeds what was asked, nor max_position_size,
  - losing at the stop costs at most max_risk_pct of the cash,
  - it is 0.0 when the trade can't be sized safely.
"""

import math
import random
import unittest

from risk import cap_position_fraction


class TestCapPositionFraction(unittest.TestCase):

    def test_keeps_requested_fraction_when_within_limits(self):
        # 20% in, 2.5% stop -> 0.5% of cash at risk, under the 1% limit
        self.assertAlmostEqual(
            cap_position_fraction(0.20, entry_price=100.0, stop_price=97.5,
                                  max_risk_pct=0.01, max_position_size=0.35),
            0.20,
        )

    def test_shrinks_fraction_to_risk_limit_when_stop_is_wide(self):
        # 35% in, 5% stop -> 1.75% at risk; capped to 0.01 / 0.05 = 20%
        self.assertAlmostEqual(
            cap_position_fraction(0.35, entry_price=100.0, stop_price=95.0,
                                  max_risk_pct=0.01, max_position_size=0.35),
            0.20,
        )

    def test_caps_fraction_at_max_position_size(self):
        self.assertAlmostEqual(
            cap_position_fraction(0.50, entry_price=100.0, stop_price=99.9,
                                  max_risk_pct=0.01, max_position_size=0.35),
            0.35,
        )

    def test_risk_limit_wins_over_min_position_size(self):
        # 15% stop allows only 0.01 / 0.15 = 6.67%, below a 10% minimum;
        # the risk limit is the safety rule, so the position shrinks.
        self.assertAlmostEqual(
            cap_position_fraction(0.10, entry_price=100.0, stop_price=85.0,
                                  max_risk_pct=0.01, max_position_size=0.35),
            0.01 / 0.15,
        )

    def test_refuses_trade_when_stop_is_not_below_entry(self):
        for stop in (100.0, 101.0):
            with self.subTest(stop=stop):
                self.assertEqual(
                    cap_position_fraction(0.20, entry_price=100.0, stop_price=stop,
                                          max_risk_pct=0.01, max_position_size=0.35),
                    0.0,
                )

    def test_refuses_trade_on_invalid_inputs(self):
        bad = [
            dict(fraction=float("nan")),
            dict(fraction=-0.1),
            dict(entry_price=0.0),
            dict(entry_price=float("inf")),
            dict(stop_price=float("nan")),
            dict(max_risk_pct=0.0),
            dict(max_risk_pct=float("nan")),
            dict(max_position_size=float("nan")),
        ]
        base = dict(fraction=0.20, entry_price=100.0, stop_price=97.5,
                    max_risk_pct=0.01, max_position_size=0.35)
        for override in bad:
            with self.subTest(**{k: str(v) for k, v in override.items()}):
                self.assertEqual(cap_position_fraction(**{**base, **override}), 0.0)

    def test_property_never_exceeds_any_limit(self):
        """Randomised check of the contract over many inputs (seeded, repeatable)."""
        rng = random.Random(20261219)
        for _ in range(20000):
            entry = rng.uniform(0.01, 200000.0)
            stop = entry * rng.uniform(-0.2, 1.2)  # includes invalid stops
            fraction = rng.uniform(-0.5, 1.5)
            max_risk = rng.uniform(0.0, 0.05)
            max_size = rng.uniform(0.0, 1.0)

            got = cap_position_fraction(fraction, entry, stop, max_risk, max_size)

            self.assertTrue(math.isfinite(got))
            self.assertGreaterEqual(got, 0.0)
            self.assertLessEqual(got, max(fraction, 0.0) + 1e-12)
            self.assertLessEqual(got, max_size + 1e-12)
            if got > 0:
                self.assertLess(stop, entry)
                risk = got * (entry - stop) / entry
                self.assertLessEqual(risk, max_risk + 1e-12)


if __name__ == "__main__":
    unittest.main()
