"""
PaperTrader must respect the per-trade risk limit when it is given one.

PaperTrader runs paper mode (main.py), every backtest (backtest.py) and the
dashboard's manual buys, which call _buy directly and may add to an open
position.
"""

import unittest
from datetime import datetime, timezone

from paper_trader import PaperTrader
from strategies.base_strategy import StrategySignal

PRICE = 50000.0


def make_trader(**limits):
    return PaperTrader(
        initial_usdt=1000.0,
        fee_rate=0.0,
        slippage=0.0,
        enable_database=False,
        enable_csv_logging=False,
        **limits,
    )


def bullish(stop_loss=0.0, position_size=0.35):
    return StrategySignal(
        direction="bullish",
        price=PRICE,
        confidence=0.9,
        timestamp=datetime.now(timezone.utc),
        strategy_name="test",
        stop_loss=stop_loss,
        position_size=position_size,
    )


LIMITS = dict(max_position_risk_pct=0.01, max_position_size=0.35)


class TestPaperTraderRiskLimit(unittest.TestCase):

    def test_wide_stop_shrinks_new_position_to_one_percent_risk(self):
        trader = make_trader(**LIMITS)
        trade = trader.handle_signal(bullish(stop_loss=47500.0))  # 5% stop
        self.assertIsNotNone(trade)
        self.assertAlmostEqual(trader.open_position.amount, 200.0 / PRICE, places=10)

    def test_stop_above_entry_places_no_trade(self):
        trader = make_trader(**LIMITS)
        self.assertIsNone(trader.handle_signal(bullish(stop_loss=51000.0)))
        self.assertIsNone(trader.open_position)
        self.assertEqual(trader.usdt_balance, 1000.0)

    def test_requested_size_capped_at_max_position_size(self):
        trader = make_trader(**LIMITS)
        trader.handle_signal(bullish(stop_loss=49990.0, position_size=0.9))
        self.assertAlmostEqual(trader.open_position.amount, 350.0 / PRICE, places=10)

    def test_without_limits_behaviour_is_unchanged(self):
        trader = make_trader()
        trader.handle_signal(bullish(stop_loss=47500.0))
        self.assertAlmostEqual(trader.open_position.amount, 350.0 / PRICE, places=10)

    def test_manual_scale_in_keeps_whole_position_within_risk_limit(self):
        trader = make_trader(**LIMITS)
        # Open 30% with the default 2% stop: cost 300, risk 6 of 1000
        trader.handle_signal(bullish(stop_loss=0.0, position_size=0.30))
        self.assertAlmostEqual(trader.open_position.amount, 300.0 / PRICE, places=10)

        # Dashboard-style add of 35% of the remaining 700 USDT (245) would make
        # cost 545 (risk 10.9); only 200 more fits under 10.
        trader._buy(PRICE, 0.35, bullish(stop_loss=0.0, position_size=0.35))

        pos = trader.open_position
        self.assertAlmostEqual(pos.amount * pos.entry_price, 500.0, places=6)
        risk = pos.amount * (pos.entry_price - pos.stop_loss)
        self.assertLessEqual(risk, 10.0 + 1e-9)

    def test_scale_in_refused_when_no_risk_budget_left(self):
        trader = make_trader(**LIMITS)
        trader.handle_signal(bullish(stop_loss=47500.0))  # fills the 1% budget
        before = trader.open_position.amount
        self.assertIsNone(trader._buy(PRICE, 0.2, bullish(stop_loss=47500.0)))
        self.assertEqual(trader.open_position.amount, before)


if __name__ == "__main__":
    unittest.main()
