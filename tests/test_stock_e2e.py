"""
End-to-end: the REAL bot.run() loop for one tick, with a stock in the screener's
shortlist next to a forex pair. Checks stocks are scanned, traded and gated exactly as
designed, and that forex is never affected by the stock path.

Run: python -m pytest tests/test_stock_e2e.py -v
"""
import os
import sys
import types
import unittest
import logging
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import tick_harness  # noqa: E402
import strategy.asset_class as asset_class  # noqa: E402
import strategy.market_hours as market_hours  # noqa: E402
from strategy.stock_screener import StockScreener  # noqa: E402

logging.disable(logging.CRITICAL)
_orig_fake = tick_harness._fake_mt5_module


def _fake_with_ticks():
    m = _orig_fake()
    m.symbol_info_tick = lambda s: types.SimpleNamespace(bid=100.00, ask=100.03)
    return m


BASE = dict(STOCKS_ENABLED=True, STOCK_META_LABEL_MIN_PROB=0.0)


def run(extra=None, market_open=True, feed_live=True, shortlist=("NVDA",)):
    cfg_extra = dict(BASE)
    cfg_extra.update(extra or {})
    asset_class.clear_registry()
    asset_class.register_stocks(list(shortlist))
    ent = (True, "") if market_open else (False, "US stock market is closed")
    with mock.patch.object(tick_harness, "_fake_mt5_module", _fake_with_ticks), \
         mock.patch.object(StockScreener, "shortlist", lambda self, exclude=None, force=False: list(shortlist)), \
         mock.patch.object(market_hours, "new_entries_allowed", lambda cfg, state=None: ent), \
         mock.patch.object(market_hours, "feed_is_live", lambda *a, **k: feed_live):
        r = tick_harness.run_one_tick(n_symbols=1, latency=0, buy_every=1, desk_workers=1,
                                      cfg_extra=cfg_extra)
    asset_class.clear_registry()
    return r


class StockEndToEnd(unittest.TestCase):
    def test_stock_and_forex_trade_together(self):
        r = run()
        self.assertIsNone(r["error"], r["error"])
        self.assertIn("NVDA", r["orders"])
        self.assertIn("EURUSD", r["orders"])

    def test_market_closed_no_stock_forex_unaffected(self):
        r = run(market_open=False)
        self.assertIsNone(r["error"], r["error"])
        self.assertNotIn("NVDA", r["orders"])
        self.assertIn("EURUSD", r["orders"])

    def test_dead_feed_blocks_stock(self):
        r = run(feed_live=False)
        self.assertNotIn("NVDA", r["orders"])
        self.assertIn("EURUSD", r["orders"])

    def test_stocks_switched_off(self):
        r = run(extra={"STOCKS_ENABLED": False})
        self.assertNotIn("NVDA", r["orders"])
        self.assertIn("EURUSD", r["orders"])

    def test_stock_cap_zero_blocks_stock(self):
        r = run(extra={"STOCK_MAX_OPEN_POSITIONS": 0})
        self.assertNotIn("NVDA", r["orders"])
        self.assertIn("EURUSD", r["orders"])

    def test_wide_stock_spread_blocks_stock_only(self):
        r = run(extra={"STOCK_MAX_SPREAD_PCT": 0.001})
        self.assertNotIn("NVDA", r["orders"])
        self.assertIn("EURUSD", r["orders"])

    def test_heat_cap_blocks_new_risk(self):
        r = run(extra={"MAX_PORTFOLIO_HEAT_PCT": 0.1})        # one trade alone (0.5%) exceeds it
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["orders"], [])

    def test_reward_risk_gate_blocks_everything(self):
        r = run(extra={"MIN_REWARD_RISK": 99.0})
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["orders"], [])

    def test_stock_ml_threshold_is_separate(self):
        r = run(extra={"STOCK_META_LABEL_MIN_PROB": 1.01})    # impossible for stocks only
        self.assertNotIn("NVDA", r["orders"])
        self.assertIn("EURUSD", r["orders"])

    def test_screener_failure_never_stops_forex(self):
        def boom(self, exclude=None, force=False):
            raise RuntimeError("broker list unavailable")
        asset_class.clear_registry()
        with mock.patch.object(tick_harness, "_fake_mt5_module", _fake_with_ticks), \
             mock.patch.object(StockScreener, "shortlist", boom), \
             mock.patch.object(market_hours, "new_entries_allowed", lambda cfg, state=None: (True, "")):
            r = tick_harness.run_one_tick(n_symbols=1, latency=0, buy_every=1, desk_workers=1,
                                          cfg_extra=dict(BASE))
        self.assertIsNone(r["error"], r["error"])
        self.assertIn("EURUSD", r["orders"])


if __name__ == "__main__":
    unittest.main()
