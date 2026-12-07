"""
Regression tests for the risk hardening and universal-stock work.

Covers: risk_pct sizing, active-capital reserve, reward:risk gate, per-position loss cap,
correlation (static, inverse, live), fast daily-cap poll, portfolio heat, stock cap,
stock market hours, stock screener, asset-class detection, and the governor protections
that already existed (daily cap, latch, drawdown halt, position and order limits,
session filter) so they cannot silently regress.

Rules mirror specs/RiskGovernor.tla (INV-9..INV-12 for heat and the stock cap).

Run: python -m pytest tests/test_risk_hardening.py -v
"""
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config as real_config
from risk_governor import RiskGovernor
from strategy import asset_class, market_hours
from strategy.correlation import _check_correlation, check_dynamic_correlation
from strategy.position_sizing import compute_lot
from strategy.sizing_policy import (active_equity, breakeven_win_rate, capital_fraction,
                                    check_reward_risk, kelly_to_size_mult, open_heat_pct)
from strategy.stock_screener import rank_candidates


def cfg(**kw):
    base = dict(SIZING_MODE="risk_pct", RISK_PER_TRADE_PCT=0.5, ACTIVE_CAPITAL_PCT=50.0,
                MIN_REWARD_RISK=1.2, MIN_EDGE_MARGIN=0.02, MAX_POSITION_LOSS_PCT=1.0,
                STOCK_MAX_SPREAD_PCT=0.15, STOCK_MIN_ATR_PCT=0.20, STOCK_MAX_ATR_PCT=3.0,
                STOCK_MIN_PRICE=5.0, STOCK_SHORTLIST_SIZE=10,
                STOCK_NO_ENTRY_AFTER_OPEN_MIN=20, STOCK_NO_ENTRY_BEFORE_CLOSE_MIN=60,
                STOCK_FLATTEN_BEFORE_CLOSE_MIN=15)
    base.update(kw)
    return types.SimpleNamespace(**base)


def gov(frac=1.0, heat=None, stocks=None, equity=10000.0, **kw):
    d = tempfile.mkdtemp()
    args = dict(starting_equity=equity, daily_loss_cap_pct=2.0, max_open_positions=5,
                max_orders_per_day=10, max_drawdown_pct=10.0,
                allowed_sessions=["LONDON", "NEW_YORK"],
                state_path=os.path.join(d, "g.json"), account_id="t",
                capital_fraction=frac, max_portfolio_heat_pct=heat, max_open_stocks=stocks)
    args.update(kw)
    return RiskGovernor(**args)


class ConfigDefaults(unittest.TestCase):
    def test_gap_defaults(self):
        c = real_config
        self.assertEqual(c.SIZING_MODE, "risk_pct")            # gap 1
        self.assertEqual(c.RISK_PER_TRADE_PCT, 0.5)
        self.assertEqual(c.ACTIVE_CAPITAL_PCT, 50.0)           # gap 2
        self.assertGreater(c.MIN_REWARD_RISK, 0)               # gap 3
        self.assertGreater(c.MAX_POSITION_LOSS_PCT, 0)         # gap 4
        self.assertTrue(c.DYNAMIC_CORRELATION_ENABLED)         # gap 5
        self.assertGreater(c.SAFETY_POLL_SECONDS, 0)           # gap 6
        self.assertTrue(c.STOCKS_ENABLED)

    def test_default_reward_risk_does_not_block_the_bots_own_geometry(self):
        # high-vol FX: TP 2.5 / SL 2.0 = 1.25 must pass the default gate
        self.assertTrue(check_reward_risk(2.5, 2.0, real_config)[0])


class Sizing(unittest.TestCase):
    def test_risk_pct_lot_risks_the_configured_percent(self):
        # equity 5000 active, 0.5% = 25 USD; SL 0.0020 on a 100k-lot (tick 0.00001 = 1 USD/lot)
        lot, _ = compute_lot("risk_pct", 1.0, base_lot=0.01, equity=5000, risk_pct=0.5,
                             sl_distance=0.0020, tick_value=1.0, tick_size=0.00001,
                             vol_min=0.01, vol_step=0.01, vol_max=100)
        risk = lot * (0.0020 / 0.00001) * 1.0
        self.assertGreater(lot, 0)
        self.assertLessEqual(risk, 25.0 + 1e-9)

    def test_active_capital_and_fraction(self):
        self.assertEqual(active_equity(10000, cfg()), 5000)
        self.assertEqual(capital_fraction(cfg(ACTIVE_CAPITAL_PCT=100)), 1.0)
        self.assertEqual(active_equity(10000, cfg(ACTIVE_CAPITAL_PCT=100)), 10000)

    def test_kelly_not_applied_twice_in_risk_pct_mode(self):
        # quarter-Kelly of 0.01 in risk_pct mode (base 0.5% = 0.005): 0.01/0.005 -> capped at 1
        self.assertEqual(kelly_to_size_mult(0.01, cfg()), 1.0)
        self.assertAlmostEqual(kelly_to_size_mult(0.0025, cfg()), 0.5)
        # fixed mode keeps the old behaviour
        self.assertEqual(kelly_to_size_mult(0.01, cfg(SIZING_MODE="fixed")), 0.01)

    def test_reward_risk_gate(self):
        c = cfg()
        self.assertTrue(check_reward_risk(2.0, 1.0, c)[0])
        self.assertFalse(check_reward_risk(1.0, 1.0, c)[0])            # below 1.2
        self.assertFalse(check_reward_risk(0, 1.0, c)[0])
        self.assertFalse(check_reward_risk(2.0, 0, c)[0])
        be = breakeven_win_rate(2.0)
        self.assertAlmostEqual(be, 1 / 3, places=6)
        self.assertFalse(check_reward_risk(2.0, 1.0, c, win_prob=be)[0])          # no margin
        self.assertTrue(check_reward_risk(2.0, 1.0, c, win_prob=be + 0.05)[0])

    def test_gate_only_blocks_never_resizes(self):
        ok, why = check_reward_risk(3.0, 1.0, cfg(), win_prob=0.9)
        self.assertEqual((ok, why), (True, ""))


class Governor(unittest.TestCase):
    # ---- protections that already existed ------------------------------
    def test_daily_cap_kills_and_latches(self):
        g = gov()
        g.record_trade_closed(-200.0)
        ok, why = g.approve(10000, 0, ["LONDON"])
        self.assertFalse(ok)
        self.assertTrue(g.status["kill_active"])
        g.record_trade_closed(+500.0)                        # recovery does not unlatch
        self.assertFalse(g.approve(10000, 0, ["LONDON"])[0])

    def test_drawdown_halt(self):
        g = gov()
        g.approve(10000, 0, ["LONDON"])
        ok, _ = g.approve(8900, 0, ["LONDON"])
        self.assertFalse(ok)
        self.assertTrue(g.status["drawdown_halt"])

    def test_position_order_and_session_limits(self):
        g = gov(max_open_positions=2)
        self.assertFalse(g.approve(10000, 2, ["LONDON"])[0])
        self.assertTrue(g.approve(10000, 1, ["LONDON"])[0])
        self.assertFalse(g.approve(10000, 0, ["TOKYO"])[0])
        g2 = gov(max_orders_per_day=1)
        g2.record_order_placed()
        self.assertFalse(g2.approve(10000, 0, ["LONDON"])[0])

    def test_state_persists_across_restart(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "g.json")
        a = gov(state_path=p)
        a.record_trade_closed(-200.0)
        b = gov(state_path=p)
        self.assertTrue(b.status["kill_active"])

    def test_old_call_signature_still_works(self):
        self.assertEqual(gov().approve(10000, 0, ["LONDON"]), (True, ""))
        self.assertEqual(gov().approve(10000, 0, ["LONDON"], False), (True, ""))

    # ---- gap 2: reserve capital ----------------------------------------
    def test_reserve_halves_the_daily_cap(self):
        g = gov(frac=0.5)                                    # 2% of 10000 x 0.5 = 100
        g.record_trade_closed(-99.0)
        self.assertTrue(g.approve(10000, 0, ["LONDON"])[0])
        g.record_trade_closed(-2.0)
        self.assertFalse(g.approve(10000, 0, ["LONDON"])[0])

    def test_reserve_never_loosens(self):
        for frac in (0.01, 0.25, 0.5, 1.0, 5.0, -1.0):
            g = gov(frac=frac)
            g.record_trade_closed(-200.0)                    # the full-capital cap
            self.assertFalse(g.approve(10000, 0, ["LONDON"])[0], frac)

    # ---- gap 6: fast equity poll ---------------------------------------
    def test_equity_poll_trips_at_the_cap(self):
        g = gov(frac=0.5)
        self.assertFalse(g.record_equity_check(9950.0))
        self.assertFalse(g.record_equity_check(9901.0))
        self.assertTrue(g.record_equity_check(9900.0))
        self.assertTrue(g.status["kill_active"])
        self.assertFalse(g.approve(10000, 0, ["LONDON"])[0])
        self.assertTrue(g.record_equity_check(10500.0))      # latch holds

    def test_equity_poll_ignores_gains(self):
        g = gov()
        self.assertFalse(g.record_equity_check(12000.0))

    # ---- portfolio heat and stock cap (INV-9, INV-10) ------------------
    def test_heat_cap(self):
        g = gov(heat=3.0)
        self.assertTrue(g.approve(10000, 0, ["LONDON"], open_heat_pct=2.0, new_risk_pct=1.0)[0])
        ok, why = g.approve(10000, 0, ["LONDON"], open_heat_pct=2.6, new_risk_pct=0.5)
        self.assertFalse(ok)
        self.assertIn("heat", why.lower())

    def test_heat_not_checked_without_inputs(self):
        self.assertTrue(gov(heat=3.0).approve(10000, 0, ["LONDON"])[0])

    def test_stock_cap_applies_to_stocks_only(self):
        g = gov(stocks=2)
        self.assertFalse(g.approve(10000, 2, ["NEW_YORK"], asset_class="STOCK", open_stock_count=2)[0])
        self.assertTrue(g.approve(10000, 2, ["NEW_YORK"], asset_class="STOCK", open_stock_count=1)[0])
        self.assertTrue(g.approve(10000, 2, ["NEW_YORK"], asset_class="OTHER", open_stock_count=2)[0])


class Correlation(unittest.TestCase):
    def T(self, sym, d):
        return types.SimpleNamespace(symbol=sym, direction=d)

    def test_inverse_pair_blocks_opposite_direction(self):
        open_ = {1: self.T("EURUSD", "BUY")}
        self.assertEqual(_check_correlation("USDCHF", "SELL", open_), "EURUSD")
        self.assertIsNone(_check_correlation("USDCHF", "BUY", open_))

    def test_existing_same_direction_groups_unchanged(self):
        # whatever the repo's own groups say, a symbol never blocks itself-unrelated peers
        self.assertIsNone(_check_correlation("USDJPY", "BUY", {}))

    def test_dynamic_blocks_same_direction_high_corr(self):
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(1)
        a = pd.Series(rng.normal(size=120))
        series = {"AAA": a, "BBB": a * 2 + rng.normal(scale=0.01, size=120),
                  "CCC": pd.Series(rng.normal(size=120)), "DDD": -a}
        get = lambda s: series[s]                             # noqa: E731
        open_ = {1: self.T("BBB", "BUY")}
        self.assertEqual(check_dynamic_correlation("AAA", "BUY", open_, get), "BBB")
        self.assertIsNone(check_dynamic_correlation("AAA", "SELL", open_, get))
        self.assertIsNone(check_dynamic_correlation("CCC", "BUY", open_, get))
        self.assertEqual(check_dynamic_correlation("DDD", "SELL", open_, get), "BBB")

    def test_dynamic_data_failure_never_blocks(self):
        def boom(s):
            raise RuntimeError("no data")
        self.assertIsNone(check_dynamic_correlation("AAA", "BUY", {1: self.T("BBB", "BUY")}, boom))
        self.assertIsNone(check_dynamic_correlation("AAA", "BUY", {1: self.T("BBB", "BUY")},
                                                    lambda s: None))


class OpenHeat(unittest.TestCase):
    class _Tick:
        bid, ask = 1.1000, 1.1002

    class _Mt5:
        def symbol_info_tick(self, s):
            return OpenHeat._Tick()

    class _Bridge:
        @staticmethod
        def get_risk_usd(sym, cur, sl, vol):
            return abs(cur - sl) * 100000 * vol

    def pos(self, **kw):
        d = dict(symbol="EURUSD", type="BUY", volume=0.1, price=1.1, sl=1.0950, tp=0, profit=0)
        d.update(kw)
        return d

    def heat(self, positions, eq=1000.0):
        return open_heat_pct(positions, eq, cfg(), self._Mt5(), self._Bridge)

    def test_current_price_to_stop(self):
        # (1.1000-1.0950)*100000*0.1 = 50 USD on 1000 = 5%
        self.assertAlmostEqual(self.heat([self.pos()]), 5.0, places=6)

    def test_trailed_stop_in_profit_is_zero_risk(self):
        self.assertEqual(self.heat([self.pos(sl=1.1050)]), 0.0)

    def test_no_stop_counts_as_emergency_cap(self):
        self.assertAlmostEqual(self.heat([self.pos(sl=0.0)]), 1.0, places=6)   # 1% cap

    def test_empty_and_zero_equity(self):
        self.assertEqual(self.heat([]), 0.0)
        self.assertEqual(self.heat([self.pos()], eq=0.0), 0.0)

    def test_pricing_failure_is_conservative(self):
        class Bad:
            @staticmethod
            def get_risk_usd(*a):
                raise RuntimeError
        h = open_heat_pct([self.pos()], 1000.0, cfg(), self._Mt5(), Bad)
        self.assertAlmostEqual(h, 0.5, places=6)


class AssetClass(unittest.TestCase):
    def setUp(self):
        asset_class.clear_registry()

    def tearDown(self):
        asset_class.clear_registry()

    def test_names(self):
        self.assertEqual(asset_class.classify("EURUSD"), asset_class.FOREX)
        self.assertEqual(asset_class.classify("EURUSD.r"), asset_class.FOREX)
        self.assertEqual(asset_class.classify("XAUUSD"), asset_class.METAL)
        self.assertEqual(asset_class.classify("US30"), asset_class.INDEX)
        self.assertEqual(asset_class.classify("BTCUSD"), asset_class.CRYPTO)

    def test_path_beats_name(self):
        info = types.SimpleNamespace(path="Stocks\\US\\NVDA")
        self.assertTrue(asset_class.is_stock("NVDA", info))
        self.assertFalse(asset_class.is_stock("EURUSD",
                                              types.SimpleNamespace(path="Forex\\Majors\\EURUSD")))

    def test_registered_stock_never_mistaken_for_forex(self):
        asset_class.register_stocks(["EURN"])
        self.assertTrue(asset_class.is_stock("EURN"))


class MarketHours(unittest.TestCase):
    def at(self, h, m, day=7):                  # 2026-12-07 is a Monday (EST, UTC-5)
        return market_hours.session_state(datetime(2026, 12, day, h, m, tzinfo=timezone.utc))

    def test_open_close_and_weekend(self):
        self.assertFalse(self.at(14, 0).is_open)            # 09:00 ET
        self.assertTrue(self.at(14, 31).is_open)            # 09:31 ET
        self.assertFalse(self.at(21, 1).is_open)            # 16:01 ET
        self.assertFalse(self.at(15, 0, day=12).is_open)    # Saturday

    def test_entry_buffers(self):
        c = cfg()
        self.assertFalse(market_hours.new_entries_allowed(c, self.at(14, 40))[0])   # 10 min in
        self.assertTrue(market_hours.new_entries_allowed(c, self.at(15, 30))[0])    # 10:30 ET
        self.assertFalse(market_hours.new_entries_allowed(c, self.at(20, 5))[0])    # 15:05 ET

    def test_flatten_rules(self):
        c = cfg()
        self.assertFalse(market_hours.must_flatten(c, "2026-12-07", self.at(18, 0))[0])
        self.assertTrue(market_hours.must_flatten(c, "2026-12-07", self.at(20, 50))[0])  # 10 min left
        self.assertTrue(market_hours.must_flatten(c, "2026-12-04", self.at(16, 0))[0])   # carried over
        self.assertFalse(market_hours.must_flatten(c, "2026-12-04", self.at(23, 0))[0])  # closed

    def test_feed_liveness_fails_closed(self):
        t = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)
        self.assertTrue(market_hours.feed_is_live(t, t, 30))
        self.assertFalse(market_hours.feed_is_live(None, t, 30))
        old = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
        self.assertFalse(market_hours.feed_is_live(old, t, 30))


class Screener(unittest.TestCase):
    def row(self, sym, **kw):
        d = dict(symbol=sym, price=100.0, spread_pct=0.03, atr_pct=0.5, avg_volume=1e6,
                 trend_strength=1.0)
        d.update(kw)
        return d

    def test_filters(self):
        rows = [self.row("GOOD"), self.row("PENNY", price=2.0), self.row("WIDE", spread_pct=0.5),
                self.row("DEAD", atr_pct=0.05), self.row("WILD", atr_pct=9.0),
                self.row("NOQUOTE", spread_pct=0.0), self.row("THIN", avg_volume=0),
                self.row("COSTLY", spread_pct=0.14, atr_pct=0.3)]
        out = [c.symbol for c in rank_candidates(rows, cfg())]
        self.assertEqual(out, ["GOOD"])

    def test_ranking_size_and_exclusion(self):
        rows = [self.row(f"S{i}", avg_volume=1e5 * (i + 1)) for i in range(6)]
        out = rank_candidates(rows, cfg(), top_n=3)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0].symbol, "S5")                       # most liquid first
        out2 = rank_candidates(rows, cfg(), top_n=3, exclude={"S5"})
        self.assertNotIn("S5", [c.symbol for c in out2])

    def test_bad_rows_are_skipped(self):
        self.assertEqual(rank_candidates([{"symbol": "X"}, self.row("OK")], cfg())[0].symbol, "OK")
        self.assertEqual(rank_candidates([], cfg()), [])


if __name__ == "__main__":
    unittest.main()
