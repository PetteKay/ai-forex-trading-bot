"""
Tests for the second round: Codex review findings, idempotent orders, partial fills,
performance-decay monitor, and the panic button.

Run: python -m pytest tests/test_gap_fixes.py -v
"""
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests", "fake_mt5"))

import mt5_bridge as mb
import panic as panic_mod
from risk_governor import RiskGovernor
from strategy.decay_monitor import DecayMonitor
from strategy.sizing_policy import heat_allows


def gov():
    d = tempfile.mkdtemp()
    return RiskGovernor(starting_equity=10000.0, daily_loss_cap_pct=2.0, max_open_positions=5,
                        max_orders_per_day=10, max_drawdown_pct=10.0,
                        allowed_sessions=["LONDON"], state_path=os.path.join(d, "g.json"),
                        account_id="t")


class CodexFindings(unittest.TestCase):
    def test_zero_or_bad_equity_never_trips_kill_switch(self):
        for bad in (0.0, -5.0, float("nan"), None, "x"):
            g = gov()
            self.assertFalse(g.record_equity_check(bad), bad)
            self.assertFalse(g.status["kill_active"], bad)

    def test_real_loss_still_trips_after_a_bad_reading(self):
        g = gov()
        g.record_equity_check(0.0)
        self.assertTrue(g.record_equity_check(9790.0))        # -210 >= 200 cap

    def test_heat_allows_for_fixed_mode_orders(self):
        c = types.SimpleNamespace(MAX_PORTFOLIO_HEAT_PCT=3.0)
        self.assertTrue(heat_allows(2.0, 40.0, 5000.0, c)[0])       # 2% + 0.8%
        ok, why = heat_allows(2.5, 40.0, 5000.0, c)                  # 2.5% + 0.8% > 3%
        self.assertFalse(ok)
        self.assertIn("heat", why.lower())
        self.assertTrue(heat_allows(9.0, 99.0, 5000.0, types.SimpleNamespace(MAX_PORTFOLIO_HEAT_PCT=None))[0])
        self.assertTrue(heat_allows(9.0, 99.0, 0.0, c)[0])           # no equity data: no verdict

    def test_mcp_plan_honours_stocks_switch(self):
        import config
        import mcp_server
        src = open(os.path.join(ROOT, "mcp_server.py"), encoding="utf-8").read()
        self.assertIn("STOCKS_ENABLED", src)
        self.assertTrue(hasattr(mcp_server, "heat_allows"))
        self.assertTrue(hasattr(config, "STOCKS_ENABLED"))


class FakePos:
    def __init__(self, ticket, typ, vol=0.1):
        self.ticket, self.type, self.volume = ticket, typ, vol
        self.magic, self.price_open, self.sl, self.tp = 7, 1.1, 1.09, 1.12


class OrderIdempotency(unittest.TestCase):
    def run_order(self, results, positions_after, volume_in_result=None):
        """results: list of retcodes (None = no reply). Returns (return value, order_send calls)."""
        calls = []
        info = types.SimpleNamespace(visible=True, point=0.00001, digits=5, filling_mode=2,
                                     volume_min=0.01, volume_max=100, volume_step=0.01)
        tick = types.SimpleNamespace(ask=1.1002, bid=1.1000)
        seq = iter(results)
        state = {"after": False}

        def order_send(req):
            calls.append(req)
            rc = next(seq)
            if rc is None:
                state["after"] = True
                return None
            r = types.SimpleNamespace(retcode=rc, order=123)
            if volume_in_result is not None:
                r.volume = volume_in_result
            if rc in (10009, 10010):
                state["after"] = True
            elif rc in (10012, 10031, 10011):
                state["after"] = True            # the order did reach the broker
            return r

        def positions_get(symbol=None, **k):
            return tuple(positions_after) if state["after"] else ()

        with mock.patch.object(mb.mt5, "symbol_info", return_value=info), \
             mock.patch.object(mb.mt5, "symbol_info_tick", return_value=tick), \
             mock.patch.object(mb.mt5, "order_send", side_effect=order_send), \
             mock.patch.object(mb.mt5, "positions_get", side_effect=positions_get), \
             mock.patch.object(mb, "_detect_filling_mode", return_value=2), \
             mock.patch.object(mb.time, "sleep", lambda s: None):
            r = mb.place_order(symbol="EURUSD", direction="BUY", lot_size=0.10, sl_pips=100,
                               tp_pips=200, magic=7)
        return r, calls

    def test_timeout_but_filled_is_recovered_not_doubled(self):
        buy = mb.mt5.ORDER_TYPE_BUY
        r, calls = self.run_order([10012], [FakePos(555, buy)])
        self.assertEqual(r["ticket"], 555)
        self.assertTrue(r["recovered"])
        self.assertEqual(len(calls), 1)                  # exactly one order sent

    def test_no_reply_but_filled_is_recovered(self):
        buy = mb.mt5.ORDER_TYPE_BUY
        r, calls = self.run_order([None], [FakePos(556, buy)])
        self.assertEqual(r["ticket"], 556)
        self.assertEqual(len(calls), 1)

    def test_timeout_and_nothing_filled_is_a_failure(self):
        r, _ = self.run_order([10012], [])
        self.assertIsNone(r)

    def test_other_side_position_is_not_mistaken_for_ours(self):
        sell = mb.mt5.ORDER_TYPE_SELL
        r, _ = self.run_order([10012], [FakePos(557, sell)])
        self.assertIsNone(r)

    def test_requote_still_retries_normally(self):
        r, calls = self.run_order([10004, 10009], [])
        self.assertEqual(len(calls), 2)
        self.assertEqual(r["ticket"], 123)

    def test_partial_fill_reports_filled_volume(self):
        r, _ = self.run_order([10010], [], volume_in_result=0.04)
        self.assertEqual(r["volume"], 0.04)

    def test_full_fill_reports_requested_volume(self):
        r, _ = self.run_order([10009], [], volume_in_result=0.10)
        self.assertEqual(r["volume"], 0.10)
        r2, _ = self.run_order([10009], [])              # reply without a volume field
        self.assertEqual(r2["volume"], 0.10)


class Decay(unittest.TestCase):
    def test_needs_a_full_window(self):
        m = DecayMonitor(window=30)
        for _ in range(29):
            m.record(-10)
        self.assertFalse(m.status()["decayed"])
        self.assertEqual(m.size_mult(), 1.0)

    def test_steady_losses_trigger_and_halve(self):
        m = DecayMonitor(window=30, size_mult=0.5)
        for i in range(30):
            m.record(-10 + (i % 3))
        self.assertTrue(m.status()["decayed"])
        self.assertEqual(m.size_mult(), 0.5)

    def test_noise_around_zero_does_not_trigger(self):
        m = DecayMonitor(window=30)
        for i in range(30):
            m.record(10 if i % 2 else -10)
        self.assertFalse(m.status()["decayed"])

    def test_profitable_window_never_triggers(self):
        m = DecayMonitor(window=30)
        for i in range(30):
            m.record(5 + (i % 4))
        self.assertFalse(m.status()["decayed"])

    def test_recovers_when_window_recovers(self):
        m = DecayMonitor(window=30)
        for i in range(30):
            m.record(-10 + (i % 3))
        self.assertTrue(m.status()["decayed"])
        for i in range(30):
            m.record(8 + (i % 3))
        self.assertFalse(m.status()["decayed"])
        self.assertEqual(m.size_mult(), 1.0)

    def test_never_sizes_up_and_ignores_junk(self):
        m = DecayMonitor(size_mult=5.0)
        self.assertLessEqual(m.reduced, 1.0)
        m.record(float("nan")); m.record(None); m.record("x")
        self.assertEqual(m.status()["n"], 0)

    def test_all_identical_losses(self):
        m = DecayMonitor(window=30)
        for _ in range(30):
            m.record(-5)
        self.assertTrue(m.status()["decayed"])


class FakeControl:
    def __init__(self, running):
        self.running, self.paused, self.closes, self.stopped = running, False, [], False
        self.done = {}

    def set_paused(self, v):
        self.paused = v

    def bot_state(self):
        return {"running": self.running, "instance": "bot-1" if self.running else None}

    def request_close(self, inst, t):
        self.closes.append(t)
        self.done[str(t)] = "closed"

    def wait_for(self, pred, timeout):
        s = {"instance": "bot-1", "closes": dict(self.done)}
        return s if pred(s) else None

    def request_stop(self, inst):
        self.stopped = True

    @contextmanager
    def _hold(self):
        yield True

    def account_lock(self):
        return types.SimpleNamespace(hold=self._hold)


class FakeBridge:
    def __init__(self, positions, ok=True):
        self.positions, self.ok, self.closed = positions, ok, []

    def get_all_open_positions(self, magic):
        return list(self.positions)

    def close_position(self, ticket, symbol, volume, typ, magic=None):
        self.closed.append(ticket)
        return self.ok


POS = [{"ticket": 1, "symbol": "EURUSD", "volume": 0.1, "type": "BUY"},
       {"ticket": 2, "symbol": "NVDA", "volume": 1.0, "type": "SELL"}]


class Panic(unittest.TestCase):
    def test_bot_running_asks_the_bot_to_close_and_pauses(self):
        ctl, br = FakeControl(True), FakeBridge(POS)
        r = panic_mod.panic(br, ctl, 7)
        self.assertTrue(ctl.paused)
        self.assertEqual(sorted(ctl.closes), [1, 2])
        self.assertEqual(sorted(r["closed"]), [1, 2])
        self.assertEqual(br.closed, [])                  # never closes behind the bot's back
        self.assertFalse(ctl.stopped)

    def test_stop_flag_stops_the_bot(self):
        ctl = FakeControl(True)
        r = panic_mod.panic(FakeBridge(POS), ctl, 7, stop=True)
        self.assertTrue(ctl.stopped and r["stopped"])

    def test_no_bot_closes_directly(self):
        ctl, br = FakeControl(False), FakeBridge(POS)
        r = panic_mod.panic(br, ctl, 7)
        self.assertTrue(ctl.paused)
        self.assertEqual(br.closed, [1, 2])
        self.assertEqual(r["failed"], [])

    def test_failed_closes_are_reported(self):
        r = panic_mod.panic(FakeBridge(POS, ok=False), FakeControl(False), 7)
        self.assertEqual(sorted(r["failed"]), [1, 2])
        self.assertEqual(r["closed"], [])

    def test_nothing_open(self):
        r = panic_mod.panic(FakeBridge([]), FakeControl(False), 7)
        self.assertEqual((r["found"], r["closed"], r["failed"]), (0, [], []))


if __name__ == "__main__":
    unittest.main()
