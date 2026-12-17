"""
Performance-decay monitor.

Watches the last N closed trades. When their mean P&L is negative AND statistically
distinguishable from zero at roughly the one-sided 10% level (t-statistic below a
limit), the monitor flags decay and the bot sizes new trades down. It never blocks
trading and it never sizes UP, so it can only make the bot safer. It clears itself when
the window recovers.

Why a t-test and not a rule of thumb: a short losing run is normal noise; a window whose
mean is reliably below zero is evidence the edge may have gone (market change, model
drift). The 30-trade window with t <= -1.3 matches the one-sided 10% critical value for
29 degrees of freedom (about 1.31). Scale-free, so USD P&L and R-multiples both work.
"""
from __future__ import annotations

import math
from collections import deque


class DecayMonitor:
    def __init__(self, window: int = 30, t_limit: float = -1.3, size_mult: float = 0.5,
                 min_trades: int | None = None):
        self.window = max(5, int(window))
        self.t_limit = float(t_limit)
        self.reduced = min(1.0, max(0.05, float(size_mult)))     # never above 1
        self.min_trades = int(min_trades) if min_trades else self.window
        self._x: deque[float] = deque(maxlen=self.window)

    def record(self, pnl: float) -> None:
        try:
            v = float(pnl)
        except (TypeError, ValueError):
            return
        if math.isfinite(v):
            self._x.append(v)

    def status(self) -> dict:
        n = len(self._x)
        if n < self.min_trades or n < 2:
            return {"n": n, "mean": 0.0, "t_stat": 0.0, "decayed": False}
        mean = sum(self._x) / n
        var = sum((x - mean) ** 2 for x in self._x) / (n - 1)
        if var <= 0:
            # every trade identical: decayed only if they are all losses
            return {"n": n, "mean": mean, "t_stat": float("-inf") if mean < 0 else 0.0,
                    "decayed": mean < 0}
        t = mean / math.sqrt(var / n)
        return {"n": n, "mean": mean, "t_stat": t, "decayed": mean < 0 and t <= self.t_limit}

    def size_mult(self) -> float:
        return self.reduced if self.status()["decayed"] else 1.0

    @classmethod
    def from_config(cls, cfg) -> "DecayMonitor":
        return cls(window=getattr(cfg, "DECAY_WINDOW_TRADES", 30),
                   t_limit=getattr(cfg, "DECAY_T_STAT_LIMIT", -1.3),
                   size_mult=getattr(cfg, "DECAY_SIZE_MULT", 0.5))
