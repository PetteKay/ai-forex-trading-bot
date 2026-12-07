"""
Stock screener: picks which of the broker's stock CFDs reach the AI desk each cycle.

Scanning every listed stock each minute with five LLM agents is not workable, so this
module shortlists. It decides WHICH stocks are worth the desk's attention. It does not
predict direction and makes no profit claim; the desk, the ML gate and the risk gates
still decide whether to trade.

What it filters on, and why (see the PR notes for sources):
  * liquidity, from daily tick volume   - thin stocks have wide spreads and bad fills
  * spread as % of price                - cost: a stock whose spread eats the ATR cannot pay
  * hourly ATR as % of price            - needs enough movement to reach a target, but not so
                                          much that the stop is unsafe to size
  * price floor                         - no penny stocks
  * trend strength (|20-day return| / daily volatility) - a mild preference for stocks that
    are moving, because trend following has documented support across markets. The
    evidence is mixed (volatility scaling explains much of it), so this only orders the
    shortlist; it never forces a trade.

Pure functions (rank_candidates) hold the logic so it is testable without MT5.
"""

from __future__ import annotations

import logging
import time as _time
from dataclasses import dataclass

import strategy.asset_class as ac

log = logging.getLogger("StockScreener")


@dataclass
class Candidate:
    symbol: str
    price: float
    spread_pct: float        # spread as % of price
    atr_pct: float           # hourly ATR as % of price
    avg_volume: float        # mean daily tick volume
    trend_strength: float    # |20d return| / daily volatility
    score: float = 0.0


def rank_candidates(rows: list[dict], cfg, top_n: int | None = None,
                    exclude: set[str] | None = None) -> list[Candidate]:
    """Filter and rank raw rows. Each row needs: symbol, price, spread_pct, atr_pct,
    avg_volume, trend_strength. Returns the best `top_n`, best first."""
    exclude = {e.upper() for e in (exclude or set())}
    top_n = int(top_n if top_n is not None else getattr(cfg, "STOCK_SHORTLIST_SIZE", 10))
    max_sp  = float(getattr(cfg, "STOCK_MAX_SPREAD_PCT", 0.15))
    min_atr = float(getattr(cfg, "STOCK_MIN_ATR_PCT", 0.20))
    max_atr = float(getattr(cfg, "STOCK_MAX_ATR_PCT", 3.0))
    min_px  = float(getattr(cfg, "STOCK_MIN_PRICE", 5.0))

    kept: list[Candidate] = []
    for r in rows:
        try:
            c = Candidate(symbol=r["symbol"], price=float(r["price"]),
                          spread_pct=float(r["spread_pct"]), atr_pct=float(r["atr_pct"]),
                          avg_volume=float(r["avg_volume"]),
                          trend_strength=float(r["trend_strength"]))
        except (KeyError, TypeError, ValueError):
            continue
        if ac._base(c.symbol) in exclude or c.symbol.upper() in exclude:
            continue
        if c.price < min_px or c.price <= 0:
            continue
        if c.spread_pct <= 0 or c.spread_pct > max_sp:       # 0 = no quote: unusable
            continue
        if not (min_atr <= c.atr_pct <= max_atr):
            continue
        if c.avg_volume <= 0:
            continue
        # A spread that is a large share of one ATR cannot be paid back by a normal move.
        if c.spread_pct > 0.25 * c.atr_pct:
            continue
        kept.append(c)
    if not kept:
        return []

    # Percentile-rank liquidity and trend so the two scales are comparable.
    def pct_rank(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = [0.0] * len(vals)
        n = max(1, len(vals) - 1)
        for rank, i in enumerate(order):
            out[i] = rank / n
        return out

    liq = pct_rank([c.avg_volume for c in kept])
    trd = pct_rank([c.trend_strength for c in kept])
    cost = pct_rank([-c.spread_pct / c.atr_pct for c in kept])   # cheaper vs its movement = higher
    for i, c in enumerate(kept):
        c.score = 0.45 * liq[i] + 0.30 * cost[i] + 0.25 * trd[i]
    kept.sort(key=lambda c: c.score, reverse=True)
    return kept[:max(0, top_n)]


class StockScreener:
    """Caches the shortlist and refreshes it every STOCK_SCREEN_INTERVAL_MIN minutes."""

    def __init__(self, cfg, mt5_module, bridge):
        self._cfg = cfg
        self._mt5 = mt5_module
        self._bridge = bridge                  # mt5_bridge (get_candles)
        self._cache: list[str] = []
        self._cached_at = 0.0
        self._universe: list[str] = []
        self._universe_at = 0.0

    # ── universe ──────────────────────────────────────────────────────────
    def universe(self, force: bool = False) -> list[str]:
        """Every stock CFD the broker lists (refreshed daily)."""
        if self._universe and not force and _time.time() - self._universe_at < 86400:
            return self._universe
        out: list[str] = []
        try:
            syms = self._mt5.symbols_get() or []
        except Exception as e:
            log.warning(f"symbols_get failed: {e}")
            syms = []
        for s in syms:
            try:
                if ac.from_path(getattr(s, "path", None)) != ac.STOCK:
                    continue
                if int(getattr(s, "trade_mode", 4)) != 4:      # 4 = SYMBOL_TRADE_MODE_FULL
                    continue
                out.append(s.name)
            except Exception:
                continue
        self._universe, self._universe_at = out, _time.time()
        ac.register_stocks(out)
        log.info(f"Stock universe: {len(out)} tradeable stock CFDs at this broker.")
        return out

    # ── one symbol -> one row ─────────────────────────────────────────────
    def _row(self, symbol: str) -> dict | None:
        mt5 = self._mt5
        info = mt5.symbol_info(symbol)
        if info is None:
            return None
        if not getattr(info, "visible", True):
            mt5.symbol_select(symbol, True)
        tick = mt5.symbol_info_tick(symbol)
        if tick is None or not tick.ask or not tick.bid or tick.ask <= tick.bid:
            return None
        mid = (tick.ask + tick.bid) / 2.0
        spread_pct = (tick.ask - tick.bid) / mid * 100.0
        d1 = self._bridge.get_candles(symbol, "D1", count=40)
        h1 = self._bridge.get_candles(symbol, "H1", count=40)
        if len(d1) < 25 or len(h1) < 20:
            return None
        rng = (h1["high"] - h1["low"]).iloc[-14:].mean()
        atr_pct = float(rng) / mid * 100.0
        rets = d1["close"].pct_change().dropna()
        vol = float(rets.iloc[-20:].std())
        move = abs(float(d1["close"].iloc[-1] / d1["close"].iloc[-21] - 1.0))
        trend = move / vol if vol > 0 else 0.0
        return {"symbol": symbol, "price": float(mid), "spread_pct": float(spread_pct),
                "atr_pct": atr_pct, "avg_volume": float(d1["volume"].iloc[-20:].mean()),
                "trend_strength": float(trend)}

    # ── shortlist ─────────────────────────────────────────────────────────
    def shortlist(self, exclude: set[str] | None = None, force: bool = False) -> list[str]:
        """Best stocks right now. Re-ranks when the cache is older than the interval."""
        every = float(getattr(self._cfg, "STOCK_SCREEN_INTERVAL_MIN", 30)) * 60.0
        if self._cache and not force and _time.time() - self._cached_at < every:
            return [s for s in self._cache if s.upper() not in {e.upper() for e in (exclude or set())}]
        uni = self.universe()
        cap = int(getattr(self._cfg, "STOCK_SCREEN_MAX_UNIVERSE", 400))
        rows: list[dict] = []
        t0 = _time.time()
        for sym in uni[:cap]:
            try:
                r = self._row(sym)
                if r:
                    rows.append(r)
            except Exception as e:                  # one bad symbol never stops the pass
                log.debug(f"[{sym}] screen skipped: {e}")
        ranked = rank_candidates(rows, self._cfg, exclude=None)
        self._cache = [c.symbol for c in ranked]
        self._cached_at = _time.time()
        log.info(f"Stock screen: {len(rows)}/{min(len(uni), cap)} usable -> shortlist "
                 f"{self._cache} ({_time.time() - t0:.1f}s)")
        ex = {e.upper() for e in (exclude or set())}
        return [s for s in self._cache if s.upper() not in ex]
