"""
Correlation guard — blocks a new trade when a highly correlated pair already has
an open position in the same direction (duplicate economic exposure).

Shared by bot.py and mcp_server.py.
"""

# Pairs with correlation > 0.85 — verified: BIS 2022, FXNX 2026, Offbeat Forex
# Format: { symbol: [correlated_symbols_with_same_direction_risk] }
_CORR_GROUPS: dict[str, list[str]] = {
    # USD-positive pairs (all move together when USD strengthens)
    "USDCHF": ["USDCAD", "USDJPY"],
    "USDCAD": ["USDCHF", "USDJPY"],
    "USDJPY": ["USDCHF", "USDCAD"],
    # USD-negative pairs (EURUSD and GBPUSD are +0.85 correlated)
    "EURUSD": ["GBPUSD"],
    "GBPUSD": ["EURUSD"],
    # Commodity currencies (+0.90 correlated — never trade same direction)
    "AUDUSD": ["NZDUSD"],
    "NZDUSD": ["AUDUSD"],
    # Metals (+0.80 correlated)
    "XAUUSD": ["XAGUSD"],
    "XAGUSD": ["XAUUSD"],
    # Energy (+0.95 — treat as one instrument)
    "USOIL":  ["UKOIL"],
    "UKOIL":  ["USOIL"],
    # US Equity Indices (+0.85–0.90)
    "NAS100": ["SPX500", "US30"],
    "SPX500": ["NAS100", "US30"],
    "US30":   ["NAS100", "SPX500"],
    # Crypto (+0.88)
    "BTCUSD": ["ETHUSD"],
    "ETHUSD": ["BTCUSD"],
    # AUD/NZD JPY crosses (same commodity-currency driver)
    "AUDJPY": ["NZDJPY"],
    "NZDJPY": ["AUDJPY"],
}

# Pairs the repo's own config.py header lists as strongly INVERSE (EURUSD / USDCHF at
# -0.90): a BUY on one is the same bet as a SELL on the other, so the OPPOSITE direction
# is the duplicate. Other relationships (JPY crosses, GBP crosses, stocks) are covered
# by the data-driven check_dynamic_correlation() below rather than by a list of
# correlations nobody measured.
_INVERSE_GROUPS: dict[str, list[str]] = {
    "EURUSD": ["USDCHF"],
    "USDCHF": ["EURUSD"],
}


def _check_correlation(symbol: str, action: str, open_trades: dict) -> str | None:
    """
    Return the correlated open symbol if adding `symbol` in `action` direction
    would create duplicate economic exposure. Return None if clear.
    """
    # Strip broker suffix (.r / .pro / .a) — same normalisation the spread filter
    # uses. Without this the guard silently never matches on suffixed brokers.
    base = symbol.upper().split(".")[0]
    for peer in _CORR_GROUPS.get(base, []):
        for trade in open_trades.values():
            if trade.symbol.upper().startswith(peer.upper()) and trade.direction == action:
                return trade.symbol
    other = "SELL" if action == "BUY" else "BUY"
    for peer in _INVERSE_GROUPS.get(base, []):
        for trade in open_trades.values():
            if trade.symbol.upper().startswith(peer.upper()) and trade.direction == other:
                return trade.symbol
    return None


def check_dynamic_correlation(symbol: str, action: str, open_trades: dict,
                              get_returns, threshold: float = 0.85) -> str | None:
    """Live correlation guard for ANY symbol (the static groups cannot list every stock).

    get_returns(symbol) -> pandas Series of recent returns, or None if unavailable.
    Blocks when the candidate's returns correlate at least `threshold` with an open
    position in the SAME direction, or at most -threshold with one in the OPPOSITE
    direction (both are the same bet twice). Returns the offending open symbol, or None.
    A data failure never blocks (the static groups still apply)."""
    try:
        mine = get_returns(symbol)
    except Exception:
        return None
    if mine is None or len(mine) < 30:
        return None
    seen: set[str] = set()
    for trade in open_trades.values():
        peer = trade.symbol
        if peer in seen or peer.upper() == symbol.upper():
            continue
        seen.add(peer)
        try:
            theirs = get_returns(peer)
            if theirs is None or len(theirs) < 30:
                continue
            joined = mine.to_frame("a").join(theirs.to_frame("b"), how="inner").dropna()
            if len(joined) < 30:
                continue
            c = float(joined["a"].corr(joined["b"]))
        except Exception:
            continue
        if c != c:                         # NaN (constant series)
            continue
        if trade.direction == action and c >= threshold:
            return peer
        if trade.direction != action and c <= -threshold:
            return peer
    return None
