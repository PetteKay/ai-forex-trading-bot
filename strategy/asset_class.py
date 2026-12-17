"""
Asset-class detection: FOREX, METAL, INDEX, CRYPTO, STOCK or OTHER.

Broker symbol names differ, so the broker's own category path comes first (MT5 puts
symbols in folders like "Stocks\\US\\NVDA" or "Forex\\Majors\\EURUSD"). Names are the
fallback. Symbols the stock screener has found are registered explicitly, so a stock
is never mistaken for a currency pair because of its name.
"""

from __future__ import annotations

FOREX, METAL, INDEX, CRYPTO, STOCK, OTHER = "FOREX", "METAL", "INDEX", "CRYPTO", "STOCK", "OTHER"

_CCY = {
    "USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK", "PLN",
    "CZK", "HUF", "TRY", "ZAR", "MXN", "SGD", "HKD", "CNH", "CNY", "ILS", "THB", "RUB",
}
_METALS   = ("XAU", "XAG", "XPT", "XPD", "GOLD", "SILVER")
_INDICES  = {"US30", "US500", "US100", "NAS100", "SPX500", "GER40", "GER30", "DAX40", "UK100",
             "FRA40", "JPN225", "AUS200", "HK50", "EU50", "USTEC", "DJ30", "SP500", "NDX100"}
_CRYPTO   = ("BTC", "ETH", "LTC", "XRP", "SOL", "DOGE", "ADA", "BNB")
_STOCK_PATH_HINTS  = ("stock", "share", "equit")
_FOREX_PATH_HINTS  = ("forex", "fx")
_METAL_PATH_HINTS  = ("metal", "gold", "silver")
_INDEX_PATH_HINTS  = ("indic", "index")
_CRYPTO_PATH_HINTS = ("crypto",)

_registered_stocks: set[str] = set()


def _base(symbol: str) -> str:
    """Strip a broker suffix: 'EURUSD.r' -> 'EURUSD', 'NVDA.US' -> 'NVDA'."""
    return symbol.upper().split(".")[0].split("#")[0]


def register_stocks(symbols) -> None:
    """Remember symbols the screener identified as stocks."""
    _registered_stocks.update(_base(s) for s in symbols)


def clear_registry() -> None:
    _registered_stocks.clear()


def from_path(path: str | None) -> str | None:
    """Classify from an MT5 category path, or None if the path says nothing."""
    p = (path or "").lower()
    if not p:
        return None
    if any(h in p for h in _STOCK_PATH_HINTS):
        return STOCK
    if any(h in p for h in _CRYPTO_PATH_HINTS):
        return CRYPTO
    if any(h in p for h in _METAL_PATH_HINTS):
        return METAL
    if any(h in p for h in _INDEX_PATH_HINTS):
        return INDEX
    if any(h in p for h in _FOREX_PATH_HINTS):
        return FOREX
    return None


def classify(symbol: str, info=None) -> str:
    """Asset class of `symbol`. `info` is an MT5 symbol_info (optional, for its path)."""
    base = _base(symbol)
    if base in _registered_stocks:
        return STOCK
    by_path = from_path(getattr(info, "path", None)) if info is not None else None
    if by_path:
        return by_path
    if base.startswith(_METALS):
        return METAL
    if base in _INDICES:
        return INDEX
    if base.startswith(_CRYPTO) and base.endswith(("USD", "USDT", "EUR")):
        return CRYPTO
    if len(base) == 6 and base[:3] in _CCY and base[3:] in _CCY:
        return FOREX
    return OTHER


def is_stock(symbol: str, info=None) -> bool:
    return classify(symbol, info) == STOCK
