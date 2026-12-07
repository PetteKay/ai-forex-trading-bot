"""
US stock-market hours and live-feed detection for stock CFDs.

Two independent checks, because each fails in a different way:

  session_state(now)   the regular US session, 09:30-16:00 America/New_York on weekdays
                       (handles daylight saving; does NOT know exchange holidays).
  feed_is_live(...)    compares the stock's last M15 bar with a reference symbol's
                       (a forex pair). A closed exchange, a holiday or a halted feed
                       leaves the stock's last bar hours behind. This is what makes the
                       holiday case safe without a holiday table.

A stock is tradeable only when BOTH say so.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timezone

try:                                     # zoneinfo needs the tzdata package on Windows
    from zoneinfo import ZoneInfo
    _NY = ZoneInfo("America/New_York")
except Exception:                        # pragma: no cover - fail closed
    _NY = None

OPEN_T  = time(9, 30)
CLOSE_T = time(16, 0)


@dataclass(frozen=True)
class SessionState:
    is_open: bool
    minutes_since_open: float      # 0 when closed
    minutes_to_close: float        # 0 when closed
    et_date: str                   # New York calendar date, 'YYYY-MM-DD' ('' if unknown)


_CLOSED = SessionState(False, 0.0, 0.0, "")


def session_state(now_utc: datetime | None = None) -> SessionState:
    """State of the regular US cash session at `now_utc` (default: now). Fails closed
    (reports closed) if the time-zone database is missing."""
    if _NY is None:
        return _CLOSED
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    et = now_utc.astimezone(_NY)
    date_s = et.strftime("%Y-%m-%d")
    if et.weekday() >= 5:
        return SessionState(False, 0.0, 0.0, date_s)
    open_dt  = et.replace(hour=OPEN_T.hour,  minute=OPEN_T.minute,  second=0, microsecond=0)
    close_dt = et.replace(hour=CLOSE_T.hour, minute=CLOSE_T.minute, second=0, microsecond=0)
    if not (open_dt <= et < close_dt):
        return SessionState(False, 0.0, 0.0, date_s)
    return SessionState(True,
                        (et - open_dt).total_seconds() / 60.0,
                        (close_dt - et).total_seconds() / 60.0,
                        date_s)


def new_entries_allowed(cfg, state: SessionState | None = None) -> tuple[bool, str]:
    """May a NEW stock position be opened now? (open + not in the opening or closing buffer)"""
    st = state or session_state()
    if not st.is_open:
        return False, "US stock market is closed"
    after_open = float(getattr(cfg, "STOCK_NO_ENTRY_AFTER_OPEN_MIN", 20))
    before_close = float(getattr(cfg, "STOCK_NO_ENTRY_BEFORE_CLOSE_MIN", 60))
    if st.minutes_since_open < after_open:
        return False, f"first {after_open:.0f} min after the open (wide spreads, erratic prints)"
    if st.minutes_to_close <= before_close:
        return False, f"last {before_close:.0f} min before the close (positions are flattened first)"
    return True, ""


def must_flatten(cfg, opened_et_date: str | None, state: SessionState | None = None) -> tuple[bool, str]:
    """Must an open stock position be closed now?

    Yes when the session is open and either the close is near, or the position was
    opened on an earlier New York date (carried over: the bot was off, or a close failed).
    Never True while the market is closed: nothing can be done then."""
    st = state or session_state()
    if not st.is_open:
        return False, ""
    flat_min = float(getattr(cfg, "STOCK_FLATTEN_BEFORE_CLOSE_MIN", 15))
    if st.minutes_to_close <= flat_min:
        return True, f"{st.minutes_to_close:.0f} min to the US close — stock positions are intraday only"
    if opened_et_date and st.et_date and opened_et_date < st.et_date:
        return True, "carried over from an earlier day — stock positions are intraday only"
    return False, ""


def et_date_of(ts_utc: datetime | None) -> str | None:
    """New York calendar date of a UTC datetime (for the 'opened on' check)."""
    if _NY is None or ts_utc is None:
        return None
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=timezone.utc)
    return ts_utc.astimezone(_NY).strftime("%Y-%m-%d")


def feed_is_live(stock_last_bar_time, reference_last_bar_time, max_lag_min: float = 30.0) -> bool:
    """True when the stock's newest M15 bar is within `max_lag_min` of the reference
    symbol's newest M15 bar. Both times are in the broker's own timebase, so no
    time-zone conversion is needed. Anything missing -> False (fail closed)."""
    try:
        if stock_last_bar_time is None or reference_last_bar_time is None:
            return False
        lag = (_to_ts(reference_last_bar_time) - _to_ts(stock_last_bar_time)) / 60.0
        return -max_lag_min <= lag <= max_lag_min
    except Exception:
        return False


def _to_ts(t) -> float:
    if hasattr(t, "timestamp"):
        return float(t.timestamp())
    return float(t)
