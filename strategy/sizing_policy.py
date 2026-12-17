"""
Sizing policy shared by bot.py and mcp_server.py, so the two cannot drift apart.

  active_equity       the share of the account the bot is allowed to work with
  kelly_to_size_mult  turns a fractional-Kelly stake into a multiplier for compute_lot
  check_reward_risk   the take-profit : stop-loss gate and the edge-over-break-even gate

Why kelly_to_size_mult exists (verified in the code, not assumed):
  In SIZING_MODE "risk_pct", compute_lot risks  equity x RISK_PER_TRADE_PCT x size_mult.
  bot.py used to cap size_mult at the fractional-Kelly STAKE (about 0.05-0.10 for a
  0.6 win probability at 1:1.67). That is a share of the bankroll, not a share of the
  risk budget, so on top of the 0.5% budget it would have cut real risk to ~0.03-0.05%
  of equity and pushed most trades below the broker minimum lot. Kelly's stake at these
  odds is many times RISK_PER_TRADE_PCT, so the sensible role for Kelly here is a cap:
  it only bites when the edge is thin enough that Kelly asks for LESS than the budget.
"""

from __future__ import annotations


def active_equity(equity: float, cfg) -> float:
    """equity x ACTIVE_CAPITAL_PCT/100. Never above the real equity (values over 100 are
    ignored), never below 0."""
    pct = float(getattr(cfg, "ACTIVE_CAPITAL_PCT", 100.0) or 100.0)
    pct = min(max(pct, 0.0), 100.0)
    return max(0.0, float(equity)) * pct / 100.0


def capital_fraction(cfg) -> float:
    """ACTIVE_CAPITAL_PCT as a fraction in (0, 1]."""
    pct = float(getattr(cfg, "ACTIVE_CAPITAL_PCT", 100.0) or 100.0)
    return min(max(pct, 1.0), 100.0) / 100.0


def kelly_to_size_mult(frac_k: float, cfg) -> float:
    """Size multiplier implied by a fractional-Kelly stake `frac_k` (a fraction of equity).

    "fixed" mode keeps the old behaviour (the stake itself is the multiplier).
    "risk_pct" mode caps the risk budget: min(1, stake / RISK_PER_TRADE_PCT)."""
    if getattr(cfg, "SIZING_MODE", "fixed") != "risk_pct":
        return frac_k
    budget = float(getattr(cfg, "RISK_PER_TRADE_PCT", 0.5)) / 100.0
    if budget <= 0:
        return 0.0
    return max(0.0, min(1.0, frac_k / budget))


def breakeven_win_rate(reward_risk: float) -> float:
    """Win rate at which a strategy with this take-profit : stop-loss ratio breaks even,
    before costs: 1 / (1 + R:R)."""
    return 1.0 / (1.0 + reward_risk) if reward_risk > 0 else 1.0


def check_reward_risk(tp_mult: float, sl_mult: float, cfg,
                      win_prob: float | None = None) -> tuple[bool, str]:
    """Gate on the planned trade geometry. Returns (ok, reason).

    1. R:R = tp_mult / sl_mult must be at least MIN_REWARD_RISK.
    2. When an ML win probability is given it must beat the break-even win rate for that
       R:R by MIN_EDGE_MARGIN (costs make real break-even 1-3 points higher).
    Both only ever block a trade; neither changes any size.
    """
    if sl_mult <= 0 or tp_mult <= 0:
        return False, f"invalid stop/target multiples (SL {sl_mult}, TP {tp_mult})"
    rr = tp_mult / sl_mult
    min_rr = float(getattr(cfg, "MIN_REWARD_RISK", 0.0) or 0.0)
    if rr < min_rr:
        return False, f"reward:risk {rr:.2f} is below the minimum {min_rr:.2f}"
    if win_prob is not None:
        margin = float(getattr(cfg, "MIN_EDGE_MARGIN", 0.0) or 0.0)
        need = breakeven_win_rate(rr) + margin
        if win_prob < need:
            return False, (f"win probability {win_prob:.3f} is below break-even "
                           f"{breakeven_win_rate(rr):.3f} + margin {margin:.3f} at R:R {rr:.2f}")
    return True, ""


def open_heat_pct(positions: list[dict], active_eq: float, cfg, mt5_module, bridge) -> float:
    """Stop-risk still at stake across open positions, as % of active equity.

    Uses the distance from the CURRENT price to the stop (a trailed stop that has locked
    in profit counts as 0). A position with no stop counts as the emergency loss cap, so
    an unprotected position can never look free. A position that cannot be priced counts
    at the per-trade risk (conservative). Shared by bot.py and the MCP server."""
    if active_eq <= 0 or not positions:
        return 0.0
    total = 0.0
    fallback = active_eq * float(getattr(cfg, "MAX_POSITION_LOSS_PCT", 1.0)) / 100.0
    per_trade = active_eq * float(getattr(cfg, "RISK_PER_TRADE_PCT", 0.5)) / 100.0
    for p in positions:
        try:
            sl = float(p.get("sl") or 0.0)
            if sl <= 0:
                total += fallback
                continue
            tk = mt5_module.symbol_info_tick(p["symbol"])
            cur = (tk.bid if p["type"] == "BUY" else tk.ask) if tk else float(p["price"])
            if (p["type"] == "BUY" and sl >= cur) or (p["type"] == "SELL" and sl <= cur):
                continue                       # stop already beyond the market: no risk left
            total += bridge.get_risk_usd(p["symbol"], cur, sl, float(p["volume"]))
        except Exception:
            total += per_trade
    return total / active_eq * 100.0


def heat_allows(open_heat_pct: float, new_risk_usd: float, active_eq: float, cfg) -> tuple[bool, str]:
    """Exact post-sizing portfolio-heat check (works for fixed and risk_pct sizing).

    The governor checks heat before the lot is known; this checks again with the real
    lot and stop. Same limit (MAX_PORTFOLIO_HEAT_PCT), so it only ever tightens."""
    cap = getattr(cfg, "MAX_PORTFOLIO_HEAT_PCT", None)
    if cap is None or active_eq <= 0:
        return True, ""
    new_pct = max(0.0, float(new_risk_usd)) / float(active_eq) * 100.0
    total = float(open_heat_pct) + new_pct
    if total > float(cap) + 1e-9:
        return False, (f"Portfolio heat {total:.2f}% (open {open_heat_pct:.2f}% + this trade "
                       f"{new_pct:.2f}%) would exceed the {float(cap):.2f}% cap.")
    return True, ""
