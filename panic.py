"""
Panic button for the bot itself. No MCP, no Claude needed.

    python panic.py            # asks you to type YES, then:
    python panic.py --yes      # no question
    python panic.py --stop     # also stop the bot process afterwards

What it does, in this order:
  1. PAUSES trading (the control file): neither bot.py nor the MCP server opens anything
     new. This is the same pause as MCP's pause_trading.
  2. CLOSES every open position that carries the bot's magic number.
       - bot.py running: it asks the bot to close each one (one trader per account),
         and waits for the bot to confirm.
       - bot.py not running: it closes them itself, holding the account lock.
  3. With --stop, asks a running bot to exit.

Resume later with MCP resume_trading, or by clearing "paused" in the control file.
The daily-loss kill switch is separate and is NOT cleared by this.
"""
from __future__ import annotations

import argparse
import sys


def panic(mt5b, bot_control, magic: int, stop: bool = False, wait: float = 45.0) -> dict:
    """Pause, then close everything of ours. Dependencies are passed in so this can be
    tested without MT5. Returns {"paused", "found", "closed", "failed", "by", "stopped"}."""
    bot_control.set_paused(True)
    out = {"paused": True, "found": 0, "closed": [], "failed": [], "by": None, "stopped": False}

    positions = mt5b.get_all_open_positions(magic)
    out["found"] = len(positions)
    st = bot_control.bot_state()

    if st["running"]:
        inst = st["instance"]
        out["by"] = f"bot.py {inst}"
        for p in positions:
            bot_control.request_close(inst, p["ticket"])
        for p in positions:
            t = p["ticket"]
            done = bot_control.wait_for(
                lambda s, t=t: s.get("instance") == inst and str(t) in (s.get("closes") or {}),
                wait)
            res = (done or {}).get("closes", {}).get(str(t))
            (out["closed"] if res == "closed" else out["failed"]).append(t)
        if stop:
            bot_control.request_stop(inst)
            out["stopped"] = True
        return out

    out["by"] = "panic.py (no bot running)"
    with bot_control.account_lock().hold() as mine:
        if not mine:
            out["failed"] = [p["ticket"] for p in positions]
            out["error"] = "The account is busy (a bot is starting or another process is trading)."
            return out
        for p in positions:
            ok = mt5b.close_position(p["ticket"], p["symbol"], p["volume"], p["type"], magic=magic)
            (out["closed"] if ok else out["failed"]).append(p["ticket"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pause trading and close every open bot position.")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--stop", action="store_true", help="also stop the bot process")
    a = ap.parse_args(argv)

    import bot_control
    import config
    import mt5_bridge as mt5b

    if not a.yes:
        if input("This pauses trading and CLOSES ALL open bot positions. Type YES: ").strip() != "YES":
            print("Cancelled. Nothing changed.")
            return 1
    if not mt5b.connect():
        # still pause, so nothing new opens, but say plainly that positions were not touched
        bot_control.set_paused(True)
        print("Could not connect to MT5. Trading is PAUSED, but positions were NOT closed.")
        return 2
    try:
        res = panic(mt5b, bot_control, config.MAGIC_NUMBER, stop=a.stop)
    finally:
        mt5b.disconnect()
    print(f"Paused. Found {res['found']} position(s); closed {len(res['closed'])}, "
          f"failed {len(res['failed'])} (by {res['by']}).")
    if res.get("error"):
        print(res["error"])
    if res["failed"]:
        print("NOT closed:", res["failed"], "- close them in MT5 now.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
