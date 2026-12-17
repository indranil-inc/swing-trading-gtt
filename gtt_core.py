"""
gtt_core.py - Shared foundation for swing GTT tooling.
- IST clock and 4:00 PM IST settlement check.
- Strict CRLF JSON and text writers.
- NSE tick-size slabs and price snapping.
- ICICI Direct LTP-side and 0.25% / Rs. 0.10 separation guardrails.
- Buy and Sell GTT snapping helpers.
"""
import datetime
import json
import math
import re
from pathlib import Path
from typing import Any

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30), name="IST")
BASE_DIR = Path(__file__).resolve().parent


def now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)


def is_post_settlement(dt: datetime.datetime | None = None) -> bool:
    cur = dt or now_ist()
    if cur.weekday() >= 5:
        return True
    return cur.time() >= datetime.time(16, 0)


def nse_tick_size(price: float) -> float:
    """NSE Capital Market tick-size slabs."""
    if price < 250.0:
        return 0.01
    if price <= 1000.0:
        return 0.05
    if price <= 5000.0:
        return 0.10
    if price <= 10000.0:
        return 0.50
    if price <= 20000.0:
        return 1.00
    return 5.00


def snap_to_tick(price: float | None, tick: float | None = None, mode: str = "nearest") -> float | None:
    if price is None or not math.isfinite(price) or price <= 0:
        return None
    t = tick if tick is not None and tick > 0 else nse_tick_size(price)
    steps = price / t
    if mode == "up":
        snapped = math.ceil(steps - 1e-9) * t
    elif mode == "down":
        snapped = math.floor(steps + 1e-9) * t
    else:
        snapped = round(steps) * t
    return round(snapped, 2)


def enforce_ltp_trigger_rule(
    trigger: float,
    ltp: float | None,
    side: str,  # "TARGET_SELL" | "STOP_SELL" | "BUY"
    tick: float | None = None,
    min_pct: float = 0.0025,
    min_abs: float = 0.10,
) -> tuple[float, bool, str]:
    """
    ICICI Direct GTT rule:
    - Target/upside trigger must sit >= max(tick, min_abs, ltp * min_pct) ABOVE LTP.
    - Stop-loss / Buy trigger must sit >= max(tick, min_abs, ltp * min_pct) BELOW LTP.
    Returns (adjusted_trigger, was_adjusted, note).
    """
    t = tick if tick is not None and tick > 0 else nse_tick_size(ltp if ltp and ltp > 0 else trigger)
    snapped = snap_to_tick(trigger, t, "nearest")
    if snapped is None:
        return trigger, False, "invalid_trigger"
    if ltp is None or not math.isfinite(ltp) or ltp <= 0:
        return snapped, False, ""

    min_gap = max(t, min_abs, round(ltp * min_pct, 4))
    side_u = side.upper()

    if side_u == "TARGET_SELL":
        min_allowed = snap_to_tick(ltp + min_gap, t, "up")
        if min_allowed is not None and snapped < min_allowed:
            return (
                min_allowed,
                True,
                f"Target trigger bumped {snapped:.2f}->{min_allowed:.2f} (>=+{min_pct*100:.2f}% / Rs.{min_abs:.2f} above LTP {ltp:.2f})",
            )
    elif side_u in ("STOP_SELL", "BUY"):
        max_allowed = snap_to_tick(ltp - min_gap, t, "down")
        if max_allowed is not None and snapped > max_allowed:
            return (
                max_allowed,
                True,
                f"{side_u} trigger adjusted {snapped:.2f}->{max_allowed:.2f} (<=-{min_pct*100:.2f}% / Rs.{min_abs:.2f} below LTP {ltp:.2f})",
            )

    return snapped, False, ""


def snap_buy_gtt(
    raw_trigger: float,
    ltp: float | None = None,
    limit_mult: float = 1.0025,
    min_pct: float = 0.0025,
) -> tuple[float | None, float | None, str]:
    trig = snap_to_tick(raw_trigger, mode="nearest")
    if trig is None:
        return None, None, "invalid_trigger"
    trig, _, note = enforce_ltp_trigger_rule(trig, ltp, side="BUY", min_pct=min_pct)
    t = nse_tick_size(trig)
    lim_target = max(trig + t, trig * limit_mult)
    if ltp is not None and math.isfinite(ltp) and ltp > 0:
        ltp_cap = snap_to_tick(ltp * (1.0 - min_pct), t, "down")
        if ltp_cap is not None and ltp_cap > trig:
            lim_target = min(lim_target, ltp_cap)
    lim = snap_to_tick(lim_target, t, "up")
    if lim is not None and lim <= trig:
        lim = round(trig + t, 2)
    return trig, lim, note


def snap_sell_gtt(
    raw_trigger: float,
    ltp: float | None = None,
    side: str = "TARGET_SELL",
    limit_cushion_mult: float = 0.998,
) -> tuple[float | None, float | None, str]:
    trig = snap_to_tick(raw_trigger, mode="up" if side.upper() == "TARGET_SELL" else "down")
    if trig is None:
        return None, None, "invalid_trigger"
    trig, _, note = enforce_ltp_trigger_rule(trig, ltp, side=side)
    t = nse_tick_size(trig)
    lim = snap_to_tick(min(trig - t, trig * limit_cushion_mult), t, "down")
    if lim is not None and lim >= trig:
        lim = round(trig - t, 2)
    return trig, lim, note


def to_crlf_bytes(text: str) -> bytes:
    normalized = re.sub(r"\r\n|\r|\n", "\r\n", text)
    if not normalized.endswith("\r\n"):
        normalized += "\r\n"
    return normalized.encode("utf-8")


def write_json_crlf(path: Path | str, payload: dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    out_path.write_bytes(to_crlf_bytes(text))
    return out_path
