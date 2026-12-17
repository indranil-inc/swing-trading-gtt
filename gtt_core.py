"""
gtt_core.py - Shared Foundation for ICICI Direct GTT Swing System (v3.0.2)
- IST clock and 4:00 PM IST post-settlement check.
- NSE Capital Market tick-size slabs (NSE/CMTR/73927, monthly-locked to prior month-end close).
- ICICI Direct GTT trigger/limit snapping with >= max(Rs.0.10, 0.25% of LTP) separation.
- ICICI Direct plan-aware delivery cost calculator (default: MSAVER @ 0.29%/side).
- Shared split/dividend-adjusted OHLC helper with NaN-safe ratio backfill.
- Deterministic NIFTY 100 + Next 50 sector mapping (includes VAML, HINDZINC, TATACAP; legacy aliases retained).
- Strict Windows CRLF (\r\n) JSON writer.
"""
from __future__ import annotations

import datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import json
import math
from pathlib import Path
import re
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))

# Fallback sector map for NIFTY 100 constituents so sector caps work even if cache/state omits sector.
NIFTY100_SECTOR_MAP: dict[str, str] = {
    # Banking & Financial Services
    "HDFCBANK": "FINANCIALS", "ICICIBANK": "FINANCIALS", "SBIN": "FINANCIALS",
    "KOTAKBANK": "FINANCIALS", "AXISBANK": "FINANCIALS", "INDUSINDBK": "FINANCIALS",
    "BANKBARODA": "FINANCIALS", "PNB": "FINANCIALS", "CANBK": "FINANCIALS",
    "UNIONBANK": "FINANCIALS", "BAJFINANCE": "FINANCIALS", "BAJAJFINSV": "FINANCIALS",
    "BAJAJHLDNG": "FINANCIALS", "JIOFIN": "FINANCIALS", "SHRIRAMFIN": "FINANCIALS",
    "CHOLAFIN": "FINANCIALS", "MUTHOOTFIN": "FINANCIALS", "PFC": "FINANCIALS",
    "RECLTD": "FINANCIALS", "IRFC": "FINANCIALS", "SBILIFE": "FINANCIALS",
    "HDFCLIFE": "FINANCIALS", "ICICIPRULI": "FINANCIALS", "ICICIGI": "FINANCIALS",
    "SBICARD": "FINANCIALS", "HDFCAMC": "FINANCIALS", "LICI": "FINANCIALS",
    "BSE": "FINANCIALS", "TATACAP": "FINANCIALS",
    # IT Services
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT", "TECHM": "IT",
    "LTM": "IT", "LTIM": "IT",  # LTIM: legacy alias for LTM
    "NAUKRI": "IT",
    # Pharma & Healthcare
    "SUNPHARMA": "PHARMA", "DRREDDY": "PHARMA", "CIPLA": "PHARMA",
    "DIVISLAB": "PHARMA", "ZYDUSLIFE": "PHARMA", "TORNTPHARM": "PHARMA",
    "LUPIN": "PHARMA", "APOLLOHOSP": "PHARMA", "MAXHEALTH": "PHARMA",
    # Auto & Auto Ancillaries
    "MARUTI": "AUTO", "M&M": "AUTO", "TMPV": "AUTO", "TMCV": "AUTO",
    "TATAMOTORS": "AUTO",  # legacy alias for TMPV
    "BAJAJ-AUTO": "AUTO", "EICHERMOT": "AUTO", "HEROMOTOCO": "AUTO",
    "TVSMOTOR": "AUTO", "BOSCHLTD": "AUTO", "MOTHERSON": "AUTO", "HYUNDAI": "AUTO",
    # FMCG & Consumer
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "TATACONSUM": "FMCG", "GODREJCP": "FMCG", "DABUR": "FMCG", "MARICO": "FMCG",
    "COLPAL": "FMCG", "VBL": "FMCG", "UNITDSPR": "FMCG", "TITAN": "CONSUMER",
    "ASIANPAINT": "CONSUMER", "TRENT": "CONSUMER", "DMART": "CONSUMER",
    "HAVELLS": "CONSUMER", "PIDILITIND": "CONSUMER", "INDHOTEL": "CONSUMER",
    "ETERNAL": "CONSUMER", "ZOMATO": "CONSUMER",  # ZOMATO: legacy alias for ETERNAL
    "SWIGGY": "CONSUMER",
    # Energy, Oil, Gas & Power
    "RELIANCE": "ENERGY", "ONGC": "ENERGY", "BPCL": "ENERGY", "IOC": "ENERGY",
    "GAIL": "ENERGY", "COALINDIA": "ENERGY", "NTPC": "POWER", "POWERGRID": "POWER",
    "TATAPOWER": "POWER", "ADANIPOWER": "POWER", "ADANIGREEN": "POWER",
    "ADANIENSOL": "POWER", "JSWENERGY": "POWER", "NHPC": "POWER",
    # Capital Goods, Industrials & Defence
    "LT": "INDUSTRIALS", "ABB": "INDUSTRIALS", "SIEMENS": "INDUSTRIALS",
    "ENRIN": "INDUSTRIALS", "BEL": "INDUSTRIALS", "HAL": "INDUSTRIALS",
    "MAZDOCK": "INDUSTRIALS", "CGPOWER": "INDUSTRIALS", "CUMMINSIND": "INDUSTRIALS",
    "POWERINDIA": "INDUSTRIALS", "POLYCAB": "INDUSTRIALS", "SOLARINDS": "INDUSTRIALS",
    "BHEL": "INDUSTRIALS", "LODHA": "REALTY", "DLF": "REALTY",
    # Metals, Mining, Chemicals & Cement
    "TATASTEEL": "METALS", "JSWSTEEL": "METALS", "HINDALCO": "METALS",
    "HINDZINC": "METALS", "VEDL": "METALS",
    "VAML": "METALS",  # Vedanta Aluminium Metal Ltd (EQ series Jun 30, 2026)
    "JINDALSTEL": "METALS", "NMDC": "METALS", "SAIL": "METALS", "NATIONALUM": "METALS",
    "ULTRACEMCO": "CEMENT", "GRASIM": "CEMENT", "SHREECEM": "CEMENT",
    "AMBUJACEM": "CEMENT", "ACC": "CEMENT",
    "SRF": "CHEMICALS", "PIIND": "CHEMICALS",
    # Infra, Ports, Logistics, Telecom & Aviation
    "ADANIPORTS": "INFRA", "ADANIENT": "INFRA", "INDIGO": "INFRA",
    "IRCTC": "INFRA", "CONCOR": "INFRA", "GMRAIRPORT": "INFRA",
    "ATGL": "ENERGY",
    "BHARTIARTL": "TELECOM", "IDEA": "TELECOM",
    # Additional NIFTY Next 50 / Large-Cap coverage
    "MANKIND": "PHARMA", "AUROPHARMA": "PHARMA", "ALKEM": "PHARMA", "BIOCON": "PHARMA",
    "COFORGE": "IT", "PERSISTENT": "IT",
    "DIXON": "CONSUMER", "KALYANKJIL": "CONSUMER", "NYKAA": "CONSUMER",
    "OBEROIRLTY": "REALTY", "GODREJPROP": "REALTY", "PHOENIXLTD": "REALTY", "PRESTIGE": "REALTY",
    "SUPREMEIND": "INDUSTRIALS", "ASTRAL": "INDUSTRIALS",
    "IDFCFIRSTB": "FINANCIALS", "FEDERALBNK": "FINANCIALS", "AUBANK": "FINANCIALS",
    "YESBANK": "FINANCIALS", "BANDHANBNK": "FINANCIALS", "PAYTM": "FINANCIALS", "POLICYBZR": "FINANCIALS",
}

# ICICI Direct equity delivery brokerage rates (% per executed side, verified Dec 2026)
BROKERAGE_PLAN_RATES_PCT: dict[str, float] = {
    "MSAVER": 0.29,      # Default MoneySaver plan (no minimum brokerage)
    "IVALUE": 0.29,      # iValue plan delivery rate
    "PRIME_999": 0.22,
    "PRIME_4999": 0.10,
    "PRIME_9999": 0.07,
}
DEFAULT_BROKERAGE_PLAN = "MSAVER"

# Statutory NSE equity delivery charges (% of turnover) verified Dec 2026 (Finance Act 2026 unchanged for eq delivery)
STT_DELIVERY_PER_SIDE_PCT = 0.10
STAMP_DUTY_BUY_PCT = 0.015
NSE_TXN_AND_IPFT_PER_SIDE_PCT = 0.00307  # 0.00297% txn + 0.0001% IPFT
SEBI_TURNOVER_PER_SIDE_PCT = 0.0001
GST_RATE = 0.18
EST_DP_DEBIT_INR = 23.60  # Rs.20 + 18% GST per sell ISIN per day


def calc_delivery_roundtrip_pct(plan: str = DEFAULT_BROKERAGE_PLAN) -> float:
    """Exact round-trip equity delivery friction (% of position value, excluding flat DP debit)."""
    plan_key = str(plan or DEFAULT_BROKERAGE_PLAN).strip().upper()
    brok_side = BROKERAGE_PLAN_RATES_PCT.get(plan_key, BROKERAGE_PLAN_RATES_PCT[DEFAULT_BROKERAGE_PLAN])
    brok_rt = brok_side * 2.0
    stt_rt = STT_DELIVERY_PER_SIDE_PCT * 2.0
    stamp_buy = STAMP_DUTY_BUY_PCT
    exch_rt = NSE_TXN_AND_IPFT_PER_SIDE_PCT * 2.0
    sebi_rt = SEBI_TURNOVER_PER_SIDE_PCT * 2.0
    gst = GST_RATE * (brok_rt + exch_rt + sebi_rt)
    return round(brok_rt + stt_rt + stamp_buy + exch_rt + sebi_rt + gst, 4)


# Default MSAVER round-trip friction ex-DP (~0.9069%)
EST_DELIVERY_ROUNDTRIP_PCT = calc_delivery_roundtrip_pct(DEFAULT_BROKERAGE_PLAN)


def now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)


def is_post_settlement(dt: datetime.datetime | None = None) -> bool:
    """True when the latest NSE trading day is settled (>= 16:00 IST on weekdays, or any time on weekends)."""
    cur = (dt or now_ist()).astimezone(IST)
    if cur.weekday() >= 5:
        return True
    return cur.hour >= 16


def normalize_sector(symbol: str, explicit_sector: Any = None) -> str:
    if explicit_sector is not None and str(explicit_sector).strip():
        return str(explicit_sector).strip().upper()
    sym = str(symbol or "").strip().upper()
    return NIFTY100_SECTOR_MAP.get(sym, "OTHER")


def write_json_crlf(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    crlf_bytes = re.sub(r"\r\n|\r|\n", "\r\n", text).encode("utf-8")
    path.write_bytes(crlf_bytes)
    return path


def split_adjust_ohlc(df: Any) -> Any:
    """Returns split/dividend-adjusted OHLC view using NaN-safe Adj Close ratio while preserving raw bars."""
    adj = df.copy()
    if "Adj Close" not in adj.columns or adj["Adj Close"].isna().all():
        return adj
    raw_c = adj["Close"].astype(float).replace(0.0, float("nan"))
    adj_c = adj["Adj Close"].astype(float)
    ratio = (adj_c / raw_c).replace([float("inf"), float("-inf")], float("nan"))
    ratio = ratio.ffill().bfill().fillna(1.0)
    for col in ("Open", "High", "Low", "Close"):
        if col in adj.columns:
            adj[col] = adj[col].astype(float) * ratio
    return adj


def _safe_pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if (math.isfinite(parsed) and parsed > 0) else None


def nse_tick_size(ref_price: float) -> float:
    """NSE Capital Market equity tick slabs (NSE/CMTR/73927)."""
    px = _safe_pos_float(ref_price)
    if px is None:
        return 0.05
    if px < 250.0:
        return 0.01
    if px <= 1000.0:
        return 0.05
    if px <= 5000.0:
        return 0.10
    if px <= 10000.0:
        return 0.50
    if px <= 20000.0:
        return 1.00
    return 5.00


def monthly_nse_tick_size(
    prev_month_close: Any,
    fallback_price: Any,
) -> tuple[float, str]:
    """Resolves NSE monthly-locked tick size using prior month-end close when valid (handles JSON strings safely)."""
    pmc = _safe_pos_float(prev_month_close)
    if pmc is not None:
        return nse_tick_size(pmc), "monthly_locked"
    fb = _safe_pos_float(fallback_price) or 0.0
    return nse_tick_size(fb), "ltp_fallback"


def compute_prev_month_close(close_series: Any, ref_date: datetime.date) -> float | None:
    """Extracts closing price from the last trading day of the calendar month preceding ref_date."""
    try:
        first_of_month = ref_date.replace(day=1)
        prev_vals = [
            float(val)
            for ts, val in close_series.items()
            if hasattr(ts, "date") and ts.date() < first_of_month and math.isfinite(float(val)) and float(val) > 0
        ]
        return round(prev_vals[-1], 2) if prev_vals else None
    except Exception:
        return None


def snap_to_tick(price: float, tick: float, direction: str = "nearest") -> float | None:
    """Snaps a price to an exact tick multiple using Decimal math to avoid floating drift."""
    px = _safe_pos_float(price)
    if px is None:
        return None
    t_sz = _safe_pos_float(tick) or 0.05
    d_price = Decimal(str(round(px, 6)))
    d_tick = Decimal(str(t_sz))
    quotient = d_price / d_tick
    if direction == "down":
        steps = quotient.to_integral_value(rounding=ROUND_FLOOR)
    elif direction == "up":
        steps = quotient.to_integral_value(rounding=ROUND_CEILING)
    else:
        steps = quotient.to_integral_value(rounding=ROUND_HALF_UP)
    snapped = steps * d_tick
    if snapped <= 0:
        snapped = d_tick
    return float(snapped.quantize(Decimal("0.01")))


def enforce_ltp_trigger_rule(
    trigger: float,
    ltp: float,
    side: str,
    tick: float | None = None,
) -> tuple[float, bool, str]:
    """Enforces ICICI Direct GTT rule: trigger must be >= max(Rs.0.10, 0.25% of LTP) away on valid side."""
    t_sz = tick if (tick is not None and tick > 0) else nse_tick_size(ltp or trigger)
    side_u = str(side or "").strip().upper()
    snap_dir = "down" if side_u in ("BUY", "STOP_SELL") else ("up" if side_u in ("TARGET_SELL", "BREAKOUT_BUY") else "nearest")

    ltp_f = _safe_pos_float(ltp)
    trig_2dp = round(float(trigger), 2)
    if ltp_f is None:
        snapped = snap_to_tick(trigger, t_sz, "nearest") or trigger
        changed = abs(snapped - trig_2dp) > 1e-6
        note = f"Tick-snapped {side_u} trigger {trig_2dp:.2f} -> {snapped:.2f} (tick {t_sz:.2f})" if changed else ""
        return snapped, changed, note

    min_sep = max(0.10, ltp_f * 0.0025)
    orig_snapped = snap_to_tick(trigger, t_sz, snap_dir) or trigger
    tick_changed = abs(orig_snapped - trig_2dp) > 1e-6
    tick_note = f"Tick-snapped {side_u} trigger {trig_2dp:.2f} -> {orig_snapped:.2f} (tick {t_sz:.2f})" if tick_changed else ""

    if side_u in ("BUY", "STOP_SELL"):
        max_allowed = snap_to_tick(ltp_f - min_sep, t_sz, "down") or round(ltp_f - min_sep, 2)
        if orig_snapped > max_allowed:
            return (
                max_allowed,
                True,
                f"Adjusted {side_u} trigger {trigger:.2f} -> {max_allowed:.2f} (>=0.25%/Rs.0.10 below LTP {ltp_f:.2f})",
            )
        return orig_snapped, tick_changed, tick_note

    if side_u in ("TARGET_SELL", "BREAKOUT_BUY"):
        min_allowed = snap_to_tick(ltp_f + min_sep, t_sz, "up") or round(ltp_f + min_sep, 2)
        if orig_snapped < min_allowed:
            return (
                min_allowed,
                True,
                f"Adjusted {side_u} trigger {trigger:.2f} -> {min_allowed:.2f} (>=0.25%/Rs.0.10 above LTP {ltp_f:.2f})",
            )
        return orig_snapped, tick_changed, tick_note

    return orig_snapped, tick_changed, tick_note


def snap_buy_gtt(
    raw_trigger: float,
    ltp: float,
    tick: float | None = None,
    limit_buffer_pct: float = 0.0025,
) -> tuple[float | None, float | None, str]:
    """Snaps a pullback Buy GTT trigger below LTP and sets limit slightly above trigger for fill reliability."""
    t_sz = tick if (tick is not None and tick > 0) else nse_tick_size(ltp or raw_trigger)
    trig, _, note = enforce_ltp_trigger_rule(raw_trigger, ltp=ltp, side="BUY", tick=t_sz)
    if trig is None or trig <= 0:
        return None, None, "invalid_buy_trigger"
    buf = max(t_sz, trig * limit_buffer_pct)
    lim = snap_to_tick(trig + buf, t_sz, "up")
    if lim is None or lim <= trig:
        lim = snap_to_tick(trig + t_sz, t_sz, "up")
    return trig, lim, note


def snap_sell_gtt(
    raw_trigger: float,
    ltp: float,
    side: str = "TARGET_SELL",
    tick: float | None = None,
    limit_buffer_pct: float | None = None,
) -> tuple[float | None, float | None, str]:
    """Snaps a Sell GTT (TARGET_SELL above LTP or STOP_SELL below LTP) with limit slightly below trigger."""
    side_u = str(side or "TARGET_SELL").strip().upper()
    t_sz = tick if (tick is not None and tick > 0) else nse_tick_size(ltp or raw_trigger)
    trig, _, note = enforce_ltp_trigger_rule(raw_trigger, ltp=ltp, side=side_u, tick=t_sz)
    if trig is None or trig <= 0:
        return None, None, "invalid_sell_trigger"
    buf_pct = limit_buffer_pct if limit_buffer_pct is not None else (0.0020 if side_u == "TARGET_SELL" else 0.0035)
    buf = max(t_sz, trig * buf_pct)
    lim = snap_to_tick(trig - buf, t_sz, "down")
    if lim is None or lim >= trig:
        lim = snap_to_tick(trig - t_sz, t_sz, "down")
    return trig, lim, note


def trading_days_between(start_iso: str | None, end_date: datetime.date) -> int | None:
    """Approximates NSE trading sessions elapsed (Mon-Fri; excludes exchange holidays) between entry and end_date."""
    if not start_iso:
        return None
    try:
        start_dt = datetime.date.fromisoformat(str(start_iso)[:10])
    except Exception:
        return None
    if end_date <= start_dt:
        return 0
    days = 0
    cur = start_dt
    while cur < end_date:
        cur += datetime.timedelta(days=1)
        if cur.weekday() < 5:
            days += 1
    return days
