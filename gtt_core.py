"""
gtt_core.py - Shared Foundation for ICICI Direct GTT Swing System (v3.1.2)
- IST clock and 4:00 PM IST post-settlement check.
- NSE Capital Market tick-size slabs (NSE/CMTR/73927, monthly-locked to prior month-end close).
- ICICI Direct GTT trigger/limit snapping with >= max(Rs.0.10, 0.25% of LTP) separation and non-finite guards.
- ICICI Direct plan-aware delivery cost calculator (default: MSAVER @ 0.29%/side) & FY 2026-27 STCG payoff math.
- Shared split/dividend-adjusted OHLC helper with NaN-safe ratio backfill.
- Deterministic NIFTY 100 + Next 50 sector map and NSE sector benchmark ticker map.
- Local LM Studio (qwen/qwen3.5-9b) fail-fast health check & strict json_schema urllib client (zero extra SDKs).
- <=72h headline fetcher (yfinance 1.x + Google News RSS) and deterministic grounding pressure-test scrubber.
- Strict Windows CRLF (\r\n) JSON writer.
"""
import datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import re
from typing import Any, SupportsFloat, SupportsIndex, cast
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE_DIR = Path(__file__).resolve().parent
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))

# Local LM Studio defaults (zero CLI flags; fail-fast contract enforced in v3.1.0)
LLM_BASE_URL = "http://127.0.0.1:1234"
LLM_MODEL = "qwen/qwen3.5-9b"
LLM_HEALTH_TIMEOUT_SEC = 3.0
LLM_CALL_TIMEOUT_SEC = 180.0
LLM_COOLDOWN_SEC = 1.0
NEWS_MAX_AGE_HOURS = 72.0
NEWS_HTTP_TIMEOUT_SEC = 8.0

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

# Yahoo Finance NSE sectoral index proxies (unmapped sectors fall back to NIFTY 100 peer-median 1D move)
SECTOR_INDEX_MAP: dict[str, str] = {
    "FINANCIALS": "^NSEBANK",
    "IT": "^CNXIT",
    "PHARMA": "^CNXPHARMA",
    "AUTO": "^CNXAUTO",
    "FMCG": "^CNXFMCG",
    "METALS": "^CNXMETAL",
    "ENERGY": "^CNXENERGY",
    "INFRA": "^CNXINFRA",
    "REALTY": "^CNXREALTY",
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
STCG_TAX_RATE = 0.208  # 20% Section 111A + 4% cess (FY 2026-27, below surcharge slabs)

_UNGROUNDED_NEWS_TERMS: tuple[str, ...] = (
    "board meeting",
    "merger",
    "amalgamation",
    "demerger",
    "record date",
    "earnings",
    "quarterly results",
    "q1",
    "q2",
    "q3",
    "q4",
    "upgrade",
    "downgrade",
    "sebi",
    "rbi",
    "rate hike",
    "rate cut",
    "crude",
    "oil price",
    "tariff",
    "dividend",
    "acquisition",
    "buyback",
    "esop",
    "outage",
    "lawsuit",
    "penalty",
    "fda",
    "usfda",
    "pledge",
)


class LLMUnavailableError(RuntimeError):
    """Raised when local LM Studio server is unreachable or target model is not loaded."""

    def __init__(self, message: str, trace_status: str = "FAILED_LLM_UNREACHABLE") -> None:
        super().__init__(message)
        self.trace_status = trace_status


class LLMCallError(RuntimeError):
    """Raised on mid-run LM Studio HTTP/timeout/schema/empty-content failures."""

    def __init__(self, message: str, trace_status: str = "FAILED_LLM_CALL_ERROR") -> None:
        super().__init__(message)
        self.trace_status = trace_status


def as_str_dict(val: object) -> dict[str, Any]:
    """Narrows an arbitrary JSON-like object to dict[str, Any], returning {} otherwise."""
    if isinstance(val, dict):
        return cast(dict[str, Any], val)
    return {}


def as_dict_list(val: object) -> list[dict[str, Any]]:
    """Extracts dict elements from an arbitrary JSON-like list, returning [] otherwise."""
    if not isinstance(val, list):
        return []
    out: list[dict[str, Any]] = []
    for item in cast(list[object], val):
        if isinstance(item, dict):
            out.append(cast(dict[str, Any], item))
    return out


def opt_float(val: object) -> float | None:
    """Converts a numeric/string scalar into a finite float, or None if invalid/bool/NaN."""
    if isinstance(val, bool) or not isinstance(val, (SupportsFloat, SupportsIndex, str, bytes, bytearray)):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def safe_float(val: object, default: float = 0.0) -> float:
    """Converts an arbitrary scalar into a finite float, falling back to default."""
    parsed = opt_float(val)
    return parsed if parsed is not None else default


def _safe_pos_float(val: object) -> float | None:
    parsed = opt_float(val)
    return parsed if (parsed is not None and parsed > 0) else None


def _side_charge_rates_pct(plan: str = DEFAULT_BROKERAGE_PLAN) -> tuple[float, float]:
    """Returns (buy_side_pct, sell_side_ex_dp_pct) for exact rupee delivery cost calculations."""
    plan_key = (plan or DEFAULT_BROKERAGE_PLAN).strip().upper()
    brok_side = BROKERAGE_PLAN_RATES_PCT.get(plan_key, BROKERAGE_PLAN_RATES_PCT[DEFAULT_BROKERAGE_PLAN])
    gst_side = GST_RATE * (brok_side + NSE_TXN_AND_IPFT_PER_SIDE_PCT + SEBI_TURNOVER_PER_SIDE_PCT)
    buy_pct = (
        brok_side
        + STT_DELIVERY_PER_SIDE_PCT
        + STAMP_DUTY_BUY_PCT
        + NSE_TXN_AND_IPFT_PER_SIDE_PCT
        + SEBI_TURNOVER_PER_SIDE_PCT
        + gst_side
    )
    sell_pct = (
        brok_side
        + STT_DELIVERY_PER_SIDE_PCT
        + NSE_TXN_AND_IPFT_PER_SIDE_PCT
        + SEBI_TURNOVER_PER_SIDE_PCT
        + gst_side
    )
    return buy_pct, sell_pct


def calc_delivery_roundtrip_pct(plan: str = DEFAULT_BROKERAGE_PLAN) -> float:
    """Exact round-trip equity delivery friction (% of position value, excluding flat DP debit)."""
    buy_pct, sell_pct = _side_charge_rates_pct(plan)
    return round(buy_pct + sell_pct, 4)


def compute_holding_payoff_inr(
    qty: int,
    fill_price: float,
    ltp: float,
    target_price: float | None,
    active_target_trigger: float | None = None,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
    near_target_pct: float = 2.0,
) -> dict[str, Any]:
    """Computes exact INR gross/net P&L, FY 2026-27 STCG (STT non-deductible), cash freed, and near-target flag."""
    if qty <= 0 or fill_price <= 0 or ltp <= 0:
        return {
            "current_gross_pnl_inr": 0.0,
            "current_net_pnl_pre_tax_inr": 0.0,
            "target_ref_price": target_price,
            "target_net_pnl_pre_tax_inr": None,
            "est_target_stcg_tax_inr": None,
            "target_net_pnl_post_stcg_inr": None,
            "cash_freed_on_target_inr": None,
            "dist_to_active_target_pct": None,
            "near_target_cash_ready": False,
        }

    buy_pct, sell_pct = _side_charge_rates_pct(brokerage_plan)
    buy_val = qty * fill_price
    buy_chg = buy_val * (buy_pct / 100.0)
    buy_stt = buy_val * (STT_DELIVERY_PER_SIDE_PCT / 100.0)

    cur_val = qty * ltp
    cur_sell_chg = cur_val * (sell_pct / 100.0) + EST_DP_DEBIT_INR
    cur_gross = cur_val - buy_val
    cur_net = cur_gross - (buy_chg + cur_sell_chg)

    tgt_net_pre: float | None = None
    tgt_stcg: float | None = None
    tgt_net_post: float | None = None
    cash_freed: float | None = None
    if target_price is not None and target_price > 0:
        tgt_val = qty * target_price
        tgt_sell_chg = tgt_val * (sell_pct / 100.0) + EST_DP_DEBIT_INR
        tgt_sell_stt = tgt_val * (STT_DELIVERY_PER_SIDE_PCT / 100.0)
        tgt_net_pre_raw = (tgt_val - buy_val) - (buy_chg + tgt_sell_chg)
        taxable_gain = max(0.0, tgt_net_pre_raw + buy_stt + tgt_sell_stt)
        tgt_stcg_raw = taxable_gain * STCG_TAX_RATE
        tgt_net_pre = round(tgt_net_pre_raw, 2)
        tgt_stcg = round(tgt_stcg_raw, 2)
        tgt_net_post = round(tgt_net_pre_raw - tgt_stcg_raw, 2)
        cash_freed = round(tgt_val - tgt_sell_chg, 2)

    dist_active_pct: float | None = None
    near_ready = False
    if active_target_trigger is not None and active_target_trigger > 0:
        dist_active_pct = round(((active_target_trigger - ltp) / ltp) * 100.0, 2)
        near_ready = dist_active_pct <= near_target_pct

    return {
        "current_gross_pnl_inr": round(cur_gross, 2),
        "current_net_pnl_pre_tax_inr": round(cur_net, 2),
        "target_ref_price": round(target_price, 2) if (target_price is not None and target_price > 0) else None,
        "target_net_pnl_pre_tax_inr": tgt_net_pre,
        "est_target_stcg_tax_inr": tgt_stcg,
        "target_net_pnl_post_stcg_inr": tgt_net_post,
        "cash_freed_on_target_inr": cash_freed,
        "dist_to_active_target_pct": dist_active_pct,
        "near_target_cash_ready": near_ready,
    }


def now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)


def is_post_settlement(dt: datetime.datetime | None = None) -> bool:
    """True when the latest NSE trading day is settled (>= 16:00 IST on weekdays, or any time on weekends)."""
    cur = (dt or now_ist()).astimezone(IST)
    if cur.weekday() >= 5:
        return True
    return cur.hour >= 16


def normalize_sector(symbol: str, explicit_sector: object = None) -> str:
    if explicit_sector is not None:
        text = str(explicit_sector).strip()
        if text:
            return text.upper()
    sym = symbol.strip().upper()
    return NIFTY100_SECTOR_MAP.get(sym, "OTHER")


def write_json_crlf(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    crlf_bytes = re.sub(r"\r\n|\r|\n", "\r\n", text).encode("utf-8")
    path.write_bytes(crlf_bytes)
    return path


def split_adjust_ohlc(df: Any) -> Any:
    """Returns split/dividend-adjusted OHLC view using NaN-safe Adj Close ratio while preserving raw bars."""
    adj: Any = df.copy()
    if "Adj Close" not in adj.columns or bool(adj["Adj Close"].isna().all()):
        return adj
    raw_c: Any = adj["Close"].astype(float).replace(0.0, float("nan"))
    adj_c: Any = adj["Adj Close"].astype(float)
    ratio: Any = (adj_c / raw_c).replace([float("inf"), float("-inf")], float("nan"))
    ratio = ratio.ffill().bfill().fillna(1.0)
    for col in ("Open", "High", "Low", "Close"):
        if col in adj.columns:
            adj[col] = adj[col].astype(float) * ratio
    return adj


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
    prev_month_close: object,
    fallback_price: object,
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
        prev_vals: list[float] = []
        for ts, val in close_series.items():
            date_fn = getattr(ts, "date", None)
            if not callable(date_fn):
                continue
            ts_date = date_fn()
            if isinstance(ts_date, datetime.datetime):
                ts_date = ts_date.date()
            if isinstance(ts_date, datetime.date) and ts_date < first_of_month:
                px = _safe_pos_float(val)
                if px is not None:
                    prev_vals.append(px)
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
    trig_f = _safe_pos_float(trigger)
    if trig_f is None:
        return trigger, False, "invalid_trigger"

    ltp_f = _safe_pos_float(ltp)
    tick_f = _safe_pos_float(tick)
    t_sz = tick_f if tick_f is not None else nse_tick_size(ltp_f if ltp_f is not None else trig_f)
    side_u = side.strip().upper()
    snap_dir = "down" if side_u in ("BUY", "STOP_SELL") else ("up" if side_u in ("TARGET_SELL", "BREAKOUT_BUY") else "nearest")

    trig_2dp = round(trig_f, 2)
    if ltp_f is None:
        snapped = snap_to_tick(trig_f, t_sz, "nearest") or trig_2dp
        changed = abs(snapped - trig_2dp) > 1e-6
        note = f"Tick-snapped {side_u} trigger {trig_2dp:.2f} -> {snapped:.2f} (tick {t_sz:.2f})" if changed else ""
        return snapped, changed, note

    min_sep = max(0.10, ltp_f * 0.0025)
    orig_snapped = snap_to_tick(trig_f, t_sz, snap_dir) or trig_2dp
    tick_changed = abs(orig_snapped - trig_2dp) > 1e-6
    tick_note = f"Tick-snapped {side_u} trigger {trig_2dp:.2f} -> {orig_snapped:.2f} (tick {t_sz:.2f})" if tick_changed else ""

    if side_u in ("BUY", "STOP_SELL"):
        if ltp_f <= min_sep:
            max_allowed = snap_to_tick(ltp_f - t_sz, t_sz, "down") if ltp_f > t_sz else t_sz
            if max_allowed is None or max_allowed <= 0:
                max_allowed = t_sz
            if orig_snapped > max_allowed:
                return (
                    max_allowed,
                    True,
                    f"Adjusted {side_u} trigger {trig_f:.2f} -> {max_allowed:.2f} (LTP {ltp_f:.2f} <= Rs.0.10 min separation)",
                )
            return orig_snapped, tick_changed, tick_note
        max_allowed = snap_to_tick(ltp_f - min_sep, t_sz, "down")
        if max_allowed is None or max_allowed <= 0:
            max_allowed = t_sz
        if orig_snapped > max_allowed:
            return (
                max_allowed,
                True,
                f"Adjusted {side_u} trigger {trig_f:.2f} -> {max_allowed:.2f} (>=0.25%/Rs.0.10 below LTP {ltp_f:.2f})",
            )
        return orig_snapped, tick_changed, tick_note

    if side_u in ("TARGET_SELL", "BREAKOUT_BUY"):
        min_allowed = snap_to_tick(ltp_f + min_sep, t_sz, "up") or round(ltp_f + min_sep, 2)
        if orig_snapped < min_allowed:
            return (
                min_allowed,
                True,
                f"Adjusted {side_u} trigger {trig_f:.2f} -> {min_allowed:.2f} (>=0.25%/Rs.0.10 above LTP {ltp_f:.2f})",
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
    raw_f = _safe_pos_float(raw_trigger)
    if raw_f is None:
        return None, None, "invalid_buy_trigger"
    ltp_f = _safe_pos_float(ltp)
    tick_f = _safe_pos_float(tick)
    t_sz = tick_f if tick_f is not None else nse_tick_size(ltp_f if ltp_f is not None else raw_f)
    trig, _, note = enforce_ltp_trigger_rule(raw_f, ltp=ltp, side="BUY", tick=t_sz)
    if _safe_pos_float(trig) is None:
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
    raw_f = _safe_pos_float(raw_trigger)
    if raw_f is None:
        return None, None, "invalid_sell_trigger"
    side_u = side.strip().upper() or "TARGET_SELL"
    ltp_f = _safe_pos_float(ltp)
    tick_f = _safe_pos_float(tick)
    t_sz = tick_f if tick_f is not None else nse_tick_size(ltp_f if ltp_f is not None else raw_f)
    trig, _, note = enforce_ltp_trigger_rule(raw_f, ltp=ltp, side=side_u, tick=t_sz)
    if _safe_pos_float(trig) is None or trig <= t_sz:
        return None, None, "invalid_sell_trigger"
    buf_pct = limit_buffer_pct if limit_buffer_pct is not None else (0.0020 if side_u == "TARGET_SELL" else 0.0035)
    buf = max(t_sz, trig * buf_pct)
    lim = snap_to_tick(trig - buf, t_sz, "down")
    if lim is None or lim >= trig:
        lim = snap_to_tick(trig - t_sz, t_sz, "down")
    if lim is None or lim >= trig:
        return None, None, "invalid_sell_limit"
    return trig, lim, note


def trading_days_between(start_iso: str | None, end_date: datetime.date) -> int | None:
    """Approximates NSE trading sessions elapsed (Mon-Fri; excludes exchange holidays) between entry and end_date."""
    if not start_iso:
        return None
    try:
        start_dt = datetime.date.fromisoformat(start_iso[:10])
    except ValueError:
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


# =============================================================================================
# LOCAL LM STUDIO CLIENT (FAIL-FAST PRE-FLIGHT + STRICT JSON SCHEMA + ZERO EXTRA SDKS)
# =============================================================================================
def _lm_headers(include_json: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if include_json:
        headers["Content-Type"] = "application/json"
    token = os.environ.get("LM_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _http_get_json(url: str, timeout: float = LLM_HEALTH_TIMEOUT_SEC) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=_lm_headers(include_json=False), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_text = resp.read().decode("utf-8")
    return as_str_dict(json.loads(raw_text))


def assert_llm_ready(
    base_url: str = LLM_BASE_URL,
    model: str = LLM_MODEL,
    timeout: float = LLM_HEALTH_TIMEOUT_SEC,
) -> tuple[str, dict[str, Any]]:
    """Fail-fast pre-flight check verifying local LM Studio server is up and target model is loaded."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    try:
        payload = _http_get_json(f"{root}/api/v1/models", timeout=timeout)
        models_list = as_dict_list(payload.get("models"))
        loaded_keys: list[str] = []
        matched_meta: dict[str, Any] | None = None
        for m in models_list:
            m_key = str(m.get("key") or "").strip()
            instances = as_dict_list(m.get("loaded_instances"))
            if instances:
                if m_key:
                    loaded_keys.append(m_key)
                inst_ids = [str(inst.get("id") or "").strip() for inst in instances]
                if m_key == model or model in inst_ids:
                    matched_meta = {
                        "endpoint_checked": "/api/v1/models",
                        "model_key": m_key or model,
                        "selected_variant": m.get("selected_variant"),
                        "loaded_instances_count": len(instances),
                        "engine": instances[0].get("engine"),
                    }
        if matched_meta is None:
            loaded_str = ", ".join(loaded_keys) if loaded_keys else "none"
            raise LLMUnavailableError(
                f"LLM endpoint reachable at {root}, but '{model}' is not loaded "
                f"(loaded: {loaded_str}). Run: lms load {model}",
                trace_status="FAILED_LLM_MODEL_NOT_LOADED",
            )
        return f"{root}/v1/chat/completions", matched_meta
    except LLMUnavailableError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise LLMUnavailableError(
                f"LLM health check failed at {root}/api/v1/models (HTTP {exc.code})."
            ) from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise LLMUnavailableError(
            f"LLM endpoint unreachable at {root}: {exc}. "
            "Start LM Studio server (lms server start) and try again."
        ) from exc

    try:
        payload_v1 = _http_get_json(f"{root}/v1/models", timeout=timeout)
        ids = [str(m.get("id") or "").strip() for m in as_dict_list(payload_v1.get("data")) if m.get("id")]
        if model not in ids:
            raise LLMUnavailableError(
                f"LLM endpoint reachable at {root}/v1, but '{model}' not found "
                f"(available: {', '.join(ids) if ids else 'none'}). Run: lms load {model}",
                trace_status="FAILED_LLM_MODEL_NOT_LOADED",
            )
        return f"{root}/v1/chat/completions", {
            "endpoint_checked": "/v1/models",
            "model_key": model,
            "loaded_instances_count": 1,
        }
    except LLMUnavailableError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise LLMUnavailableError(
            f"LLM endpoint unreachable at {root}/v1: {exc}. "
            "Start LM Studio server (lms server start) and try again."
        ) from exc


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def call_lm_studio_json(
    chat_url: str,
    system_prompt: str,
    user_prompt: str,
    schema_name: str,
    json_schema: dict[str, Any],
    model: str = LLM_MODEL,
    max_tokens: int = 260,
    timeout: float = LLM_CALL_TIMEOUT_SEC,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calls local LM Studio /v1/chat/completions with strict json_schema and validates non-thinking JSON output."""
    req_body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": json_schema,
            },
        },
    }
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(req_body, ensure_ascii=False).encode("utf-8"),
        headers=_lm_headers(include_json=True),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_resp = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:240]
        except Exception:
            pass
        raise LLMCallError(
            f"LM Studio HTTP {exc.code} during '{schema_name}': {err_body or exc.reason}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMCallError(f"LM Studio request failed during '{schema_name}': {exc}") from exc

    try:
        envelope = as_str_dict(json.loads(raw_resp))
    except json.JSONDecodeError as exc:
        raise LLMCallError(f"LM Studio returned non-JSON envelope during '{schema_name}': {exc}") from exc

    choices = as_dict_list(envelope.get("choices"))
    if not choices:
        raise LLMCallError(f"LM Studio returned empty choices during '{schema_name}'.")

    first = choices[0]
    finish_reason = str(first.get("finish_reason") or "")
    msg = as_str_dict(first.get("message"))
    content = str(msg.get("content") or "").strip()
    reasoning_content = str(msg.get("reasoning_content") or "").strip()

    usage = as_str_dict(envelope.get("usage"))
    comp_details = as_str_dict(usage.get("completion_tokens_details"))
    reasoning_tokens = int(safe_float(comp_details.get("reasoning_tokens"), 0.0))

    if not content:
        if reasoning_content or reasoning_tokens > 0:
            raise LLMCallError(
                f"Empty content with reasoning spill during '{schema_name}' (finish={finish_reason}). "
                "Verify non-thinking Chat Template (<think>\\n\\n</think>\\n\\n) is active on the loaded model."
            )
        raise LLMCallError(f"Empty message content during '{schema_name}' (finish={finish_reason}).")

    if finish_reason == "length":
        raise LLMCallError(
            f"Truncated JSON output (finish_reason='length', max_tokens={max_tokens}) during '{schema_name}'."
        )

    try:
        parsed_obj: object = json.loads(_strip_json_fences(content))
    except json.JSONDecodeError as exc:
        raise LLMCallError(
            f"Model returned invalid JSON in '{schema_name}': {exc} | raw={content[:160]}"
        ) from exc

    parsed = as_str_dict(parsed_obj)
    if not parsed:
        raise LLMCallError(f"Model returned non-object JSON in '{schema_name}'.")

    raw_req: object = json_schema.get("required")
    req_keys = [str(k) for k in cast(list[object], raw_req)] if isinstance(raw_req, list) else []
    props = as_str_dict(json_schema.get("properties"))
    for k in req_keys:
        if k not in parsed:
            raise LLMCallError(f"Missing required key '{k}' in '{schema_name}' response.")
        prop_spec = as_str_dict(props.get(k))
        raw_enum: object = prop_spec.get("enum")
        if isinstance(raw_enum, list):
            allowed = [str(e) for e in cast(list[object], raw_enum)]
            if str(parsed.get(k)) not in allowed:
                raise LLMCallError(
                    f"Invalid enum value for '{k}' in '{schema_name}': {parsed.get(k)!r} not in {allowed}"
                )

    telemetry: dict[str, Any] = {
        "schema": schema_name,
        "finish_reason": finish_reason,
        "prompt_tokens": int(safe_float(usage.get("prompt_tokens"), 0.0)),
        "completion_tokens": int(safe_float(usage.get("completion_tokens"), 0.0)),
        "reasoning_tokens": reasoning_tokens,
    }
    return parsed, telemetry


# =============================================================================================
# <=72H HEADLINE FETCHER (YFINANCE 1.X + GOOGLE NEWS RSS) & GROUNDING PRESSURE TEST
# =============================================================================================
def _parse_iso_or_epoch_ist(raw_val: object) -> datetime.datetime | None:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, (int, float)):
        ts_f = opt_float(raw_val)
        if ts_f is not None and ts_f > 1_000_000_000:
            try:
                return datetime.datetime.fromtimestamp(ts_f, tz=datetime.timezone.utc).astimezone(IST)
            except Exception:
                return None
        return None
    text = str(raw_val).strip()
    if not text:
        return None
    try:
        dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(IST)
    except ValueError:
        pass
    try:
        dt_rfc = parsedate_to_datetime(text)
        if dt_rfc.tzinfo is None:
            dt_rfc = dt_rfc.replace(tzinfo=datetime.timezone.utc)
        return dt_rfc.astimezone(IST)
    except Exception:
        return None


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:96]


# Canonical search names & relevance aliases for NIFTY 100 tickers where symbol differs from media name
NEWS_ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "M&M": ("Mahindra & Mahindra", "Mahindra", "M&M"),
    "HINDUNILVR": ("Hindustan Unilever", "HUL", "HINDUNILVR"),
    "ADANIPORTS": ("Adani Ports", "Adani Port", "ADANIPORTS"),
    "ZYDUSLIFE": ("Zydus Lifesciences", "Zydus Life", "Zydus", "ZYDUSLIFE"),
    "UNIONBANK": ("Union Bank of India", "Union Bank", "UNIONBANK"),
    "KOTAKBANK": ("Kotak Mahindra Bank", "Kotak Mahindra", "Kotak Bank", "KOTAKBANK"),
    "HDFCBANK": ("HDFC Bank", "HDFCBANK"),
    "ICICIBANK": ("ICICI Bank", "ICICIBANK"),
    "AXISBANK": ("Axis Bank", "AXISBANK"),
    "SBIN": ("State Bank of India", "SBI", "SBIN"),
    "DRREDDY": ("Dr. Reddy's", "Dr Reddy", "DRREDDY"),
    "SUNPHARMA": ("Sun Pharma", "Sun Pharmaceutical", "SUNPHARMA"),
    "BEL": ("Bharat Electronics", "BEL"),
    "HAL": ("Hindustan Aeronautics", "HAL"),
    "LT": ("Larsen & Toubro", "L&T"),
    "ABB": ("ABB India", "ABB"),
    "DLF": ("DLF",),
    "ITC": ("ITC",),
    "TCS": ("Tata Consultancy Services", "TCS"),
    "INFY": ("Infosys", "INFY"),
    "TMPV": ("Tata Motors", "TMPV"),
    "TMCV": ("Tata Motors Commercial", "Tata Motors", "TMCV"),
    "JSWSTEEL": ("JSW Steel", "JSWSTEEL"),
    "TATASTEEL": ("Tata Steel", "TATASTEEL"),
    "BAJFINANCE": ("Bajaj Finance", "BAJFINANCE"),
    "BAJAJFINSV": ("Bajaj Finserv", "BAJAJFINSV"),
    "TATACONSUM": ("Tata Consumer", "TATACONSUM"),
    "TATACAP": ("Tata Capital", "TATACAP"),
    "INDIGO": ("InterGlobe Aviation", "IndiGo"),
    "EICHERMOT": ("Eicher Motors", "Royal Enfield", "EICHERMOT"),
    "PIDILITIND": ("Pidilite", "PIDILITIND"),
    "HDFCLIFE": ("HDFC Life", "HDFCLIFE"),
    "SBILIFE": ("SBI Life", "SBILIFE"),
}

_BOILERPLATE_HEADLINE_PATTERNS: tuple[str, ...] = (
    "share price today",
    "share price - live",
    "stock price & chart",
    "stock price live",
    "stock picks today:",
)


def _headline_sort_key(item: dict[str, Any]) -> float:
    return safe_float(item.get("age_hours"), 999.0)


def _clean_company_for_search(company_name: str) -> str:
    cleaned = re.sub(
        r"\b(and\s+Special\s+Economic\s+Zone|Ltd\.?|Limited|Industries|Corporation|Enterprises)\b",
        "",
        company_name,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
    return cleaned


def _build_entity_match_terms(symbol: str, company_name: str) -> tuple[str, list[str]]:
    """Returns (primary_search_phrase, relevance_match_terms) for strict headline filtering."""
    sym_u = symbol.strip().upper()
    aliases = list(NEWS_ENTITY_ALIASES.get(sym_u, ()))
    cleaned_comp = _clean_company_for_search(company_name)
    if cleaned_comp and cleaned_comp.upper() != sym_u and cleaned_comp not in aliases:
        aliases.append(cleaned_comp)
    if sym_u and sym_u not in aliases:
        aliases.append(sym_u)

    # Pick the clearest multi-char company phrase for Google News intitle search
    primary = aliases[0] if aliases else sym_u
    terms: list[str] = []
    seen_low: set[str] = set()
    for term in aliases:
        t = term.strip()
        low = t.lower()
        if len(t) >= 2 and low not in seen_low:
            seen_low.add(low)
            terms.append(t)
    return primary, terms


def is_headline_relevant(title: str, symbol: str, company_name: str) -> bool:
    """True only when headline explicitly names the target stock/company and is not generic quote boilerplate."""
    low = title.lower()
    if any(bp in low for bp in _BOILERPLATE_HEADLINE_PATTERNS):
        return False
    _, terms = _build_entity_match_terms(symbol, company_name)
    for term in terms:
        t_low = term.lower()
        if "&" in t_low:
            if t_low in low:
                return True
        else:
            if re.search(rf"(?<![a-z0-9]){re.escape(t_low)}(?![a-z0-9])", low):
                return True
    return False


def fetch_recent_headlines(
    symbol: str,
    company_name: str,
    cur_dt: datetime.datetime,
    yf_mod: Any = None,
    max_age_hours: float = NEWS_MAX_AGE_HOURS,
    max_items: int = 6,
    enable_rss: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetches deduplicated, entity-verified <=72h headlines from yfinance Ticker.news + Google News RSS."""
    sym_u = symbol.strip().upper()
    comp = company_name.strip() or sym_u
    primary_phrase, _ = _build_entity_match_terms(sym_u, comp)
    cur_ist = cur_dt.astimezone(IST)
    errors: list[str] = []
    collected: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    def _add_item(title: str, source: str, pub_dt: datetime.datetime | None) -> None:
        clean_t = re.sub(r"\s+", " ", title).strip()
        if not clean_t or pub_dt is None:
            return
        age_hrs = (cur_ist - pub_dt).total_seconds() / 3600.0
        if age_hrs < -2.0 or age_hrs > max_age_hours:
            return
        if not is_headline_relevant(clean_t, sym_u, comp):
            return
        t_key = _normalize_title_key(clean_t)
        if not t_key or t_key in seen_titles:
            return
        seen_titles.add(t_key)
        collected.append({
            "title": clean_t[:220],
            "source": source[:60],
            "published_at_ist": pub_dt.isoformat(),
            "age_hours": round(max(0.0, age_hrs), 1),
        })

    if yf_mod is not None:
        try:
            tkr_obj: Any = yf_mod.Ticker(f"{sym_u}.NS")
            raw_news: object = getattr(tkr_obj, "news", None)
            for item in as_dict_list(raw_news):
                content = as_str_dict(item.get("content"))
                if content:
                    title = str(content.get("title") or "").strip()
                    provider = as_str_dict(content.get("provider"))
                    source = str(provider.get("displayName") or "Yahoo Finance").strip()
                    pub_dt = _parse_iso_or_epoch_ist(content.get("pubDate") or content.get("displayTime"))
                else:
                    title = str(item.get("title") or "").strip()
                    source = str(item.get("publisher") or "Yahoo Finance").strip()
                    pub_dt = _parse_iso_or_epoch_ist(item.get("providerPublishTime"))
                _add_item(title, source, pub_dt)
        except Exception as exc:
            errors.append(f"yf_news({exc})")

    if enable_rss:
        # Clean intitle exact-phrase query avoids Google News RSS OR-clause bleed into unrelated stocks
        if sym_u.isalnum() and len(sym_u) >= 4 and primary_phrase.upper() != sym_u:
            query = f'intitle:"{primary_phrase}" OR intitle:{sym_u} when:3d'
        else:
            query = f'intitle:"{primary_phrase}" when:3d'
        rss_url = (
            "https://news.google.com/rss/search?"
            + urllib.parse.urlencode({"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
        )
        try:
            req = urllib.request.Request(
                rss_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=NEWS_HTTP_TIMEOUT_SEC) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for elem in root.findall(".//item"):
                t_el = elem.find("title")
                p_el = elem.find("pubDate")
                s_el = elem.find("source")
                title_txt = (t_el.text or "").strip() if t_el is not None else ""
                pub_txt = (p_el.text or "").strip() if p_el is not None else ""
                src_txt = (s_el.text or "Google News").strip() if s_el is not None else "Google News"
                _add_item(title_txt, src_txt, _parse_iso_or_epoch_ist(pub_txt))
        except Exception as exc:
            errors.append(f"google_rss({exc})")

    collected.sort(key=_headline_sort_key)
    return collected[:max_items], errors


def _contains_ungrounded_news_claim(text: str) -> list[str]:
    low = text.lower()
    return [term for term in _UNGROUNDED_NEWS_TERMS if term in low]


def pressure_test_holding_llm(
    llm_result: dict[str, Any],
    facts: dict[str, Any],
    headlines_count: int,
) -> dict[str, Any]:
    """Deterministic zero-latency grounding audit for holding LLM output."""
    out: dict[str, Any] = dict(llm_result)
    notes: list[str] = []
    scrubbed = False

    summary = str(out.get("summary") or "").strip()
    catalyst = str(out.get("catalyst_note") or "").strip()
    combined = f"{summary} {catalyst}".lower()

    if headlines_count == 0:
        hits = _contains_ungrounded_news_claim(combined)
        if hits or str(out.get("move_driver")) in ("STOCK_POSITIVE", "STOCK_NEGATIVE"):
            scrubbed = True
            notes.append(f"Zero <=72h headlines; scrubbed ungrounded catalyst/news claim ({', '.join(hits) or out.get('move_driver')}).")
            out["move_driver"] = "ROUTINE_NOISE"
            if str(out.get("risk_flag")) == "HIGH" and not bool(facts.get("below_50dma")):
                out["risk_flag"] = "LOW"
            out["catalyst_note"] = "None in <=72h headlines"

    below_50 = bool(facts.get("below_50dma"))
    if below_50 and ("above 50-dma" in combined or "above its 50-dma" in combined or "above 50dma" in combined):
        scrubbed = True
        notes.append("Contradicted Python below_50dma=True.")
    elif (not below_50) and ("below 50-dma" in combined or "below its 50-dma" in combined or "below 50dma" in combined):
        scrubbed = True
        notes.append("Contradicted Python below_50dma=False.")

    day_chg = opt_float(facts.get("day_chg_pct"))
    if day_chg is not None:
        if day_chg <= -0.30 and any(w in combined for w in ("rallied", "surged", "jumped", "gained sharply")):
            scrubbed = True
            notes.append(f"Direction contradiction: day_chg_pct={day_chg:+.2f}% described as rally.")
        elif day_chg >= 0.30 and any(w in combined for w in ("fell", "dropped", "slumped", "selloff", "sell-off")):
            scrubbed = True
            notes.append(f"Direction contradiction: day_chg_pct={day_chg:+.2f}% described as drop.")

    vol_r = opt_float(facts.get("vol_ratio_1d"))
    if vol_r is not None:
        if vol_r < 0.80 and any(w in combined for w in ("heavy volume", "high volume", "volume surge", "strong volume")):
            scrubbed = True
            notes.append(f"Volume contradiction: vol_ratio_1d={vol_r:.2f}x called high volume.")
        elif vol_r > 1.50 and any(w in combined for w in ("low volume", "light volume", "muted volume", "weak volume")):
            scrubbed = True
            notes.append(f"Volume contradiction: vol_ratio_1d={vol_r:.2f}x called low volume.")

    if scrubbed:
        sym = str(facts.get("symbol") or "")
        chg_str = f"{day_chg:+.2f}%" if day_chg is not None else "N/A"
        rel_sec = opt_float(facts.get("rel_vs_sector_1d_pct"))
        rel_str = f", rel vs sector {rel_sec:+.2f}%" if rel_sec is not None else ""
        vol_str = f", vol {vol_r:.2f}x" if vol_r is not None else ""
        dma_str = "below 50-DMA" if below_50 else "above 50-DMA"
        out["summary"] = f"{sym}: {chg_str} 1D{rel_str}{vol_str}; trading {dma_str} (scrubbed to quant facts)."
        out["grounding_status"] = "SCRUBBED_TO_QUANT"
    elif notes:
        out["grounding_status"] = "FLAGGED"
    else:
        out["grounding_status"] = "CLEAN"

    # 5. Enum-vs-quantitative/prose consistency check for move_driver
    move_driver = str(out.get("move_driver") or "")
    rel_sec = opt_float(facts.get("rel_vs_sector_1d_pct"))
    catalyst_low = catalyst.lower()
    stock_event_cues = (
        "kiosk", "esop", "acquisition", "merger", "dividend", "earnings",
        "results", "approval", "contract", "order", "launch", "fda", "usfda",
        "product", "expansion", "guidance", "upgrade", "downgrade", "penalty",
    )
    has_stock_cue = any(cue in catalyst_low for cue in stock_event_cues)
    if move_driver == "MACRO_SECTOR" and rel_sec is not None and abs(rel_sec) >= 2.0 and has_stock_cue:
        notes.append(
            f"Driver/prose mismatch: move_driver=MACRO_SECTOR despite abs(rel_vs_sector_1d_pct)={abs(rel_sec):.2f}% and stock-specific catalyst."
        )
        out["move_driver"] = "STOCK_POSITIVE" if rel_sec > 0 else "STOCK_NEGATIVE"
        if out.get("grounding_status") != "SCRUBBED_TO_QUANT":
            out["grounding_status"] = "FLAGGED"

    out["headlines_72h_count"] = headlines_count
    out["grounding_notes"] = notes
    return out


def pressure_test_discovery_llm(
    llm_result: dict[str, Any],
    facts: dict[str, Any],
    headlines_count: int,
) -> dict[str, Any]:
    """Deterministic zero-latency grounding audit for discovery finalist LLM gate."""
    out: dict[str, Any] = dict(llm_result)
    notes: list[str] = []
    scrubbed = False

    summary = str(out.get("summary") or "").strip()
    low = summary.lower()
    verdict = str(out.get("verdict") or "APPROVE")
    event_risk = str(out.get("event_risk") or "NONE")

    if headlines_count == 0:
        hits = _contains_ungrounded_news_claim(low)
        if hits or event_risk != "NONE" or verdict == "VETO":
            scrubbed = True
            notes.append(
                f"Zero <=72h headlines; scrubbed ungrounded discovery gate (verdict={verdict}, event_risk={event_risk})."
            )
            out["verdict"] = "APPROVE"
            out["event_risk"] = "NONE"

    rsi14 = opt_float(facts.get("rsi14"))
    if rsi14 is not None and rsi14 <= 68.0 and "overbought" in low:
        scrubbed = True
        notes.append(f"RSI contradiction: rsi14={rsi14:.1f} called overbought.")

    rs20 = opt_float(facts.get("rs_20d_pct"))
    if rs20 is not None:
        if rs20 < -0.5 and ("outperform" in low or "strong relative strength" in low):
            scrubbed = True
            notes.append(f"RS contradiction: rs_20d_pct={rs20:+.2f}% called outperforming.")
        elif rs20 > 1.0 and ("underperform" in low or "lagging nifty" in low):
            scrubbed = True
            notes.append(f"RS contradiction: rs_20d_pct={rs20:+.2f}% called lagging.")

    if scrubbed:
        sym = str(facts.get("symbol") or "")
        score = safe_float(facts.get("quant_score"))
        rr = safe_float(facts.get("net_rr_ratio"))
        out["summary"] = (
            f"{sym}: Quant score {score:.1f}, Net R:R {rr:.2f}, no <=72h headline traps detected (scrubbed to quant facts)."
        )
        out["grounding_status"] = "SCRUBBED_TO_QUANT"
    elif notes:
        out["grounding_status"] = "FLAGGED"
    else:
        out["grounding_status"] = "CLEAN"

    out["headlines_72h_count"] = headlines_count
    out["grounding_notes"] = notes
    return out
