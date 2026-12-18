"""
gtt_swing.py - Unified Hybrid Daily ICICI Direct GTT Swing System (v3.1.2, 3-File Layout)
- Zero-flag hybrid routine: deterministic Python quant authority + bounded local LM Studio (qwen/qwen3.5-9b).
- Fail-fast pre-flight health check (GET /api/v1/models) exits with code 1 before downloading market data
  if LM Studio is unreachable or qwen/qwen3.5-9b is not loaded.
- Single deduplicated 1y yf.download batch across NIFTY 100 + held symbols + ^NSEI + ^INDIAVIX + NSE sector indices.
- Dynamic ATR-scaled discovery target min(8.0%, max(5.5%, 2.75 * atr_pct)) with symmetric Net R:R >= 1.00,
  explicit net_rr_worst_case, sector_capped_survivors trace logging, and lazy .calendar lockout.
- Holdings audit supports hold_mode ("POSITIONAL" + hold_until), 2-close 50-DMA confirmation (>1.5x ATR plunge
  override), exact INR pre-tax & post-STCG (20.8%, STT non-deductible) payoff_inr, NEAR_TARGET_CASH_READY flag,
  52W/60D high distance, vol_ratio_1d, sector-relative 1D move, .calendar checks, and stop-anchor trace audit.
- Bounded LLM layer evaluates <=72h headlines (yfinance 1.x + Google News RSS) on 4 holdings + discovery finalists
  (keeping VETO candidates flagged for manual review) + 1 portfolio correlator brief, all scrubbed by pressure_test.
- Writes exactly 1 output JSON (outputs/gtt_swing_YYYYMMDD_HHMM.json) and 1 trace JSON
  (traces/gtt_swing_trace_YYYYMMDD_HHMM.json) with strict CRLF (\r\n); stdout prints timed steps only.
"""
import datetime
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import median
import sys
import time
from typing import Any, cast

from gtt_core import (
    BASE_DIR,
    DEFAULT_BROKERAGE_PLAN,
    EST_DP_DEBIT_INR,
    IST,
    LLM_BASE_URL,
    LLM_COOLDOWN_SEC,
    LLM_MODEL,
    SECTOR_INDEX_MAP,
    LLMCallError,
    LLMUnavailableError,
    as_dict_list,
    as_str_dict,
    assert_llm_ready,
    calc_delivery_roundtrip_pct,
    call_lm_studio_json,
    compute_holding_payoff_inr,
    compute_prev_month_close,
    enforce_ltp_trigger_rule,
    fetch_recent_headlines,
    is_post_settlement,
    monthly_nse_tick_size,
    normalize_sector,
    now_ist,
    opt_float,
    pressure_test_discovery_llm,
    pressure_test_holding_llm,
    safe_float,
    snap_buy_gtt,
    snap_sell_gtt,
    snap_to_tick,
    split_adjust_ohlc,
    trading_days_between,
    write_json_crlf,
)

# =============================================================================================
# SECTION 1: CONSTANTS & SHARED HELPERS
# =============================================================================================
SCRIPT_VERSION = "v3.1.1"
DEFAULT_CACHE_PATH = BASE_DIR / "cache" / "nifty100_cache.json"
DEFAULT_STATE_PATH = BASE_DIR / "state" / "portfolio_state.json"
DEFAULT_OUT_DIR = BASE_DIR / "outputs"
DEFAULT_TRACE_DIR = BASE_DIR / "traces"

TOTAL_CAPITAL_INR = 100000.0
MAX_SLOTS = 4
MIN_ATR_PCT = 1.80
MAX_ATR_PCT = 2.60
RELATIVE_ATR_FLOOR_PCT = 2.10
RELATIVE_ATR_CEILING_PCT = 3.20
TARGET_MIN_PCT = 5.50
TARGET_MAX_PCT = 8.00
TARGET_ATR_MULT = 2.75
MAX_STOP_PCT = 4.00
MIN_NET_RR_RATIO = 1.00
MIN_RSI14 = 45.0
MAX_RSI14 = 68.0
MIN_TURNOVER_CR = 25.0
MAX_UNIT_PRICE_RATIO = 0.45  # Max 45% of slot budget per share (~Rs.11,250 on Rs.25k slot)
EVENT_LOCKOUT_DAYS = 12
MAX_NEW_PER_SECTOR = 1
MAX_CALENDAR_CHECKS = 40
TIME_STOP_TRADING_DAYS = 15
STOP_LIMIT_BUFFER_PCT = 0.0035
SWING_50DMA_CONSECUTIVE_CLOSES = 2
SWING_50DMA_PLUNGE_ATR_MULT = 1.50
NEAR_TARGET_PCT = 2.00
ENRICH_YFINANCE_BY_DEFAULT = True

HOLDING_LLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "move_driver": {
            "type": "string",
            "enum": ["MACRO_SECTOR", "STOCK_POSITIVE", "STOCK_NEGATIVE", "ROUTINE_NOISE"],
        },
        "risk_flag": {
            "type": "string",
            "enum": ["LOW", "MEDIUM", "HIGH"],
        },
        "catalyst_note": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["move_driver", "risk_flag", "catalyst_note", "summary"],
    "additionalProperties": False,
}

DISCOVERY_LLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["APPROVE", "CAUTION", "VETO"],
        },
        "event_risk": {
            "type": "string",
            "enum": ["NONE", "BOARD_MEETING", "MERGER_CORPORATE_ACTION", "EARNINGS_GAP", "REGULATORY_MACRO"],
        },
        "summary": {"type": "string"},
    },
    "required": ["verdict", "event_risk", "summary"],
    "additionalProperties": False,
}

PORTFOLIO_BRIEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "stance": {
            "type": "string",
            "enum": ["DEPLOY_ON_CASH", "PROTECT_GAINS", "DEFENSIVE_HOLD", "SIT_OUT"],
        },
        "headline": {"type": "string"},
        "priority_actions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "cash_deployment_pick": {"type": "string"},
    },
    "required": ["stance", "headline", "priority_actions", "cash_deployment_pick"],
    "additionalProperties": False,
}


@lru_cache(maxsize=1)
def _load_pandas() -> Any:
    import pandas as pd  # type: ignore[import-untyped]

    return pd


@lru_cache(maxsize=1)
def _load_yfinance() -> Any:
    import yfinance as yf  # type: ignore[import-untyped]

    return yf


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    return as_str_dict(raw)


def _is_active_status(raw_status: object) -> bool:
    return str(raw_status if raw_status is not None else "Active").strip().lower() in (
        "active",
        "open",
        "",
    )


def _coerce_to_date(val: object) -> datetime.date | None:
    """Parses datetime, date, pandas.Timestamp, numpy.datetime64, or ISO date strings safely."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, datetime.datetime):
        return val.date()
    if isinstance(val, datetime.date):
        return val
    date_attr = getattr(val, "date", None)
    if callable(date_attr):
        try:
            d = date_attr()
            if isinstance(d, datetime.datetime):
                return d.date()
            if isinstance(d, datetime.date):
                return d
        except Exception:
            pass
    try:
        text = str(val).strip()
        if not text or text.lower() in ("nat", "nan", "none"):
            return None
        return datetime.date.fromisoformat(text[:10])
    except Exception:
        return None


def _compute_wilder_atr14(df: Any) -> float:
    """Wilder's RMA (14-period) ATR matching NSE/TradingView standard."""
    try:
        pd = _load_pandas()
        prev_close: Any = df["Close"].shift(1)
        tr: Any = pd.concat(
            [
                df["High"] - df["Low"],
                (df["High"] - prev_close).abs(),
                (df["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr: Any = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
        return float(atr) if bool(pd.notna(atr)) else float((df["High"] - df["Low"]).tail(14).mean())
    except Exception:
        return 0.0


def _compute_rsi14_series(close_s: Any) -> float:
    try:
        pd = _load_pandas()
        delta: Any = close_s.diff()
        gain: Any = delta.clip(lower=0.0)
        loss: Any = -delta.clip(upper=0.0)
        avg_gain: Any = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss: Any = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs: Any = avg_gain / avg_loss.replace(0, float("nan"))
        rsi: Any = 100.0 - (100.0 / (1.0 + rs))
        val: Any = rsi.iloc[-1]
        return float(val) if bool(pd.notna(val)) else 50.0
    except Exception:
        return 50.0


def _holding_cost_basis(h: dict[str, Any]) -> float:
    explicit: object = h.get("cost_basis_inr")
    if explicit is not None:
        return safe_float(explicit)
    return safe_float(h.get("qty")) * safe_float(h.get("fill_price"))


def _summarize_portfolio_exposure(
    state_data: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], float, float, float, float | None]:
    """Single source of truth for holdings, active open_buy_gtts, sector counts, and committed capital."""
    holdings = as_dict_list(state_data.get("holdings"))
    active_open_buys = [
        o for o in as_dict_list(state_data.get("open_buy_gtts")) if _is_active_status(o.get("status"))
    ]
    sector_counts: dict[str, int] = {}
    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        if sym:
            sec = normalize_sector(sym, h.get("sector"))
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

    total_cap = safe_float(state_data.get("total_capital_inr")) or TOTAL_CAPITAL_INR
    cost_basis = round(sum(_holding_cost_basis(h) for h in holdings), 2)
    open_buys_val = round(
        sum(safe_float(o.get("qty")) * safe_float(o.get("limit_price") or o.get("limit")) for o in active_open_buys),
        2,
    )
    committed = round(cost_basis + open_buys_val, 2)
    available_cash = round(total_cap - committed, 2) if (holdings or state_data) else None
    return holdings, active_open_buys, sector_counts, total_cap, cost_basis, open_buys_val, available_cash


def _frame_last_1d_pct(df: Any) -> float | None:
    if df is None or getattr(df, "empty", True) or len(df) < 2:
        return None
    try:
        adj: Any = split_adjust_ohlc(df)
        c: Any = adj["Close"].astype(float)
        prev_c = opt_float(c.iloc[-2])
        last_c = opt_float(c.iloc[-1])
        if prev_c is None or last_c is None or prev_c <= 0:
            return None
        return round(((last_c - prev_c) / prev_c) * 100.0, 2)
    except Exception:
        return None


# =============================================================================================
# SECTION 2: UNIFIED MARKET DATA FETCH (SINGLE 1Y BATCH FOR DISCOVERY + HOLDINGS + SECTORS)
# =============================================================================================
def fetch_unified_yfinance_bars(
    discovery_symbols: list[str],
    holding_symbols: list[str],
    drop_today_bar: bool = False,
    today_date: datetime.date | None = None,
    period: str = "1y",
) -> tuple[dict[str, Any], str]:
    """Downloads one deduplicated 1y daily bar batch for NIFTY 100 + held symbols + indices + sector proxies."""
    seen: set[str] = set()
    equity_syms: list[str] = []
    for raw_sym in discovery_symbols + holding_symbols:
        sym = raw_sym.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            equity_syms.append(sym)

    if not equity_syms:
        return {}, "no_symbols"

    try:
        pd = _load_pandas()
        yf = _load_yfinance()
    except Exception as exc:
        return {}, f"yfinance_unavailable({exc})"

    sector_tickers = sorted(set(SECTOR_INDEX_MAP.values()))
    tickers = [f"{s}.NS" for s in equity_syms] + ["^NSEI", "^INDIAVIX"] + sector_tickers
    try:
        raw: Any = yf.download(
            tickers=tickers,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        return {}, f"yfinance_error({exc})"

    if raw is None or getattr(raw, "empty", True):
        return {}, "yfinance_empty"

    is_multi = isinstance(raw.columns, pd.MultiIndex)
    top_level: set[Any] = set(raw.columns.get_level_values(0)) if is_multi else set()
    frames: dict[str, Any] = {}

    for tkr_key in tickers:
        if not (is_multi and tkr_key in top_level):
            continue
        df_t: Any = raw[tkr_key]
        if df_t is None or getattr(df_t, "empty", True):
            continue
        try:
            cleaned: Any = df_t.dropna(subset=["Close"]).copy()
            if drop_today_bar and today_date is not None:
                bar_dates: Any = pd.Index([ts.date() for ts in cleaned.index])
                cleaned = cleaned.loc[bar_dates < today_date]
            if not cleaned.empty:
                frames[tkr_key] = cleaned
        except Exception:
            continue

    return frames, "ok"


# =============================================================================================
# SECTION 3: DISCOVERY ENGINE (NIFTY 100 BUY GTTs — DYNAMIC ATR TARGET POLICY)
# =============================================================================================
def _extract_universe_items(cache_data: dict[str, Any]) -> list[dict[str, Any]]:
    raw: object = (
        cache_data.get("constituents")
        if cache_data.get("constituents") is not None
        else (cache_data.get("stocks") if cache_data.get("stocks") is not None else cache_data.get("items"))
    )
    if not isinstance(raw, list):
        return []
    items: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    for entry in cast(list[object], raw):
        if isinstance(entry, dict):
            merged: dict[str, Any] = dict(cast(dict[str, Any], entry))
            for nested_key in ("metrics", "quant", "indicators", "bar"):
                nested: object = merged.get(nested_key)
                if isinstance(nested, dict):
                    for k, v in cast(dict[str, Any], nested).items():
                        merged.setdefault(k, v)
            sym = str(merged.get("symbol") or "").strip().upper()
            if sym and sym in seen_syms:
                continue
            if sym:
                seen_syms.add(sym)
                merged["symbol"] = sym
            items.append(merged)
        elif isinstance(entry, str) and entry.strip():
            sym = entry.strip().upper()
            if sym in seen_syms:
                continue
            seen_syms.add(sym)
            items.append({"symbol": sym, "company_name": sym})
    return items


def compute_relative_atr_max(
    items: list[dict[str, Any]],
    india_vix: float | None = None,
    base_max_pct: float = MAX_ATR_PCT,
    floor_pct: float = RELATIVE_ATR_FLOOR_PCT,
    ceiling_pct: float = RELATIVE_ATR_CEILING_PCT,
) -> tuple[float, dict[str, Any]]:
    """Computes a bounded market-relative ATR% ceiling from universe median ATR% and India VIX."""
    valid_atrs: list[float] = []
    for it in items:
        if it.get("_enrichment_failed"):
            continue
        v = safe_float(it.get("atr_pct"), 0.0)
        if v > 0:
            valid_atrs.append(v)

    med_atr = float(median(valid_atrs)) if valid_atrs else 2.00
    atr_ratio = med_atr / 2.00
    vix_clean = india_vix if (india_vix is not None and math.isfinite(india_vix) and india_vix > 0) else None
    vix_ratio = (vix_clean / 14.0) if vix_clean is not None else 1.0

    regime_factor = 0.65 * atr_ratio + 0.35 * vix_ratio
    raw_cap = base_max_pct * regime_factor
    effective_max_pct = max(floor_pct, min(ceiling_pct, round(raw_cap, 2)))

    meta: dict[str, Any] = {
        "mode": "relative_vix_and_median_atr",
        "base_max_atr_pct": base_max_pct,
        "floor_atr_pct": floor_pct,
        "ceiling_atr_pct": ceiling_pct,
        "universe_median_atr_pct": round(med_atr, 2),
        "india_vix": round(vix_clean, 2) if vix_clean is not None else None,
        "atr_ratio": round(atr_ratio, 4),
        "vix_ratio": round(vix_ratio, 4),
        "regime_factor": round(regime_factor, 4),
        "raw_max_atr_pct": round(raw_cap, 2),
        "effective_max_atr_pct": effective_max_pct,
    }
    return effective_max_pct, meta


def compute_dynamic_target_pct(atr_pct: float) -> float:
    """Option B dynamic ATR target: min(8.0%, max(5.5%, 2.75 * atr_pct))."""
    scaled = TARGET_ATR_MULT * max(0.0, atr_pct)
    return round(min(TARGET_MAX_PCT, max(TARGET_MIN_PCT, scaled)), 2)


def _compute_slot_size(
    limit_price: float | None,
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
    max_unit_price_ratio: float = MAX_UNIT_PRICE_RATIO,
) -> tuple[int, float, str | None]:
    if limit_price is None or not math.isfinite(limit_price) or limit_price <= 0:
        return 0, 0.0, "invalid_limit_price"
    slot_budget = total_capital_inr / max(1, max_slots)
    if limit_price > slot_budget:
        return 0, 0.0, "price_exceeds_slot_budget"
    if limit_price > slot_budget * max_unit_price_ratio:
        return 0, 0.0, f"high_unit_price_idle_cash_drag(>{int(max_unit_price_ratio * 100)}%_slot)"
    qty = int(slot_budget // limit_price)
    return qty, round(qty * limit_price, 2), None


def _extract_days_to_event_from_ticker(tkr_obj: Any, ref_date: datetime.date) -> int | None:
    """Best-effort upcoming event calendar hook (earnings/ex-dividend) returning non-negative days or None."""
    candidate_dates: list[datetime.date] = []
    try:
        cal: object = getattr(tkr_obj, "calendar", None)
        if isinstance(cal, dict):
            cal_dict = cast(dict[str, Any], cal)
            for k in ("Earnings Date", "Ex-Dividend Date", "Dividend Date"):
                vals: object = cal_dict.get(k)
                if isinstance(vals, (list, tuple)):
                    for v in cast(list[object] | tuple[object, ...], vals):
                        dt = _coerce_to_date(v)
                        if dt is not None:
                            candidate_dates.append(dt)
                else:
                    dt = _coerce_to_date(vals)
                    if dt is not None:
                        candidate_dates.append(dt)
        elif cal is not None and getattr(cal, "empty", True) is False:
            cal_df: Any = cal
            for _, row in cal_df.iterrows():
                for v in row.values:
                    dt = _coerce_to_date(v)
                    if dt is not None:
                        candidate_dates.append(dt)
    except Exception:
        pass

    future_days = [(d - ref_date).days for d in candidate_dates if (d - ref_date).days >= 0]
    return min(future_days) if future_days else None


def _compute_composite_quant_score(
    close_px: float,
    atr_pct: float,
    sma50: float,
    ema20: float | None,
    sma50_slope_pct: float,
    rsi14: float,
    rs_20d_pct: float,
    rs_60d_pct: float,
    vol_accum_ratio: float,
    stop_pct: float,
) -> float:
    """Deterministic 0-100 composite swing alpha score."""
    rs_blend = 0.60 * rs_20d_pct + 0.40 * rs_60d_pct
    rs_pts = max(0.0, min(35.0, 15.0 + rs_blend * 2.0))

    dist_50_pct = ((close_px - sma50) / sma50 * 100.0) if sma50 > 0 else 0.0
    if dist_50_pct <= 7.0:
        dist_pts = max(0.0, min(12.0, 6.0 + dist_50_pct * 0.9))
    else:
        dist_pts = max(2.0, 12.0 - (dist_50_pct - 7.0) * 1.1)
    ema_align_pts = 5.0 if (ema20 is not None and ema20 > 0 and close_px >= ema20 >= sma50) else 2.0
    slope_pts = max(0.0, min(8.0, 3.0 + sma50_slope_pct * 2.5))
    trend_pts = dist_pts + ema_align_pts + slope_pts

    rsi_pts = max(0.0, min(20.0, 20.0 - abs(rsi14 - 58.0) * 1.1))
    vol_pts = max(0.0, min(10.0, 4.0 + (vol_accum_ratio - 0.9) * 6.0))
    stop_pts = max(0.0, min(6.0, (MAX_STOP_PCT - stop_pct) * 3.0))
    atr_pts = max(0.0, min(4.0, 4.0 - abs(atr_pct - 2.25) * 3.5))

    return round(max(0.0, min(100.0, rs_pts + trend_pts + rsi_pts + vol_pts + stop_pts + atr_pts)), 1)


def compute_market_regime(
    nifty_df: Any,
    vix_close: float | None,
    breadth_above_50dma_pct: float | None,
    base_max_slots: int = MAX_SLOTS,
) -> dict[str, Any]:
    """Deterministic broad-market regime gate throttling slot exposure in choppy/risk-off tapes."""
    notes: list[str] = []
    vix_parsed = opt_float(vix_close)
    vix: float | None = round(vix_parsed, 2) if (vix_parsed is not None and vix_parsed > 0) else None
    breadth: float | None = round(breadth_above_50dma_pct, 1) if breadth_above_50dma_pct is not None else None
    regime: dict[str, Any] = {
        "label": "NEUTRAL",
        "effective_max_slots": base_max_slots,
        "nifty_close": None,
        "nifty_ema20": None,
        "nifty_sma50": None,
        "india_vix": vix,
        "breadth_above_50dma_pct": breadth,
        "notes": notes,
    }
    if nifty_df is None or getattr(nifty_df, "empty", True) or len(nifty_df) < 20:
        notes.append("NIFTY 50 benchmark unavailable; using base slot cap.")
        return regime

    c: Any = nifty_df["Close"].astype(float)
    n_close = float(c.iloc[-1])
    n_ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    n_sma50: float | None = float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else None
    regime["nifty_close"] = round(n_close, 2)
    regime["nifty_ema20"] = round(n_ema20, 2)
    regime["nifty_sma50"] = round(n_sma50, 2) if n_sma50 is not None else None

    if (vix is not None and vix > 20.0) or (
        n_sma50 is not None and n_close < n_sma50 and breadth is not None and breadth < 35.0
    ):
        regime["label"] = "RISK_OFF"
        regime["effective_max_slots"] = 0
        notes.append("Risk-off tape (VIX > 20 or NIFTY < 50-SMA with weak breadth <35%): sit out.")
    elif n_close >= n_ema20 and (breadth is None or breadth >= 50.0) and (vix is None or vix <= 18.0):
        regime["label"] = "RISK_ON"
        regime["effective_max_slots"] = base_max_slots
        notes.append("Healthy trend & breadth: full slot allocation enabled.")
    else:
        regime["label"] = "CAUTION"
        regime["effective_max_slots"] = min(base_max_slots, max(1, base_max_slots // 2))
        notes.append("Mixed trend/breadth or elevated VIX (18-20): throttled to half slots.")
    return regime


def _mark_enrichment_failed(item: dict[str, Any], reason: str) -> dict[str, Any]:
    """Marks a symbol as failed live enrichment and wipes stale bar/indicator fields so it is never screened."""
    copy_it: dict[str, Any] = dict(item)
    for stale_key in (
        "close",
        "ref_close",
        "prev_month_close",
        "atr14",
        "atr_pct",
        "ema10",
        "ema20",
        "sma50",
        "sma50_slope_10d_pct",
        "rsi14",
        "rs_20d_pct",
        "rs_60d_pct",
        "avg_traded_value_cr",
        "vol_accum_ratio",
        "swing_low_10d",
        "day_chg_pct",
        "days_to_event",
        "quant_score",
        "trigger",
        "initial_stop_trigger",
    ):
        copy_it.pop(stale_key, None)
    copy_it["_enrichment_failed"] = reason
    return copy_it


def build_discovery_enrichment(
    items: list[dict[str, Any]],
    frames: dict[str, Any],
    fetch_status: str,
    today_date: datetime.date | None = None,
    base_max_slots: int = MAX_SLOTS,
) -> tuple[list[dict[str, Any]], str | None, str, dict[str, str], dict[str, Any]]:
    """Computes split-adjusted discovery indicators and regime from pre-fetched daily bar frames."""
    failures: dict[str, str] = {}
    default_regime = compute_market_regime(None, None, None, base_max_slots=base_max_slots)

    symbols = [str(it.get("symbol") or "").strip().upper() for it in items if it.get("symbol")]
    if not symbols:
        return items, None, "no_symbols", failures, default_regime

    if fetch_status != "ok":
        failed_items: list[dict[str, Any]] = []
        for it in items:
            sym = str(it.get("symbol") or "").strip().upper()
            if sym:
                failures[sym] = fetch_status
            failed_items.append(_mark_enrichment_failed(it, fetch_status))
        return failed_items, None, fetch_status, failures, default_regime

    ref_dt = today_date if today_date is not None else now_ist().date()
    nifty_df: Any = frames.get("^NSEI")
    vix_df: Any = frames.get("^INDIAVIX")
    vix_raw = opt_float(vix_df["Close"].iloc[-1]) if (vix_df is not None and len(vix_df) > 0) else None
    vix_close: float | None = vix_raw if (vix_raw is not None and vix_raw > 0) else None

    nifty_ret_20 = 0.0
    nifty_ret_60 = 0.0
    if nifty_df is not None and len(nifty_df) >= 21:
        nc: Any = nifty_df["Close"].astype(float)
        nifty_ret_20 = (float(nc.iloc[-1]) / float(nc.iloc[-21]) - 1.0) * 100.0
        if len(nc) >= 61:
            nifty_ret_60 = (float(nc.iloc[-1]) / float(nc.iloc[-61]) - 1.0) * 100.0

    enriched_map: dict[str, dict[str, Any]] = {}
    latest_bar_dt: datetime.date | None = None
    above_50_cnt = 0
    valid_breadth_cnt = 0

    for sym in symbols:
        tkr = f"{sym}.NS"
        try:
            df_raw: Any = frames.get(tkr)
            if df_raw is None:
                failures[sym] = "no_bar_data"
                continue
            df_clean: Any = df_raw.dropna(subset=["Close", "High", "Low"]).copy()
            if len(df_clean) < 25:
                failures[sym] = f"insufficient_bars({len(df_clean)}<25)"
                continue
            raw_close_s: Any = df_clean["Close"].astype(float)
            close_px = float(raw_close_s.iloc[-1])
            if close_px <= 0 or not math.isfinite(close_px):
                failures[sym] = "invalid_close_bar"
                continue
            bar_dt: datetime.date = df_clean.index[-1].date()
            if latest_bar_dt is None or bar_dt > latest_bar_dt:
                latest_bar_dt = bar_dt

            df_adj: Any = split_adjust_ohlc(df_clean)
            adj_close_s: Any = df_adj["Close"].astype(float)
            adj_close_px = float(adj_close_s.iloc[-1])
            scale_to_raw = (close_px / adj_close_px) if adj_close_px > 0 else 1.0

            atr_adj = _compute_wilder_atr14(df_adj)
            atr_pct = round((atr_adj / adj_close_px) * 100.0, 2) if adj_close_px > 0 else 0.0
            atr_raw = round(close_px * (atr_pct / 100.0), 2)

            ema10_adj = float(adj_close_s.ewm(span=10, adjust=False).mean().iloc[-1])
            ema20_adj = float(adj_close_s.ewm(span=20, adjust=False).mean().iloc[-1])

            sma50_raw: float | None = None
            sma50_slope: float | None = None
            if len(adj_close_s) >= 50:
                sma50_s: Any = adj_close_s.rolling(50).mean()
                sma50_adj = float(sma50_s.iloc[-1])
                sma50_raw = round(sma50_adj * scale_to_raw, 2)
                if len(sma50_s) >= 60:
                    prev_sma50 = opt_float(sma50_s.iloc[-11])
                    if prev_sma50 is not None and prev_sma50 > 0:
                        sma50_slope = round(((sma50_adj / prev_sma50) - 1.0) * 100.0, 2)

            ema10_raw = round(ema10_adj * scale_to_raw, 2)
            ema20_raw = round(ema20_adj * scale_to_raw, 2)

            if sma50_raw is not None:
                valid_breadth_cnt += 1
                if close_px > sma50_raw:
                    above_50_cnt += 1

            ret_20 = (adj_close_px / float(adj_close_s.iloc[-21]) - 1.0) * 100.0 if len(adj_close_s) >= 21 else 0.0
            ret_60 = (adj_close_px / float(adj_close_s.iloc[-61]) - 1.0) * 100.0 if len(adj_close_s) >= 61 else ret_20
            rs_20 = round(ret_20 - nifty_ret_20, 2)
            rs_60 = round(ret_60 - nifty_ret_60, 2)
            day_chg = (
                round(((adj_close_px / float(adj_close_s.iloc[-2])) - 1.0) * 100.0, 2)
                if len(adj_close_s) >= 2 and float(adj_close_s.iloc[-2]) > 0
                else None
            )

            avg_turnover_cr: float | None = None
            vol_accum_ratio = 1.0
            if "Volume" in df_clean.columns:
                vol_s: Any = df_clean["Volume"].astype(float).fillna(0.0)
                tv_20 = float((raw_close_s * vol_s).tail(20).mean())
                avg_turnover_cr = round(tv_20 / 1e7, 2) if math.isfinite(tv_20) else None
                ratio_s: Any = (adj_close_s / raw_close_s.replace(0.0, float("nan"))).replace(
                    [float("inf"), float("-inf")], float("nan")
                ).ffill().bfill().fillna(1.0)
                adj_vol_s: Any = vol_s / ratio_s.replace(0.0, 1.0)
                full_diff: Any = adj_close_s.diff()
                tail_idx: Any = df_clean.index[-10:]
                tail_diff: Any = full_diff.loc[tail_idx]
                tail_vol: Any = adj_vol_s.loc[tail_idx]
                up_mask: Any = tail_diff > 0
                dn_mask: Any = tail_diff < 0
                up_vol = float(tail_vol.loc[up_mask].mean()) if bool(up_mask.any()) else 0.0
                dn_vol = float(tail_vol.loc[dn_mask].mean()) if bool(dn_mask.any()) else 0.0
                if dn_vol > 0:
                    vol_accum_ratio = round(up_vol / dn_vol, 2)

            swing_low_adj = float(df_adj["Low"].astype(float).tail(10).min())
            swing_low_10d = round(swing_low_adj * scale_to_raw, 2)
            prev_month_close = compute_prev_month_close(raw_close_s, ref_dt)

            enriched_map[sym] = {
                "close": round(close_px, 2),
                "prev_month_close": prev_month_close,
                "day_chg_pct": day_chg,
                "atr14": atr_raw,
                "atr_pct": atr_pct,
                "ema10": ema10_raw,
                "ema20": ema20_raw,
                "sma50": sma50_raw,
                "sma50_slope_10d_pct": sma50_slope,
                "rsi14": round(_compute_rsi14_series(adj_close_s), 1),
                "rs_20d_pct": rs_20,
                "rs_60d_pct": rs_60,
                "avg_traded_value_cr": avg_turnover_cr,
                "vol_accum_ratio": vol_accum_ratio,
                "swing_low_10d": swing_low_10d,
                "eod_bar_date": bar_dt.isoformat(),
                "days_to_event": None,
                "quant_score": None,
                "trigger": None,
                "initial_stop_trigger": None,
            }
        except Exception as exc:
            failures[sym] = f"parse_error({exc})"
            continue

    breadth_pct = (above_50_cnt / valid_breadth_cnt * 100.0) if valid_breadth_cnt > 0 else None
    regime = compute_market_regime(nifty_df, vix_close, breadth_pct, base_max_slots=base_max_slots)

    merged_items: list[dict[str, Any]] = []
    for it in items:
        sym = str(it.get("symbol") or "").strip().upper()
        if sym in enriched_map:
            copy_it: dict[str, Any] = dict(it)
            copy_it.pop("_enrichment_failed", None)
            copy_it.update(enriched_map[sym])
            merged_items.append(copy_it)
        elif sym in failures:
            merged_items.append(_mark_enrichment_failed(it, failures[sym]))
        else:
            merged_items.append(dict(it))

    return (
        merged_items,
        (latest_bar_dt.isoformat() if latest_bar_dt is not None else None),
        f"yfinance_ok({len(enriched_map)}/{len(symbols)})",
        failures,
        regime,
    )


def evaluate_candidate(
    item: dict[str, Any],
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
    min_net_rr: float = MIN_NET_RR_RATIO,
    max_atr_pct: float = MAX_ATR_PCT,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    reasons: list[str] = []
    symbol = str(item.get("symbol") or "").strip().upper()
    company_name = str(item.get("company_name") or item.get("companyName") or symbol).strip()
    if not symbol:
        return None, "missing_symbol", ["missing_symbol"]

    enrich_err: object = item.get("_enrichment_failed")
    if enrich_err:
        r_str = f"enrichment_failed({enrich_err})"
        return None, r_str, [r_str]

    raw_close: object = item.get("close") if item.get("close") is not None else item.get("ref_close")
    close_px = safe_float(raw_close, 0.0)
    if close_px <= 0:
        return None, "invalid_close", ["invalid_close"]

    turnover_cr: object = item.get("avg_traded_value_cr")
    if turnover_cr is not None:
        turnover_val = safe_float(turnover_cr, 0.0)
        if turnover_val < MIN_TURNOVER_CR:
            reasons.append(f"low_liquidity({turnover_val:.1f}Cr)")

    atr_pct = safe_float(item.get("atr_pct"), 0.0)
    eff_max_atr = safe_float(max_atr_pct, MAX_ATR_PCT)
    if atr_pct < MIN_ATR_PCT:
        reasons.append(f"slow_atr({atr_pct:.2f}%)")
    elif atr_pct > eff_max_atr:
        reasons.append(f"high_atr_whipsaw({atr_pct:.2f}%>{eff_max_atr:.2f}%)")

    sma50 = opt_float(item.get("sma50"))
    if sma50 is not None and sma50 > 0 and close_px < sma50:
        reasons.append("below_50dma")

    ema20 = opt_float(item.get("ema20"))
    if ema20 is not None and ema20 > 0 and sma50 is not None and sma50 > 0 and ema20 < sma50 * 0.995:
        reasons.append("ema20_below_50dma")

    sma50_slope_opt = opt_float(item.get("sma50_slope_10d_pct"))
    sma50_slope = sma50_slope_opt if sma50_slope_opt is not None else 0.0
    if sma50_slope_opt is not None and sma50_slope_opt < -0.25:
        reasons.append(f"falling_50dma({sma50_slope_opt:.2f}%)")

    rsi14_opt = opt_float(item.get("rsi14"))
    rsi14 = rsi14_opt if rsi14_opt is not None else 55.0
    if rsi14_opt is not None:
        if rsi14_opt < MIN_RSI14:
            reasons.append(f"weak_rsi({rsi14_opt:.1f})")
        elif rsi14_opt > MAX_RSI14:
            reasons.append(f"overbought_rsi({rsi14_opt:.1f})")

    days_to_event = opt_float(item.get("days_to_event"))
    if days_to_event is not None and 0 <= days_to_event <= EVENT_LOCKOUT_DAYS:
        reasons.append(f"event_lockout({int(days_to_event)}d)")

    tick, tick_source = monthly_nse_tick_size(item.get("prev_month_close"), fallback_price=close_px)

    atr_abs = safe_float(item.get("atr14"), close_px * (atr_pct / 100.0))
    atr_pullback = close_px - 0.45 * atr_abs
    ema10 = safe_float(item.get("ema10"), 0.0)
    raw_entry = max(atr_pullback, ema10) if (0 < ema10 < close_px) else atr_pullback
    raw_entry = max(close_px * 0.984, min(close_px * 0.996, raw_entry))

    trig, lim, note = snap_buy_gtt(raw_entry, ltp=close_px, tick=tick)
    if trig is None or lim is None:
        reasons.append("invalid_buy_gtt")
        return None, reasons[0], reasons

    atr_stop = lim - 1.50 * atr_abs
    swing_low = safe_float(item.get("swing_low_10d"), 0.0)
    if swing_low > 0 and swing_low < lim:
        structural_stop = min(atr_stop, swing_low - tick) if (lim - swing_low) <= 1.75 * atr_abs else atr_stop
    else:
        structural_stop = atr_stop

    snapped_stop_trig = snap_to_tick(structural_stop, tick, "down")
    if snapped_stop_trig is None or snapped_stop_trig <= 0 or snapped_stop_trig >= lim:
        reasons.append("invalid_stop_trigger")
        return None, reasons[0], reasons

    stop_buf = max(tick, snapped_stop_trig * STOP_LIMIT_BUFFER_PCT)
    snapped_stop_lim = snap_to_tick(snapped_stop_trig - stop_buf, tick, "down")
    if snapped_stop_lim is None or snapped_stop_lim >= snapped_stop_trig:
        snapped_stop_lim = snap_to_tick(snapped_stop_trig - tick, tick, "down")

    stop_pct = round(max(0.0, (lim - snapped_stop_trig) / lim * 100.0), 2)
    stop_lim_pct = (
        round(max(0.0, (lim - snapped_stop_lim) / lim * 100.0), 2) if snapped_stop_lim is not None else stop_pct
    )
    if stop_pct >= MAX_STOP_PCT:
        reasons.append(f"stop_risk_too_high({stop_pct:.2f}%)")

    qty, slot_val, size_err = _compute_slot_size(lim, total_capital_inr=total_capital_inr, max_slots=max_slots)
    if size_err is not None or qty < 1:
        reasons.append(size_err or "price_exceeds_slot_budget")
        return None, reasons[0], reasons

    target_pct = compute_dynamic_target_pct(atr_pct)
    tgt_trig, tgt_lim, _ = snap_sell_gtt(lim * (1.0 + target_pct / 100.0), ltp=close_px, side="TARGET_SELL", tick=tick)
    rs_20 = safe_float(item.get("rs_20d_pct"), 0.0)
    rs_60 = safe_float(item.get("rs_60d_pct"), 0.0)
    vol_accum = safe_float(item.get("vol_accum_ratio"), 1.0)

    quant_score = _compute_composite_quant_score(
        close_px=close_px,
        atr_pct=atr_pct,
        sma50=sma50 if (sma50 is not None and sma50 > 0) else close_px * 0.97,
        ema20=ema20 if (ema20 is not None and ema20 > 0) else None,
        sma50_slope_pct=sma50_slope,
        rsi14=rsi14,
        rs_20d_pct=rs_20,
        rs_60d_pct=rs_60,
        vol_accum_ratio=vol_accum,
        stop_pct=stop_pct,
    )

    rt_pct = calc_delivery_roundtrip_pct(brokerage_plan)
    dp_pct = (EST_DP_DEBIT_INR / max(1.0, slot_val)) * 100.0
    total_cost_pct = round(rt_pct + dp_pct, 2)

    est_days = round(max(1.5, target_pct / max(0.5, atr_pct)), 1)
    gross_trig_pct = ((tgt_trig - lim) / lim * 100.0) if (tgt_trig is not None and lim > 0) else target_pct
    net_reward_trig_pct = max(0.1, gross_trig_pct - total_cost_pct)
    net_risk_trig_pct = stop_pct + total_cost_pct
    net_rr = round(net_reward_trig_pct / net_risk_trig_pct, 2)

    gross_lim_pct = ((tgt_lim - lim) / lim * 100.0) if (tgt_lim is not None and lim > 0) else max(0.1, target_pct - 0.2)
    net_reward_lim_pct = max(0.1, gross_lim_pct - total_cost_pct)
    net_risk_lim_pct = stop_lim_pct + total_cost_pct
    net_rr_worst = round(net_reward_lim_pct / net_risk_lim_pct, 2)

    if min_net_rr > 0 and net_rr < min_net_rr:
        reasons.append(f"low_net_rr({net_rr:.2f}<{min_net_rr:.2f})")

    if reasons:
        return None, reasons[0], reasons

    sector = normalize_sector(symbol, item.get("sector"))

    remarks = (
        f"Score {quant_score:.1f} | RS20 {rs_20:+.1f}% | RSI {rsi14:.1f} | "
        f"ATR {atr_pct:.2f}% (cap {eff_max_atr:.2f}%) | Tgt +{target_pct:.2f}% | "
        f"Stop {stop_pct:.2f}% ({snapped_stop_trig:.2f}) | "
        f"Net R:R {net_rr:.2f} (worst {net_rr_worst:.2f}, {brokerage_plan}:{total_cost_pct:.2f}%)"
    )
    if note:
        remarks += f" | {note}"

    return {
        "symbol": symbol,
        "company_name": company_name,
        "sector": sector,
        "ref_close": round(close_px, 2),
        "tick_size": tick,
        "tick_source": tick_source,
        "atr_pct": round(atr_pct, 2),
        "effective_max_atr_pct": eff_max_atr,
        "rsi14": round(rsi14, 1),
        "rs_20d_pct": round(rs_20, 2),
        "rs_60d_pct": round(rs_60, 2),
        "quant_score": quant_score,
        "target_pct": target_pct,
        "est_days_to_target": est_days,
        "est_roundtrip_cost_pct": total_cost_pct,
        "net_rr_ratio": net_rr,
        "net_rr_worst_case": net_rr_worst,
        "trigger": trig,
        "limit_price": lim,
        "quantity": qty,
        "slot_value_inr": slot_val,
        "initial_stop_trigger": snapped_stop_trig,
        "initial_stop_limit": snapped_stop_lim,
        "initial_stop_pct": stop_pct,
        "initial_stop_limit_pct": stop_lim_pct,
        "target_trigger": tgt_trig,
        "target_limit": tgt_lim,
        "remarks": remarks,
    }, None, []


def _candidate_sort_key(cand: dict[str, Any]) -> tuple[float, float, float, str]:
    return (
        -safe_float(cand.get("quant_score")),
        -safe_float(cand.get("rs_20d_pct")),
        safe_float(cand.get("initial_stop_pct")),
        str(cand.get("symbol") or ""),
    )


def discover_opportunities(
    cache_data: dict[str, Any],
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
    effective_max_slots: int | None = None,
    lazy_calendar_ref_date: datetime.date | None = None,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
    min_net_rr: float = MIN_NET_RR_RATIO,
    india_vix: float | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    int,
    dict[str, Any],
]:
    raw_items = _extract_universe_items(cache_data)
    eff_max_atr, rel_atr_meta = compute_relative_atr_max(raw_items, india_vix=india_vix)

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in raw_items:
        rec, primary_reason, all_reasons = evaluate_candidate(
            item,
            total_capital_inr=total_capital_inr,
            max_slots=max_slots,
            brokerage_plan=brokerage_plan,
            min_net_rr=min_net_rr,
            max_atr_pct=eff_max_atr,
        )
        if rec is not None:
            candidates.append(rec)
        elif primary_reason:
            rejected.append({
                "symbol": str(item.get("symbol") or "").upper(),
                "reason": primary_reason,
                "all_reasons": all_reasons or [primary_reason],
            })

    candidates.sort(key=_candidate_sort_key)

    yf_mod: Any = None
    if lazy_calendar_ref_date is not None and candidates:
        try:
            yf_mod = _load_yfinance()
        except Exception:
            yf_mod = None

    target_slots = effective_max_slots if effective_max_slots is not None else max_slots
    selected: list[dict[str, Any]] = []
    unselected_survivors: list[dict[str, Any]] = []
    sector_capped_survivors: list[dict[str, Any]] = []
    new_sector_counts: dict[str, int] = {}
    calendar_checked = 0

    for idx, rec in enumerate(candidates):
        if len(selected) >= target_slots:
            unselected_survivors = candidates[idx:]
            break
        sec = str(rec["sector"])
        cap_reason: str | None = None
        if new_sector_counts.get(sec, 0) >= MAX_NEW_PER_SECTOR:
            cap_reason = f"sector_cap_new({sec})"

        if cap_reason is not None:
            rejected.append({"symbol": rec["symbol"], "reason": cap_reason, "all_reasons": [cap_reason]})
            sector_capped_survivors.append({
                "symbol": rec["symbol"],
                "sector": sec,
                "cap_reason": cap_reason,
                "quant_score": rec["quant_score"],
                "rs_20d_pct": rec["rs_20d_pct"],
                "atr_pct": rec["atr_pct"],
                "target_pct": rec["target_pct"],
                "trigger": rec["trigger"],
                "limit_price": rec["limit_price"],
                "initial_stop_trigger": rec["initial_stop_trigger"],
                "initial_stop_pct": rec["initial_stop_pct"],
                "net_rr_ratio": rec["net_rr_ratio"],
                "net_rr_worst_case": rec["net_rr_worst_case"],
            })
            continue

        if yf_mod is not None and lazy_calendar_ref_date is not None:
            if calendar_checked >= MAX_CALENDAR_CHECKS:
                r_str = "calendar_check_budget_reached"
                rejected.append({"symbol": rec["symbol"], "reason": r_str, "all_reasons": [r_str]})
                continue
            calendar_checked += 1
            d_ev: int | None
            try:
                d_ev = _extract_days_to_event_from_ticker(yf_mod.Ticker(f"{rec['symbol']}.NS"), lazy_calendar_ref_date)
            except Exception:
                d_ev = None
            if d_ev is not None and 0 <= d_ev <= EVENT_LOCKOUT_DAYS:
                r_str = f"event_lockout({d_ev}d)"
                rejected.append({"symbol": rec["symbol"], "reason": r_str, "all_reasons": [r_str]})
                continue
            if d_ev is not None:
                rec["days_to_event"] = d_ev

        selected.append(rec)
        new_sector_counts[sec] = new_sector_counts.get(sec, 0) + 1

    return selected, rejected, unselected_survivors, sector_capped_survivors, calendar_checked, rel_atr_meta


# =============================================================================================
# SECTION 4: ROTATION & DUAL-LEG OCO AUDIT ENGINE (POSITIONAL MODE, 2-CLOSE 50-DMA, PAYOFF INR)
# =============================================================================================
def _classify_sell_side(gtt: dict[str, Any], trig: float, ltp: float, fill: float = 0.0) -> str:
    """Uses explicit side first, then fill-price anchor (prevents gap-down stops turning into TARGET_SELL)."""
    explicit = str(gtt.get("side") or gtt.get("order_side") or gtt.get("leg_type") or "").strip().upper()
    if explicit in ("TARGET_SELL", "STOP_SELL"):
        return explicit
    if fill > 0:
        if trig < fill:
            return "STOP_SELL"
        if trig >= fill * 1.005:
            return "TARGET_SELL"
    return "TARGET_SELL" if trig >= ltp else "STOP_SELL"


def _collect_holding_sell_legs(
    holding: dict[str, Any],
    state: dict[str, Any],
    ltp: float,
    fill: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extracts both TARGET_SELL and STOP_SELL legs from active_oco_gtt, active_sell_gtt, and open_sell_gtts."""
    sym = str(holding.get("symbol") or "").strip().upper()
    icici = str(holding.get("icici_code") or sym).strip().upper()
    candidates: list[dict[str, Any]] = []

    oco = as_str_dict(holding.get("active_oco_gtt"))
    if oco and _is_active_status(oco.get("status")):
        for leg_key, forced_side in (("target_leg", "TARGET_SELL"), ("stop_leg", "STOP_SELL")):
            leg = as_str_dict(oco.get(leg_key))
            if leg and safe_float(leg.get("trigger_price")) > 0:
                leg_copy: dict[str, Any] = dict(leg)
                leg_copy.setdefault("side", forced_side)
                candidates.append(leg_copy)

    single = as_str_dict(holding.get("active_sell_gtt"))
    if single and _is_active_status(single.get("status")):
        candidates.append(single)

    for gtt in as_dict_list(state.get("open_sell_gtts")):
        if not _is_active_status(gtt.get("status")):
            continue
        g_sym = str(gtt.get("symbol") or "").strip().upper()
        g_code = str(gtt.get("icici_code") or "").strip().upper()
        if (
            (sym and g_sym == sym)
            or (icici and g_code == icici)
            or (sym and g_code == sym)
            or (icici and g_sym == icici)
        ):
            candidates.append(gtt)

    target_leg: dict[str, Any] | None = None
    stop_leg: dict[str, Any] | None = None
    for leg in candidates:
        trig = safe_float(leg.get("trigger_price"))
        if trig <= 0:
            continue
        side = _classify_sell_side(leg, trig, ltp, fill=fill)
        if side == "TARGET_SELL" and target_leg is None:
            target_leg = leg
        elif side == "STOP_SELL" and stop_leg is None:
            stop_leg = leg
    return target_leg, stop_leg


def count_unique_open_sell_gtts(state: dict[str, Any]) -> int:
    """Deduplicates open Sell GTTs across holdings & open_sell_gtts by canonicalizing symbol/icici_code & qty."""
    alias_to_canon: dict[str, str] = {}
    canon_to_qty: dict[str, int] = {}
    holdings = as_dict_list(state.get("holdings"))
    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        code = str(h.get("icici_code") or "").strip().upper()
        canon = sym or code
        h_qty = int(safe_float(h.get("qty")))
        if canon:
            if h_qty > 0:
                canon_to_qty[canon] = h_qty
            if sym:
                alias_to_canon[sym] = canon
            if code:
                alias_to_canon[code] = canon

    seen_keys: set[tuple[str, float, float, int]] = set()

    def _register(gtt: object, fallback_sym: str = "", fallback_code: str = "") -> None:
        gtt_dict = as_str_dict(gtt)
        if not gtt_dict or not _is_active_status(gtt_dict.get("status")):
            return
        trig = safe_float(gtt_dict.get("trigger_price"))
        if trig <= 0:
            return
        raw_sym = str(gtt_dict.get("symbol") or fallback_sym).strip().upper()
        raw_code = str(gtt_dict.get("icici_code") or fallback_code).strip().upper()
        canon = alias_to_canon.get(raw_sym) or alias_to_canon.get(raw_code) or raw_sym or raw_code
        lim = safe_float(gtt_dict.get("limit_price"))
        raw_qty = int(safe_float(gtt_dict.get("qty")))
        qty = raw_qty if raw_qty > 0 else canon_to_qty.get(canon, 0)
        seen_keys.add((canon, round(trig, 2), round(lim, 2), qty))

    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        code = str(h.get("icici_code") or "").strip().upper()
        h_qty = int(safe_float(h.get("qty")))
        single = as_str_dict(h.get("active_sell_gtt"))
        if single:
            s_copy: dict[str, Any] = dict(single)
            if int(safe_float(s_copy.get("qty"))) <= 0:
                s_copy["qty"] = h_qty
            _register(s_copy, fallback_sym=sym, fallback_code=code)
        oco = as_str_dict(h.get("active_oco_gtt"))
        if oco and _is_active_status(oco.get("status")):
            for leg_key in ("target_leg", "stop_leg"):
                leg = as_str_dict(oco.get(leg_key))
                if leg:
                    l_copy: dict[str, Any] = dict(leg)
                    if int(safe_float(l_copy.get("qty"))) <= 0:
                        l_copy["qty"] = h_qty
                    _register(l_copy, fallback_sym=sym, fallback_code=code)
    for gtt in as_dict_list(state.get("open_sell_gtts")):
        _register(gtt)

    return len(seen_keys)


def compute_state_age_hours(state: dict[str, Any], cur: datetime.datetime) -> float | None:
    raw: object = state.get("last_updated_ist")
    if not raw:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST)
        return round((cur - dt.astimezone(IST)).total_seconds() / 3600.0, 2)
    except Exception:
        return None


def _preserve_spread_limit(orig_trig: float, orig_lim: float, adj_trig: float, tick: float, side: str) -> float | None:
    """Preserves original trigger-limit spread when adjusting a trigger, instead of hardcoding ratio."""
    if orig_lim <= 0:
        return None
    if orig_trig > 0 and orig_trig > orig_lim:
        spread = max(tick, orig_trig - orig_lim)
        cand = snap_to_tick(adj_trig - spread, tick, "down")
    else:
        buf_pct = 0.0020 if side == "TARGET_SELL" else STOP_LIMIT_BUFFER_PCT
        cand = snap_to_tick(adj_trig - max(tick, adj_trig * buf_pct), tick, "down")
    if cand is None or cand >= adj_trig:
        cand = snap_to_tick(adj_trig - tick, tick, "down")
    return cand


def _compute_sector_peer_1d_medians(discovery_items: list[dict[str, Any]]) -> dict[str, float]:
    """Equal-weighted 1D % return median per sector from NIFTY 100 peers as benchmark fallback."""
    buckets: dict[str, list[float]] = {}
    for it in discovery_items:
        if it.get("_enrichment_failed"):
            continue
        sym = str(it.get("symbol") or "").strip().upper()
        chg = opt_float(it.get("day_chg_pct"))
        if not sym or chg is None:
            continue
        sec = normalize_sector(sym, it.get("sector"))
        buckets.setdefault(sec, []).append(chg)
    return {sec: round(float(median(vals)), 2) for sec, vals in buckets.items() if vals}


def build_holdings_enrichment(
    holdings: list[dict[str, Any]],
    frames: dict[str, Any],
    fetch_status: str,
    today_date: datetime.date | None = None,
    sector_peer_1d_map: dict[str, float] | None = None,
    check_calendar: bool = True,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Computes split-adjusted holding ATR/50-SMA/2-close/52W/60D/vol_ratio_1d/sector-rel/calendar metrics."""
    syms = [str(h.get("symbol") or "").strip().upper() for h in holdings if h.get("symbol")]
    if not syms:
        return {}, "no_holdings"
    if fetch_status != "ok":
        return {}, fetch_status

    ref_dt = today_date if today_date is not None else now_ist().date()
    nifty_1d = _frame_last_1d_pct(frames.get("^NSEI"))
    peer_map = sector_peer_1d_map or {}

    yf_mod: Any = None
    if check_calendar:
        try:
            yf_mod = _load_yfinance()
        except Exception:
            yf_mod = None

    sec_by_sym: dict[str, str] = {}
    for h in holdings:
        s = str(h.get("symbol") or "").strip().upper()
        if s:
            sec_by_sym[s] = normalize_sector(s, h.get("sector"))

    out: dict[str, dict[str, Any]] = {}
    for sym in syms:
        tkr = f"{sym}.NS"
        try:
            df_raw: Any = frames.get(tkr)
            if df_raw is None:
                continue
            df_clean: Any = df_raw.dropna(subset=["Close", "High", "Low"]).copy()
            if len(df_clean) < 15:
                continue

            raw_c: Any = df_clean["Close"].astype(float)
            close_px = float(raw_c.iloc[-1])

            df_adj: Any = split_adjust_ohlc(df_clean)
            adj_c: Any = df_adj["Close"].astype(float)
            adj_h: Any = df_adj["High"].astype(float)
            adj_l: Any = df_adj["Low"].astype(float)
            adj_close_px = float(adj_c.iloc[-1])
            scale_to_raw = (close_px / adj_close_px) if adj_close_px > 0 else 1.0

            atr14_adj = _compute_wilder_atr14(df_adj)
            atr14_raw = round(atr14_adj * scale_to_raw, 2)
            atr_pct = round((atr14_raw / close_px) * 100.0, 2) if close_px > 0 else 0.0
            ema20_raw = round(float(adj_c.ewm(span=20, adjust=False).mean().iloc[-1]) * scale_to_raw, 2)

            sma50_raw: float | None = None
            consec_below_50 = 0
            below_50_atr_mult = 0.0
            if len(adj_c) >= 50:
                sma50_s: Any = adj_c.rolling(50).mean()
                sma50_adj = float(sma50_s.iloc[-1])
                sma50_raw = round(sma50_adj * scale_to_raw, 2)
                for back in range(1, min(6, len(adj_c) - 48)):
                    c_val = opt_float(adj_c.iloc[-back])
                    s_val = opt_float(sma50_s.iloc[-back])
                    if c_val is not None and s_val is not None and c_val < s_val:
                        consec_below_50 += 1
                    else:
                        break
                if sma50_raw > close_px and atr14_raw > 0:
                    below_50_atr_mult = round((sma50_raw - close_px) / atr14_raw, 2)

            low_5d_raw = round(float(adj_l.tail(5).min()) * scale_to_raw, 2)
            high_60d_raw = round(float(adj_h.tail(min(60, len(adj_h))).max()) * scale_to_raw, 2)
            high_52w_raw = round(float(adj_h.tail(min(252, len(adj_h))).max()) * scale_to_raw, 2)
            dist_52w_pct = (
                round(((close_px - high_52w_raw) / high_52w_raw) * 100.0, 2) if high_52w_raw > 0 else None
            )

            day_chg_pct: float | None = None
            if len(adj_c) >= 2 and float(adj_c.iloc[-2]) > 0:
                day_chg_pct = round(((adj_close_px / float(adj_c.iloc[-2])) - 1.0) * 100.0, 2)

            vol_ratio_1d: float | None = None
            if "Volume" in df_clean.columns:
                vol_s: Any = df_clean["Volume"].astype(float).fillna(0.0)
                ratio_s: Any = (adj_c / raw_c.replace(0.0, float("nan"))).replace(
                    [float("inf"), float("-inf")], float("nan")
                ).ffill().bfill().fillna(1.0)
                adj_vol_s: Any = vol_s / ratio_s.replace(0.0, 1.0)
                if len(adj_vol_s) >= 21:
                    avg20 = float(adj_vol_s.iloc[-21:-1].mean())
                    if avg20 > 0:
                        vol_ratio_1d = round(float(adj_vol_s.iloc[-1]) / avg20, 2)

            sec = sec_by_sym.get(sym, "OTHER")
            sec_tkr = SECTOR_INDEX_MAP.get(sec)
            sec_bench_1d: float | None = _frame_last_1d_pct(frames.get(sec_tkr)) if sec_tkr else None
            sec_bench_src: str | None = f"yahoo_index({sec_tkr})" if (sec_tkr and sec_bench_1d is not None) else None
            if sec_bench_1d is None and sec in peer_map:
                sec_bench_1d = peer_map[sec]
                sec_bench_src = "nifty100_sector_median"

            rel_vs_sec: float | None = (
                round(day_chg_pct - sec_bench_1d, 2)
                if (day_chg_pct is not None and sec_bench_1d is not None)
                else None
            )

            days_to_event: int | None = None
            if yf_mod is not None:
                try:
                    days_to_event = _extract_days_to_event_from_ticker(yf_mod.Ticker(tkr), ref_dt)
                except Exception:
                    days_to_event = None

            out[sym] = {
                "eod_close": round(close_px, 2),
                "day_chg_pct": day_chg_pct,
                "nifty_1d_pct": nifty_1d,
                "sector_benchmark_1d_pct": sec_bench_1d,
                "sector_benchmark_source": sec_bench_src,
                "rel_vs_sector_1d_pct": rel_vs_sec,
                "vol_ratio_1d": vol_ratio_1d,
                "atr14": atr14_raw,
                "atr_pct": atr_pct,
                "ema20": ema20_raw,
                "sma50": sma50_raw,
                "consecutive_closes_below_50dma": consec_below_50,
                "below_50dma_atr_mult": below_50_atr_mult,
                "low_5d": low_5d_raw,
                "high_60d": high_60d_raw,
                "high_52w": high_52w_raw,
                "dist_to_52w_high_pct": dist_52w_pct,
                "prev_month_close": compute_prev_month_close(raw_c, ref_dt),
                "eod_bar_date": df_clean.index[-1].date().isoformat(),
                "days_to_event": days_to_event,
            }
        except Exception:
            continue

    return out, f"yfinance_ok({len(out)}/{len(syms)})"


def _compute_stepped_oco_plan(
    fill: float,
    ltp: float,
    qty: int,
    tick: float,
    high_close: float | None = None,
    existing_stop_trigger: float | None = None,
    atr14: float | None = None,
    low_5d: float | None = None,
    sma50: float | None = None,
    consecutive_closes_below_50dma: int = 0,
    below_50dma_atr_mult: float = 0.0,
    holding_days: int | None = None,
    has_target_leg: bool = False,
    has_stop_leg: bool = False,
    positional_active: bool = False,
    near_target_cash_ready: bool = False,
    max_stop_pct: float = MAX_STOP_PCT,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Computes stepped profit-protect stop ratchet with positional precedence, 2-close 50-DMA, and stop audit."""
    gain_pct = round(((ltp - fill) / fill) * 100.0, 2) if fill > 0 else 0.0
    rt_ex_dp_pct = calc_delivery_roundtrip_pct(brokerage_plan)
    slot_val = qty * fill
    dp_pct = (EST_DP_DEBIT_INR / slot_val) * 100.0 if slot_val > 0 else 0.0
    total_cost_pct = rt_ex_dp_pct + dp_pct
    net_gain_pct = round(gain_pct - total_cost_pct, 2)
    pos_vals = [v for v in (fill, ltp, high_close or 0.0) if v > 0]
    peak_px = max(pos_vals) if pos_vals else ltp
    initial_floor_pct = max_stop_pct - 0.5
    initial_floor = fill * (1.0 - initial_floor_pct / 100.0) if fill > 0 else ltp * 0.965
    net_breakeven_factor = 1.0 + (total_cost_pct + 0.10) / 100.0

    tier: str
    raw_stop: float
    raw_candidates: dict[str, float] = {}
    anchor_source: str

    if gain_pct >= 5.0:
        tier = "TIER2_PROFIT_PROTECT(>=+5%)"
        floor_lock = fill * 1.035
        atr_trail = (peak_px - 1.0 * atr14) if (atr14 is not None and atr14 > 0) else (peak_px * 0.978)
        raw_candidates["profit_lock_3_5pct"] = round(floor_lock, 2)
        raw_candidates["atr_1x_trail"] = round(atr_trail, 2)
        best_src = "profit_lock_3_5pct" if floor_lock >= atr_trail else "atr_1x_trail"
        best_val = max(floor_lock, atr_trail)
        if low_5d is not None and low_5d > 0 and low_5d < ltp:
            low5_cand = low_5d - tick
            raw_candidates["low_5d_minus_tick"] = round(low5_cand, 2)
            if low5_cand > best_val:
                best_val = low5_cand
                best_src = "low_5d_minus_tick"
        cap_val = ltp * 0.990
        raw_candidates["ltp_cap_99pct"] = round(cap_val, 2)
        if best_val > cap_val:
            raw_stop = cap_val
            anchor_source = f"{best_src}_capped_ltp_99pct"
        else:
            raw_stop = best_val
            anchor_source = best_src
    elif gain_pct >= 3.0:
        tier = "TIER1_NET_BREAKEVEN(+3%_to_+5%)"
        be_cand = fill * net_breakeven_factor
        peak_trail = min(peak_px * 0.970, ltp * 0.985)
        raw_candidates["net_breakeven"] = round(be_cand, 2)
        raw_candidates["peak_trail_capped"] = round(peak_trail, 2)
        best_src = "net_breakeven" if be_cand >= peak_trail else "peak_trail_capped"
        best_val = max(be_cand, peak_trail)
        cap_val = ltp * 0.990
        raw_candidates["ltp_cap_99pct"] = round(cap_val, 2)
        if best_val > cap_val:
            raw_stop = cap_val
            anchor_source = f"{best_src}_capped_ltp_99pct"
        else:
            raw_stop = best_val
            anchor_source = best_src
    else:
        tier = "TIER0_INITIAL_RISK(<+3%)"
        raw_candidates["initial_floor_fill_minus_3_5pct"] = round(initial_floor, 2)
        if atr14 is not None and atr14 > 0:
            atr_15 = ltp - 1.5 * atr14
            raw_candidates["ltp_minus_1_5x_atr"] = round(atr_15, 2)
            if atr_15 > initial_floor:
                raw_stop = atr_15
                anchor_source = "ltp_minus_1_5x_atr"
            else:
                raw_stop = initial_floor
                anchor_source = "initial_floor_fill_minus_3_5pct"
        else:
            raw_stop = initial_floor
            anchor_source = "initial_floor_fill_minus_3_5pct"

    if existing_stop_trigger is not None and existing_stop_trigger > 0 and existing_stop_trigger < ltp:
        raw_candidates["existing_stop_trigger"] = round(existing_stop_trigger, 2)
        if existing_stop_trigger > raw_stop:
            raw_stop = existing_stop_trigger
            anchor_source = "monotonic_existing_stop_trigger"

    stop_trig, stop_lim, stop_note = snap_sell_gtt(raw_stop, ltp=ltp, side="STOP_SELL", tick=tick)
    stop_dist_pct = round(max(0.0, ((ltp - (stop_trig or raw_stop)) / ltp) * 100.0), 2) if ltp > 0 else 0.0

    raw_tgt = max(fill * 1.055 if fill > 0 else ltp * 1.055, ltp * 1.015)
    tgt_trig, tgt_lim, _ = snap_sell_gtt(raw_tgt, ltp=ltp, side="TARGET_SELL", tick=tick)

    below_50dma = sma50 is not None and sma50 > 0 and ltp < sma50
    confirmed_50dma_break = below_50dma and (
        consecutive_closes_below_50dma >= SWING_50DMA_CONSECUTIVE_CLOSES
        or below_50dma_atr_mult > SWING_50DMA_PLUNGE_ATR_MULT
    )
    stop_breached = existing_stop_trigger is not None and existing_stop_trigger > 0 and ltp <= existing_stop_trigger
    initial_floor_breached = (not has_stop_leg) and fill > 0 and ltp <= initial_floor

    signal: str
    if positional_active:
        if gain_pct <= -max_stop_pct or stop_breached:
            signal = "POSITIONAL_HARD_RISK_REVIEW"
        elif near_target_cash_ready or gain_pct >= 5.0:
            signal = "PROFIT_PROTECT_OR_BOOK_TARGET"
        else:
            signal = "POSITIONAL_HOLD_ACTIVE"
    elif gain_pct <= -max_stop_pct or stop_breached or initial_floor_breached:
        signal = "BREACH_STOP_REVIEW"
    elif confirmed_50dma_break and gain_pct < 0.0:
        signal = "STRUCTURAL_BREAKDOWN_EXIT"
    elif below_50dma and gain_pct < 0.0:
        signal = "SUPPORT_TEST_WATCH"
    elif near_target_cash_ready or gain_pct >= 5.0:
        signal = "PROFIT_PROTECT_OR_BOOK_TARGET"
    elif holding_days is not None and holding_days >= TIME_STOP_TRADING_DAYS and gain_pct < 2.0:
        signal = "TIME_STOP_ROTATE_REVIEW"
    elif gain_pct >= 3.0 and (not has_stop_leg or (existing_stop_trigger or 0.0) < fill * (net_breakeven_factor - 0.001)):
        signal = "RATCHET_STOP_TO_BREAKEVEN"
    elif not has_stop_leg or not has_target_leg:
        signal = "CONVERT_TO_OCO_PROTECT"
    else:
        signal = "HOLD_OCO_VALID"

    plan: dict[str, Any] = {
        "ratchet_tier": tier,
        "brokerage_plan": brokerage_plan,
        "est_roundtrip_cost_pct": round(total_cost_pct, 2),
        "net_breakeven_price": snap_to_tick(fill * net_breakeven_factor, tick, "up") if fill > 0 else None,
        "unrealized_gain_pct": gain_pct,
        "est_net_gain_pct": net_gain_pct,
        "below_50dma": below_50dma,
        "consecutive_closes_below_50dma": consecutive_closes_below_50dma,
        "below_50dma_atr_mult": below_50dma_atr_mult,
        "holding_trading_days": holding_days,
        "recommended_oco_stop_trigger": stop_trig,
        "recommended_oco_stop_limit": stop_lim,
        "stop_distance_pct": stop_dist_pct,
        "recommended_oco_target_trigger": tgt_trig,
        "recommended_oco_target_limit": tgt_lim,
        "stop_note": stop_note,
    }
    stop_audit: dict[str, Any] = {
        "ratchet_tier": tier,
        "stop_anchor_source": anchor_source,
        "raw_stop_candidates": raw_candidates,
        "raw_stop_selected": round(raw_stop, 2),
        "snapped_stop_trigger": stop_trig,
        "snapped_stop_limit": stop_lim,
    }
    return plan, signal, stop_audit


def audit_and_evaluate(
    state: dict[str, Any],
    cur_dt: datetime.datetime | None = None,
    market_map: dict[str, dict[str, Any]] | None = None,
    max_stale_hours: float = 24.0,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    cur = cur_dt or now_ist()
    mkt = market_map or {}
    (
        holdings,
        open_buys_list,
        sector_exposure,
        total_cap,
        cost_basis,
        open_buys_val,
        _,
    ) = _summarize_portfolio_exposure(state)
    warnings_list: list[str] = []

    for o in open_buys_list:
        o_lim = safe_float(o.get("limit_price") or o.get("limit"))
        o_trig = safe_float(o.get("trigger_price") or o.get("trigger") or o_lim)
        o_ltp = opt_float(o.get("ltp"))
        if o_ltp is not None and o_trig > 0:
            tick, _ = monthly_nse_tick_size(o.get("prev_month_close"), o_ltp)
            _, was_adj, adj_note = enforce_ltp_trigger_rule(o_trig, o_ltp, side="BUY", tick=tick)
            if was_adj and adj_note:
                warnings_list.append(f"Open BUY GTT {o.get('symbol', '')}: {adj_note}")

    committed = round(cost_basis + open_buys_val, 2)
    age_hrs = compute_state_age_hours(state, cur)

    if len(holdings) == 0:
        warnings_list.append("No holdings found in portfolio_state.json.")
    if age_hrs is not None:
        if age_hrs > max_stale_hours:
            warnings_list.append(f"State is stale ({age_hrs:.2f}h > {max_stale_hours:.1f}h threshold).")
        elif age_hrs < -0.1:
            warnings_list.append(f"State timestamp is in the future ({age_hrs:.2f}h); check last_updated_ist.")
    if committed > total_cap:
        warnings_list.append(f"Committed Rs.{committed:,.2f} exceeds capital cap Rs.{total_cap:,.2f}.")

    evaluations: list[dict[str, Any]] = []
    stop_audit_map: dict[str, dict[str, Any]] = {}
    unprotected_count = 0
    missing_entry_date_count = 0

    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        icici = str(h.get("icici_code") or sym).strip().upper()
        sec = normalize_sector(sym, h.get("sector"))

        qty = int(safe_float(h.get("qty")))
        fill = safe_float(h.get("fill_price"))
        m_info: dict[str, Any] = mkt.get(sym, {})
        ltp = safe_float(m_info.get("eod_close") or h.get("ltp") or fill)
        tick, tick_src = monthly_nse_tick_size(
            m_info.get("prev_month_close") if m_info.get("prev_month_close") is not None else h.get("prev_month_close"),
            fallback_price=ltp,
        )

        hold_mode_raw = str(h.get("hold_mode") or "SWING").strip().upper()
        hold_mode = "POSITIONAL" if hold_mode_raw == "POSITIONAL" else "SWING"
        hold_until_raw: object = h.get("hold_until")
        hold_until_dt = _coerce_to_date(hold_until_raw)
        hold_until_iso = hold_until_dt.isoformat() if hold_until_dt is not None else None
        positional_active = hold_mode == "POSITIONAL" and (hold_until_dt is None or cur.date() <= hold_until_dt)
        catalyst_note_raw: object = h.get("catalyst_note")
        state_catalyst_note = (
            str(catalyst_note_raw).strip() if (catalyst_note_raw is not None and str(catalyst_note_raw).strip()) else None
        )

        target_leg, stop_leg = _collect_holding_sell_legs(h, state, ltp=ltp, fill=fill)
        notes: list[str] = []

        if hold_mode == "POSITIONAL" and hold_until_dt is not None and cur.date() > hold_until_dt:
            notes.append(f"Positional hold_until ({hold_until_iso}) has elapsed; reverted to SWING exit rules.")

        if qty <= 0 or fill <= 0:
            warnings_list.append(f"{sym}: Invalid holding qty ({qty}) or fill_price ({fill:.2f}).")
            notes.append(f"Invalid holding qty ({qty}) or fill_price ({fill:.2f}); DP drag skipped.")

        val_tgt_trig: float | None = None
        val_tgt_lim: float | None = None
        tgt_partial = False
        active_tgt_trig_raw: float | None = None
        active_tgt_lim_raw: float | None = None
        if target_leg is not None:
            t_tr = safe_float(target_leg.get("trigger_price"))
            t_lm = safe_float(target_leg.get("limit_price"))
            active_tgt_trig_raw = t_tr if t_tr > 0 else None
            active_tgt_lim_raw = t_lm if t_lm > 0 else active_tgt_trig_raw
            t_qty = int(safe_float(target_leg.get("qty")))
            adj_t, was_adj_t, note_t = enforce_ltp_trigger_rule(t_tr, ltp=ltp, side="TARGET_SELL", tick=tick)
            val_tgt_trig = adj_t
            val_tgt_lim = _preserve_spread_limit(t_tr, t_lm, adj_t, tick, "TARGET_SELL") if was_adj_t else t_lm
            if was_adj_t and note_t:
                notes.append(note_t)
            if t_tr > 0 and t_lm > 0 and t_lm >= t_tr:
                notes.append(f"Invalid TARGET_SELL limit ({t_lm:.2f} >= trigger {t_tr:.2f}); limit must sit below trigger.")
            if qty > 0 and 0 < t_qty < qty:
                tgt_partial = True
                notes.append(f"Partial TARGET_SELL qty ({t_qty}/{qty} shares covered).")

        val_stp_trig: float | None = None
        val_stp_lim: float | None = None
        stp_partial = False
        if stop_leg is not None:
            s_tr = safe_float(stop_leg.get("trigger_price"))
            s_lm = safe_float(stop_leg.get("limit_price"))
            s_qty = int(safe_float(stop_leg.get("qty")))
            adj_s, was_adj_s, note_s = enforce_ltp_trigger_rule(s_tr, ltp=ltp, side="STOP_SELL", tick=tick)
            val_stp_trig = adj_s
            val_stp_lim = _preserve_spread_limit(s_tr, s_lm, adj_s, tick, "STOP_SELL") if was_adj_s else s_lm
            if was_adj_s and note_s:
                notes.append(note_s)
            if s_tr > 0:
                if s_lm <= 0 or s_lm >= s_tr:
                    notes.append(
                        f"Invalid STOP_SELL limit ({s_lm:.2f} vs trigger {s_tr:.2f}); limit must be > 0 and < trigger."
                    )
                else:
                    buf_pct = ((s_tr - s_lm) / s_tr) * 100.0
                    if buf_pct < 0.25:
                        notes.append(
                            f"Tight STOP_SELL limit buffer ({buf_pct:.2f}% < 0.25%); consider widening limit to avoid gap-down skip."
                        )
            if ltp > 0 and 0 < s_tr < ltp:
                prox_pct = ((ltp - s_tr) / ltp) * 100.0
                if prox_pct <= 0.35:
                    notes.append(
                        f"Active STOP_SELL trigger is razor-close to LTP ({prox_pct:.2f}%); monitor open closely."
                    )
            if qty > 0 and 0 < s_qty < qty:
                stp_partial = True
                notes.append(f"Partial STOP_SELL qty ({s_qty}/{qty} shares covered).")
                warnings_list.append(f"{sym}: Active STOP_SELL covers only {s_qty}/{qty} shares.")

        if target_leg is not None and stop_leg is not None:
            if stp_partial:
                oco_status = "PARTIAL_STOP_COVERAGE"
                unprotected_count += 1
            elif tgt_partial:
                oco_status = "PARTIAL_TARGET_COVERAGE"
            else:
                oco_status = "OCO_PROTECTED"
        elif target_leg is not None and stop_leg is None:
            oco_status = "CRITICAL_UNPROTECTED_NO_STOP"
            unprotected_count += 1
            warnings_list.append(
                f"{sym}: Active TARGET_SELL only (no exchange STOP_SELL leg). Convert to OCO GTT."
            )
        elif stop_leg is not None and target_leg is None:
            if stp_partial:
                oco_status = "PARTIAL_STOP_NO_TARGET"
                unprotected_count += 1
            else:
                oco_status = "MISSING_TARGET_LEG"
            notes.append("Active STOP_SELL only; consider converting to dual-leg OCO with upside target.")
        else:
            oco_status = "CRITICAL_NO_SELL_GTT"
            unprotected_count += 1
            warnings_list.append(f"{sym}: No active Sell/OCO GTT on exchange.")

        raw_entry: object = h.get("entry_date") or h.get("buy_date")
        entry_iso = str(raw_entry) if (raw_entry is not None and str(raw_entry).strip()) else None
        h_days = trading_days_between(entry_iso, cur.date())
        if h_days is None:
            missing_entry_date_count += 1
            notes.append("Missing entry_date in portfolio_state.json; 15-session time-stop inactive.")

        high_c = opt_float(h.get("highest_close_since_entry"))
        high_close = high_c if (high_c is not None and high_c > 0) else None
        existing_stop_val = safe_float(stop_leg.get("trigger_price")) if stop_leg is not None else None

        near_ready_pre = (
            active_tgt_trig_raw is not None
            and ltp > 0
            and (((active_tgt_trig_raw - ltp) / ltp) * 100.0 <= NEAR_TARGET_PCT)
        )
        plan, rot_signal, stop_audit = _compute_stepped_oco_plan(
            fill=fill,
            ltp=ltp,
            qty=qty,
            tick=tick,
            high_close=high_close,
            existing_stop_trigger=existing_stop_val,
            atr14=opt_float(m_info.get("atr14")),
            low_5d=opt_float(m_info.get("low_5d")),
            sma50=opt_float(m_info.get("sma50")),
            consecutive_closes_below_50dma=int(safe_float(m_info.get("consecutive_closes_below_50dma"), 0.0)),
            below_50dma_atr_mult=safe_float(m_info.get("below_50dma_atr_mult"), 0.0),
            holding_days=h_days,
            has_target_leg=target_leg is not None,
            has_stop_leg=(stop_leg is not None and not stp_partial),
            positional_active=positional_active,
            near_target_cash_ready=near_ready_pre,
            brokerage_plan=brokerage_plan,
        )
        stop_audit_map[sym] = stop_audit

        payoff_tgt_px = active_tgt_lim_raw if active_tgt_lim_raw is not None else opt_float(plan.get("recommended_oco_target_limit"))
        payoff_inr = compute_holding_payoff_inr(
            qty=qty,
            fill_price=fill,
            ltp=ltp,
            target_price=payoff_tgt_px,
            active_target_trigger=active_tgt_trig_raw,
            brokerage_plan=brokerage_plan,
            near_target_pct=NEAR_TARGET_PCT,
        )
        if payoff_inr["near_target_cash_ready"]:
            notes.append(
                f"NEAR_TARGET_CASH_READY: {payoff_inr['dist_to_active_target_pct']:+.2f}% to target "
                f"(frees ~Rs.{safe_float(payoff_inr.get('cash_freed_on_target_inr')):,.0f})."
            )

        d_ev_hold = m_info.get("days_to_event")
        if d_ev_hold is not None:
            d_ev_i = int(safe_float(d_ev_hold, -1.0))
            if 0 <= d_ev_i <= EVENT_LOCKOUT_DAYS:
                notes.append(f"Upcoming calendar event in {d_ev_i}d; review stop/target ahead of event.")

        market_context: dict[str, Any] = {
            "day_chg_pct": m_info.get("day_chg_pct"),
            "nifty_1d_pct": m_info.get("nifty_1d_pct"),
            "sector_benchmark_1d_pct": m_info.get("sector_benchmark_1d_pct"),
            "sector_benchmark_source": m_info.get("sector_benchmark_source"),
            "rel_vs_sector_1d_pct": m_info.get("rel_vs_sector_1d_pct"),
            "vol_ratio_1d": m_info.get("vol_ratio_1d"),
            "ema20": m_info.get("ema20"),
            "sma50": m_info.get("sma50"),
            "high_60d": m_info.get("high_60d"),
            "high_52w": m_info.get("high_52w"),
            "dist_to_52w_high_pct": m_info.get("dist_to_52w_high_pct"),
            "days_to_event": d_ev_hold,
        }

        evaluations.append({
            "symbol": sym,
            "icici_code": icici,
            "sector": sec,
            "hold_mode": hold_mode,
            "hold_until": hold_until_iso,
            "positional_active": positional_active,
            "state_catalyst_note": state_catalyst_note,
            "qty": qty,
            "fill_price": fill,
            "ltp": ltp,
            "tick_size": tick,
            "tick_source": tick_src,
            "oco_protection_status": oco_status,
            "active_target_leg": (
                {
                    "trigger_price": safe_float(target_leg.get("trigger_price")),
                    "limit_price": safe_float(target_leg.get("limit_price")),
                    "validated_trigger": val_tgt_trig,
                    "validated_limit": val_tgt_lim,
                }
                if target_leg is not None
                else None
            ),
            "active_stop_leg": (
                {
                    "trigger_price": safe_float(stop_leg.get("trigger_price")),
                    "limit_price": safe_float(stop_leg.get("limit_price")),
                    "validated_trigger": val_stp_trig,
                    "validated_limit": val_stp_lim,
                }
                if stop_leg is not None
                else None
            ),
            "payoff_inr": payoff_inr,
            "market_context": market_context,
            "oco_plan": plan,
            "rotation_signal": rot_signal,
            "notes": notes,
        })

    for sec_name, cnt in sector_exposure.items():
        if cnt > 2:
            warnings_list.append(f"High sector concentration: {cnt} holdings in {sec_name}.")

    audit: dict[str, Any] = {
        "state_age_hours": age_hrs,
        "post_settlement": is_post_settlement(cur),
        "brokerage_plan": brokerage_plan,
        "est_roundtrip_ex_dp_pct": calc_delivery_roundtrip_pct(brokerage_plan),
        "holdings_evaluated": len(holdings),
        "unprotected_holdings_count": unprotected_count,
        "missing_entry_date_count": missing_entry_date_count,
        "open_buy_gtts_tracked": len(open_buys_list),
        "open_sell_gtts_tracked": count_unique_open_sell_gtts(state),
        "sector_exposure": sector_exposure,
        "total_capital_inr": total_cap,
        "holdings_cost_basis_inr": cost_basis,
        "open_buy_gtts_value_inr": open_buys_val,
        "total_committed_inr": committed,
        "remaining_cash_inr": round(total_cap - committed, 2),
        "over_cap": committed > total_cap,
        "warnings": warnings_list,
    }
    return audit, evaluations, stop_audit_map


# =============================================================================================
# SECTION 5: BOUNDED LOCAL LLM ANALYST (NEWS FETCH + HOLDINGS + DISCOVERY GATE + BRIEF)
# =============================================================================================
def _fetch_shortlist_news(
    evaluations: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    cur: datetime.datetime,
    company_name_map: dict[str, str] | None = None,
    enable_rss: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[str]]]:
    """Fetches <=72h headlines strictly for held symbols + selected discovery finalists."""
    yf_mod: Any = None
    try:
        yf_mod = _load_yfinance()
    except Exception:
        yf_mod = None

    name_lookup = company_name_map or {}
    targets: dict[str, str] = {}
    for h in evaluations:
        sym = str(h.get("symbol") or "").strip().upper()
        if sym:
            targets[sym] = str(h.get("company_name") or name_lookup.get(sym) or sym)
    for c in selected:
        sym = str(c.get("symbol") or "").strip().upper()
        if sym:
            targets[sym] = str(c.get("company_name") or name_lookup.get(sym) or sym)

    news_map: dict[str, list[dict[str, Any]]] = {}
    errors_map: dict[str, list[str]] = {}
    for sym, comp in targets.items():
        items, errs = fetch_recent_headlines(
            symbol=sym,
            company_name=comp,
            cur_dt=cur,
            yf_mod=yf_mod,
            enable_rss=enable_rss,
        )
        news_map[sym] = items
        if errs:
            errors_map[sym] = errs
    return news_map, errors_map


def _run_llm_analysis(
    chat_url: str,
    evaluations: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    audit: dict[str, Any],
    regime: dict[str, Any],
    news_map: dict[str, list[dict[str, Any]]],
    model: str = LLM_MODEL,
    cooldown_sec: float = LLM_COOLDOWN_SEC,
    trace_out: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Runs bounded non-thinking Qwen calls on holdings, finalists (keep VETO flagged), and portfolio brief."""
    call_logs: list[dict[str, Any]] = []
    scrubbed_count = 0
    veto_symbols: list[str] = []
    llm_trace: dict[str, Any] = trace_out if trace_out is not None else {}
    llm_trace.clear()
    llm_trace.update({
        "model": model,
        "calls_count": 0,
        "scrubbed_count": 0,
        "veto_symbols_kept_flagged": veto_symbols,
        "calls": call_logs,
    })

    def _sync_trace() -> None:
        llm_trace["calls_count"] = len(call_logs)
        llm_trace["scrubbed_count"] = scrubbed_count

    def _pause() -> None:
        if cooldown_sec > 0:
            time.sleep(cooldown_sec)

    hold_sys = (
        "You are a concise Indian equity swing risk analyst. Rely ONLY on the provided JSON facts and <=72h headlines. "
        "NEVER invent numbers, news, earnings, or corporate actions when headlines are empty. "
        "Respect hold_mode='POSITIONAL' and do not urge short-term swing exits for active positional holds."
    )
    for idx, h in enumerate(evaluations):
        sym = str(h["symbol"])
        plan = as_str_dict(h.get("oco_plan"))
        ctx = as_str_dict(h.get("market_context"))
        payoff = as_str_dict(h.get("payoff_inr"))
        headlines = news_map.get(sym, [])
        facts: dict[str, Any] = {
            "symbol": sym,
            "sector": h["sector"],
            "hold_mode": h["hold_mode"],
            "hold_until": h["hold_until"],
            "positional_active": h["positional_active"],
            "state_catalyst_note": h["state_catalyst_note"],
            "unrealized_gain_pct": plan.get("unrealized_gain_pct"),
            "est_net_gain_pct": plan.get("est_net_gain_pct"),
            "below_50dma": plan.get("below_50dma"),
            "consecutive_closes_below_50dma": plan.get("consecutive_closes_below_50dma"),
            "day_chg_pct": ctx.get("day_chg_pct"),
            "nifty_1d_pct": ctx.get("nifty_1d_pct"),
            "sector_benchmark_1d_pct": ctx.get("sector_benchmark_1d_pct"),
            "rel_vs_sector_1d_pct": ctx.get("rel_vs_sector_1d_pct"),
            "vol_ratio_1d": ctx.get("vol_ratio_1d"),
            "dist_to_52w_high_pct": ctx.get("dist_to_52w_high_pct"),
            "days_to_event": ctx.get("days_to_event"),
            "near_target_cash_ready": payoff.get("near_target_cash_ready"),
            "rotation_signal": h["rotation_signal"],
            "headlines_72h": [hl["title"] for hl in headlines],
        }
        c_t0 = time.perf_counter()
        try:
            raw_res, tel = call_lm_studio_json(
                chat_url=chat_url,
                system_prompt=hold_sys,
                user_prompt=json.dumps(facts, ensure_ascii=False),
                schema_name="holding_analysis",
                json_schema=HOLDING_LLM_SCHEMA,
                model=model,
                max_tokens=512,
            )
        except LLMCallError as exc:
            raise LLMCallError(f"{exc} [symbol={sym}]", trace_status=exc.trace_status) from exc
        tel["symbol"] = sym
        tel["elapsed_sec"] = round(time.perf_counter() - c_t0, 2)
        checked = pressure_test_holding_llm(raw_res, facts, len(headlines))
        if checked.get("grounding_status") == "SCRUBBED_TO_QUANT":
            scrubbed_count += 1
        tel["grounding_status"] = checked["grounding_status"]
        call_logs.append(tel)
        _sync_trace()
        h["llm_analysis"] = checked
        if idx < len(evaluations) - 1 or selected:
            _pause()

    disc_sys = (
        "You are an Indian equity corporate-action and headline-trap gatekeeper for swing Buy GTTs. "
        "Rely ONLY on the provided JSON facts and <=72h headlines. NEVER invent events when headlines are empty. "
        "Use VETO for imminent board meetings, mergers/record dates, regulatory/fraud shocks, or earnings gap traps; "
        "use CAUTION for moderate macro/cost headwinds; use APPROVE when headlines are clean or empty."
    )
    for idx, c in enumerate(selected):
        sym = str(c["symbol"])
        headlines = news_map.get(sym, [])
        facts_c: dict[str, Any] = {
            "symbol": sym,
            "company_name": c["company_name"],
            "sector": c["sector"],
            "quant_score": c["quant_score"],
            "rs_20d_pct": c["rs_20d_pct"],
            "rs_60d_pct": c["rs_60d_pct"],
            "rsi14": c["rsi14"],
            "atr_pct": c["atr_pct"],
            "target_pct": c["target_pct"],
            "net_rr_ratio": c["net_rr_ratio"],
            "days_to_event": c.get("days_to_event"),
            "headlines_72h": [hl["title"] for hl in headlines],
        }
        c_t0 = time.perf_counter()
        try:
            raw_res, tel = call_lm_studio_json(
                chat_url=chat_url,
                system_prompt=disc_sys,
                user_prompt=json.dumps(facts_c, ensure_ascii=False),
                schema_name="discovery_gate",
                json_schema=DISCOVERY_LLM_SCHEMA,
                model=model,
                max_tokens=512,
            )
        except LLMCallError as exc:
            raise LLMCallError(f"{exc} [symbol={sym}]", trace_status=exc.trace_status) from exc
        tel["symbol"] = sym
        tel["elapsed_sec"] = round(time.perf_counter() - c_t0, 2)
        checked_c = pressure_test_discovery_llm(raw_res, facts_c, len(headlines))
        if checked_c.get("grounding_status") == "SCRUBBED_TO_QUANT":
            scrubbed_count += 1
        if checked_c.get("verdict") == "VETO":
            veto_symbols.append(sym)
        tel["grounding_status"] = checked_c["grounding_status"]
        tel["verdict"] = checked_c["verdict"]
        call_logs.append(tel)
        _sync_trace()
        c["llm_gate"] = checked_c
        if idx < len(selected) - 1:
            _pause()

    _pause()

    brief_sys = (
        "You are a concise swing portfolio desk lead. Synthesize the provided Python-verified portfolio and "
        "discovery finalist summaries into a strict JSON brief with at most 3 concrete priority_actions. "
        "Do NOT alter prices or recommend deploying cash into any candidate whose llm_gate verdict is VETO. "
        "Respect POSITIONAL holds and highlight any NEAR_TARGET_CASH_READY holding. "
        "NEVER label profit-protection or target-booking actions on holdings with net_gain_pct > 0 as "
        "'EXECUTE_STOP_LOSS'; use 'LOCK_GAINS_OR_CONVERT_OCO' instead."
    )
    compact_holdings: list[dict[str, Any]] = [
        {
            "symbol": h["symbol"],
            "hold_mode": h["hold_mode"],
            "hold_until": h["hold_until"],
            "oco_status": h["oco_protection_status"],
            "signal": h["rotation_signal"],
            "net_gain_pct": as_str_dict(h.get("oco_plan")).get("est_net_gain_pct"),
            "near_target_cash_ready": as_str_dict(h.get("payoff_inr")).get("near_target_cash_ready"),
            "cash_freed_inr": as_str_dict(h.get("payoff_inr")).get("cash_freed_on_target_inr"),
            "llm_driver": as_str_dict(h.get("llm_analysis")).get("move_driver"),
            "llm_risk": as_str_dict(h.get("llm_analysis")).get("risk_flag"),
        }
        for h in evaluations
    ]
    compact_cands: list[dict[str, Any]] = [
        {
            "symbol": c["symbol"],
            "sector": c["sector"],
            "score": c["quant_score"],
            "target_pct": c["target_pct"],
            "net_rr": c["net_rr_ratio"],
            "verdict": as_str_dict(c.get("llm_gate")).get("verdict"),
            "event_risk": as_str_dict(c.get("llm_gate")).get("event_risk"),
        }
        for c in selected
    ]
    brief_packet: dict[str, Any] = {
        "regime": regime.get("label"),
        "remaining_cash_inr": audit.get("remaining_cash_inr"),
        "unprotected_holdings_count": audit.get("unprotected_holdings_count"),
        "holdings": compact_holdings,
        "discovery_finalists": compact_cands,
    }
    b_t0 = time.perf_counter()
    raw_brief, b_tel = call_lm_studio_json(
        chat_url=chat_url,
        system_prompt=brief_sys,
        user_prompt=json.dumps(brief_packet, ensure_ascii=False),
        schema_name="portfolio_brief",
        json_schema=PORTFOLIO_BRIEF_SCHEMA,
        model=model,
        max_tokens=640,
    )
    b_tel["symbol"] = "PORTFOLIO"
    b_tel["elapsed_sec"] = round(time.perf_counter() - b_t0, 2)

    raw_actions: object = raw_brief.get("priority_actions")
    actions_list = (
        [str(a).strip() for a in cast(list[object], raw_actions) if str(a).strip()][:3]
        if isinstance(raw_actions, list)
        else []
    )
    pick = str(raw_brief.get("cash_deployment_pick") or "NONE").strip()
    brief_notes: list[str] = []
    if any(v in pick.upper() for v in veto_symbols):
        non_veto = [str(c["symbol"]) for c in selected if str(c["symbol"]) not in veto_symbols]
        pick = non_veto[0] if non_veto else "NONE"
        brief_notes.append(f"Overrode VETOed cash_deployment_pick to '{pick}'.")

    portfolio_brief: dict[str, Any] = {
        "stance": str(raw_brief.get("stance") or "PROTECT_GAINS"),
        "headline": str(raw_brief.get("headline") or "").strip(),
        "priority_actions": actions_list,
        "cash_deployment_pick": pick,
        "grounding_status": "SCRUBBED_TO_QUANT" if brief_notes else "CLEAN",
        "grounding_notes": brief_notes,
    }
    b_tel["grounding_status"] = portfolio_brief["grounding_status"]
    call_logs.append(b_tel)
    if brief_notes:
        scrubbed_count += 1
    _sync_trace()
    return portfolio_brief, llm_trace


# =============================================================================================
# SECTION 6: STEP LOGGER & MAIN ORCHESTRATOR (1 OUTPUT FILE, 1 TRACE FILE, TIMED STEPS ONLY)
# =============================================================================================
def _print_step(step_name: str, elapsed_sec: float) -> None:
    print(f"{step_name}: {elapsed_sec:.2f}s")


def _resolve_artifact_paths(out_dir: Path, trace_dir: Path, cur: datetime.datetime) -> tuple[Path, Path]:
    """Uses YYYYMMDD_HHMM by default, appending seconds only if a same-minute artifact already exists."""
    stamp = cur.strftime("%Y%m%d_%H%M")
    out_path = out_dir / f"gtt_swing_{stamp}.json"
    trace_path = trace_dir / f"gtt_swing_trace_{stamp}.json"
    if out_path.exists() or trace_path.exists():
        stamp_sec = cur.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"gtt_swing_{stamp_sec}.json"
        trace_path = trace_dir / f"gtt_swing_trace_{stamp_sec}.json"
    return out_path, trace_path


def _write_trace(
    trace_path: Path,
    cur: datetime.datetime,
    mode_label: str,
    post_settlement: bool,
    enrich_yfinance: bool,
    status: str,
    total_sec: float,
    steps: list[dict[str, Any]],
    llm_health: dict[str, Any] | None = None,
    discovery_trace: dict[str, Any] | None = None,
    rotation_trace: dict[str, Any] | None = None,
    news_trace: dict[str, Any] | None = None,
    llm_trace: dict[str, Any] | None = None,
    output_file: str | None = None,
    failed_step: str | None = None,
    error: str | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "routine": "gtt_swing.py",
        "version": SCRIPT_VERSION,
        "brokerage_plan": DEFAULT_BROKERAGE_PLAN,
        "generated_at_ist": cur.isoformat(),
        "mode": mode_label,
        "post_settlement": post_settlement,
        "enrich_yfinance": enrich_yfinance,
        "status": status,
        "total_elapsed_sec": total_sec,
        "steps": steps,
    }
    if output_file is not None:
        payload["output_file"] = output_file
    if failed_step is not None:
        payload["failed_step"] = failed_step
    if error is not None:
        payload["error"] = error
    if llm_health is not None:
        payload["llm_health"] = llm_health
    if discovery_trace is not None:
        payload["discovery"] = discovery_trace
    if rotation_trace is not None:
        payload["rotation"] = rotation_trace
    if news_trace is not None:
        payload["news"] = news_trace
    if llm_trace is not None:
        payload["llm"] = llm_trace
    return write_json_crlf(trace_path, payload)


def run_daily_routine(
    cache_path: Path = DEFAULT_CACHE_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    trace_dir: Path = DEFAULT_TRACE_DIR,
    cur_dt: datetime.datetime | None = None,
    enrich_yfinance: bool = ENRICH_YFINANCE_BY_DEFAULT,
    llm_base_url: str = LLM_BASE_URL,
    llm_model: str = LLM_MODEL,
    llm_cooldown_sec: float = LLM_COOLDOWN_SEC,
    enable_rss: bool = True,
) -> int:
    t0 = time.perf_counter()
    cur = cur_dt or now_ist()
    post_settlement = is_post_settlement(cur)
    mode_label = "POST-4PM (Settled EOD)" if post_settlement else "PRE-4PM (Previous Settled Day)"
    out_path, trace_path = _resolve_artifact_paths(out_dir, trace_dir, cur)
    steps: list[dict[str, Any]] = []
    llm_health: dict[str, Any] | None = None
    discovery_trace: dict[str, Any] | None = None
    rotation_trace: dict[str, Any] | None = None
    news_trace: dict[str, Any] | None = None
    llm_trace: dict[str, Any] | None = None

    def _fail(step_name: str, step_t0: float, exc: Exception, trace_status: str = "FAILED") -> int:
        s_sec = round(time.perf_counter() - step_t0, 2)
        steps.append({"step": step_name, "exit_code": 1, "elapsed_sec": s_sec, "error": str(exc)})
        _write_trace(
            trace_path=trace_path,
            cur=cur,
            mode_label=mode_label,
            post_settlement=post_settlement,
            enrich_yfinance=enrich_yfinance,
            status=trace_status,
            total_sec=round(time.perf_counter() - t0, 2),
            steps=steps,
            llm_health=llm_health,
            discovery_trace=discovery_trace,
            rotation_trace=rotation_trace,
            news_trace=news_trace,
            llm_trace=llm_trace,
            failed_step=step_name,
            error=str(exc),
        )
        print(f"{step_name}: {s_sec:.2f}s [{trace_status}] {exc}", file=sys.stderr)
        return 1

    # Step 1: Fail-fast LM Studio health check (BEFORE downloading any market data)
    s_t0 = time.perf_counter()
    try:
        chat_url, llm_health = assert_llm_ready(base_url=llm_base_url, model=llm_model)
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"step": "llm_health_check", "exit_code": 0, "elapsed_sec": s_sec})
        _print_step("llm_health_check", s_sec)
    except LLMUnavailableError as exc:
        return _fail("llm_health_check", s_t0, exc, trace_status=exc.trace_status)
    except Exception as exc:
        return _fail("llm_health_check", s_t0, exc, trace_status="FAILED_LLM_UNREACHABLE")

    # Step 2: Load inputs
    s_t0 = time.perf_counter()
    try:
        cache_data = load_json(cache_path)
        state_data = load_json(state_path)
        holdings = as_dict_list(state_data.get("holdings"))
        raw_items = _extract_universe_items(cache_data)
        universe_count = len(raw_items)
        discovery_symbols = [str(it.get("symbol") or "").strip().upper() for it in raw_items if it.get("symbol")]
        holding_symbols = [str(h.get("symbol") or "").strip().upper() for h in holdings if h.get("symbol")]
        company_name_map: dict[str, str] = {
            str(it.get("symbol") or "").strip().upper(): str(it.get("company_name") or it.get("companyName") or it.get("symbol") or "").strip()
            for it in raw_items
            if it.get("symbol")
        }
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"step": "load_inputs", "exit_code": 0, "elapsed_sec": s_sec})
        _print_step("load_inputs", s_sec)
    except Exception as exc:
        return _fail("load_inputs", s_t0, exc)

    # Step 3: Fetch unified 1y market data batch
    frames: dict[str, Any] = {}
    fetch_status = "cache_only"
    if enrich_yfinance:
        s_t0 = time.perf_counter()
        try:
            frames, fetch_status = fetch_unified_yfinance_bars(
                discovery_symbols=discovery_symbols,
                holding_symbols=holding_symbols,
                drop_today_bar=not post_settlement,
                today_date=cur.date(),
                period="1y",
            )
            s_sec = round(time.perf_counter() - s_t0, 2)
            steps.append({"step": "market_data_fetch", "exit_code": 0, "elapsed_sec": s_sec, "status": fetch_status})
            _print_step("market_data_fetch", s_sec)
            if fetch_status != "ok":
                print(f"[WARN] market_data_fetch degraded: {fetch_status}", file=sys.stderr)
        except Exception as exc:
            return _fail("market_data_fetch", s_t0, exc)

    # Step 4: Opportunity discovery (Option B dynamic ATR target)
    s_t0 = time.perf_counter()
    try:
        yf_bar_date: str | None = None
        yf_status = "cache_only"
        yf_failures: dict[str, str] = {}
        regime = compute_market_regime(None, None, None, base_max_slots=MAX_SLOTS)

        if enrich_yfinance:
            raw_items, yf_bar_date, yf_status, yf_failures, regime = build_discovery_enrichment(
                raw_items,
                frames=frames,
                fetch_status=fetch_status,
                today_date=cur.date(),
                base_max_slots=MAX_SLOTS,
            )

        eff_slots = int(safe_float(regime.get("effective_max_slots"), float(MAX_SLOTS)))
        enriched_cache: dict[str, Any] = dict(cache_data)
        enriched_cache["constituents"] = raw_items

        vix_for_rel_atr: float | None = (
            opt_float(regime.get("india_vix"))
            if regime.get("india_vix") is not None
            else (None if enrich_yfinance else opt_float(cache_data.get("india_vix")))
        )

        (
            selected,
            rejected,
            unselected_survivors,
            sector_capped,
            cal_checked,
            rel_atr_meta,
        ) = discover_opportunities(
            enriched_cache,
            total_capital_inr=TOTAL_CAPITAL_INR,
            max_slots=MAX_SLOTS,
            effective_max_slots=eff_slots,
            lazy_calendar_ref_date=(cur.date() if (enrich_yfinance and fetch_status == "ok") else None),
            brokerage_plan=DEFAULT_BROKERAGE_PLAN,
            min_net_rr=MIN_NET_RR_RATIO,
            india_vix=vix_for_rel_atr,
        )

        eod_date = str(yf_bar_date or cache_data.get("latest_eod_bar_date") or cur.date().isoformat())
        feed_freshness: dict[str, Any] = {
            "executed_at_ist": cur.isoformat(),
            "pre_4pm_previous_day_mode": not post_settlement,
            "latest_eod_bar_date": eod_date,
            "universe_source": f"cache({cache_path.name})",
            "enrichment_status": yf_status,
            "enrichment_failures_count": len(yf_failures),
            "calendar_checked_survivors": cal_checked,
        }
        runner_ups: list[dict[str, Any]] = [
            {
                "symbol": r["symbol"],
                "sector": r["sector"],
                "quant_score": r["quant_score"],
                "atr_pct": r["atr_pct"],
                "effective_max_atr_pct": r["effective_max_atr_pct"],
                "target_pct": r["target_pct"],
                "initial_stop_pct": r["initial_stop_pct"],
                "net_rr_ratio": r["net_rr_ratio"],
                "net_rr_worst_case": r["net_rr_worst_case"],
            }
            for r in unselected_survivors[:10]
        ]
        target_policy: dict[str, Any] = {
            "mode": "dynamic_atr_scaled",
            "formula": "min(8.0%, max(5.5%, 2.75 * atr_pct))",
            "min_target_pct": TARGET_MIN_PCT,
            "max_target_pct": TARGET_MAX_PCT,
            "atr_multiplier": TARGET_ATR_MULT,
            "llm_veto_policy": "keep_flagged_for_manual_review",
        }
        discovery_output: dict[str, Any] = {
            "min_net_rr_ratio": MIN_NET_RR_RATIO,
            "target_policy": target_policy,
            "est_roundtrip_ex_dp_pct": calc_delivery_roundtrip_pct(DEFAULT_BROKERAGE_PLAN),
            "total_capital_inr": TOTAL_CAPITAL_INR,
            "base_max_slots": MAX_SLOTS,
            "effective_max_slots": eff_slots,
            "relative_atr_config": rel_atr_meta,
            "market_regime": regime,
            "sit_out": len(selected) == 0,
            "feed_freshness": feed_freshness,
            "top_buy_gtt_candidates": selected,
        }
        discovery_trace = {
            "min_net_rr_ratio": MIN_NET_RR_RATIO,
            "target_policy": target_policy,
            "relative_atr_config": rel_atr_meta,
            "market_regime": regime,
            "feed_freshness": feed_freshness,
            "universe_count": universe_count,
            "selected_count": len(selected),
            "rejected_count": len(rejected),
            "unselected_survivors_count": len(unselected_survivors),
            "sector_capped_survivors": sector_capped,
            "top_runner_ups": runner_ups,
            "enrichment_failures": yf_failures,
            "rejected": rejected,
        }
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"step": "opportunity_discovery", "exit_code": 0, "elapsed_sec": s_sec})
        _print_step("opportunity_discovery", s_sec)
    except Exception as exc:
        return _fail("opportunity_discovery", s_t0, exc)

    # Step 5: Rotation & OCO audit
    s_t0 = time.perf_counter()
    try:
        market_map: dict[str, dict[str, Any]] = {}
        rot_yf_status = "state_only"
        sector_peer_1d = _compute_sector_peer_1d_medians(raw_items) if enrich_yfinance else {}
        if enrich_yfinance:
            market_map, rot_yf_status = build_holdings_enrichment(
                holdings,
                frames=frames,
                fetch_status=fetch_status,
                today_date=cur.date(),
                sector_peer_1d_map=sector_peer_1d,
                check_calendar=(fetch_status == "ok"),
            )
        audit, evaluations, stop_audit_map = audit_and_evaluate(
            state_data,
            cur_dt=cur,
            market_map=market_map,
            brokerage_plan=DEFAULT_BROKERAGE_PLAN,
        )
        audit["enrichment_status"] = rot_yf_status

        rotation_output: dict[str, Any] = {
            "state_audit": audit,
            "holdings_evaluated": evaluations,
        }
        rotation_trace = {
            "state_audit": audit,
            "holding_market_indicators": market_map,
            "holding_stop_audit": stop_audit_map,
        }
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"step": "rotation_suggestion", "exit_code": 0, "elapsed_sec": s_sec})
        _print_step("rotation_suggestion", s_sec)
    except Exception as exc:
        return _fail("rotation_suggestion", s_t0, exc)

    # Step 6: Fetch <=72h headlines for holdings + discovery finalists only
    s_t0 = time.perf_counter()
    try:
        news_map, news_errors = _fetch_shortlist_news(
            evaluations=evaluations,
            selected=selected,
            cur=cur,
            company_name_map=company_name_map,
            enable_rss=enable_rss,
        )
        news_trace = {
            "symbols_queried": sorted(news_map.keys()),
            "headline_counts": {k: len(v) for k, v in news_map.items()},
            "headlines_by_symbol": news_map,
            "source_errors": news_errors,
        }
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"step": "news_fetch", "exit_code": 0, "elapsed_sec": s_sec})
        _print_step("news_fetch", s_sec)
    except Exception as exc:
        return _fail("news_fetch", s_t0, exc)

    # Step 7: Bounded local LLM analysis + grounding pressure test
    s_t0 = time.perf_counter()
    llm_trace = {}
    try:
        portfolio_brief, llm_trace = _run_llm_analysis(
            chat_url=chat_url,
            evaluations=evaluations,
            selected=selected,
            audit=audit,
            regime=regime,
            news_map=news_map,
            model=llm_model,
            cooldown_sec=llm_cooldown_sec,
            trace_out=llm_trace,
        )
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"step": "llm_analysis", "exit_code": 0, "elapsed_sec": s_sec})
        _print_step("llm_analysis", s_sec)
    except LLMCallError as exc:
        return _fail("llm_analysis", s_t0, exc, trace_status=exc.trace_status)
    except Exception as exc:
        return _fail("llm_analysis", s_t0, exc, trace_status="FAILED_LLM_CALL_ERROR")

    # Step 8: Write single output file (and then single trace file)
    s_t0 = time.perf_counter()
    try:
        output_payload: dict[str, Any] = {
            "script": "gtt_swing.py",
            "version": SCRIPT_VERSION,
            "generated_at_ist": cur.isoformat(),
            "mode": mode_label,
            "post_settlement": post_settlement,
            "brokerage_plan": DEFAULT_BROKERAGE_PLAN,
            "llm_model": llm_model,
            "portfolio_brief": portfolio_brief,
            "discovery": discovery_output,
            "rotation": rotation_output,
        }
        written_out = write_json_crlf(out_path, output_payload)
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"step": "write_output", "exit_code": 0, "elapsed_sec": s_sec})
        _print_step("write_output", s_sec)
    except Exception as exc:
        return _fail("write_output", s_t0, exc)

    total_sec = round(time.perf_counter() - t0, 2)
    _write_trace(
        trace_path=trace_path,
        cur=cur,
        mode_label=mode_label,
        post_settlement=post_settlement,
        enrich_yfinance=enrich_yfinance,
        status="OK",
        total_sec=total_sec,
        steps=steps,
        llm_health=llm_health,
        discovery_trace=discovery_trace,
        rotation_trace=rotation_trace,
        news_trace=news_trace,
        llm_trace=llm_trace,
        output_file=str(written_out),
    )
    return 0


def main() -> None:
    sys.exit(run_daily_routine())


if __name__ == "__main__":
    main()
