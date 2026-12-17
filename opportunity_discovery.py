"""
opportunity_discovery.py - NIFTY 100 Swing Buy GTT Discovery Engine (v3.0.2)
- Evaluates NIFTY 100 stocks with real composite alpha ranking (never overridden by stale cached scores):
  Relative Strength vs. NIFTY 50, 20-EMA/50-SMA trend & slope, Wilder RSI-14 pullback zone,
  volume accumulation, and ATR-normalized entry/stop structure.
- Applies broad market regime throttle (NIFTY 50 vs 20-EMA/50-SMA, India VIX, NIFTY 100 breadth).
- Uses relative ATR regime ceiling (India VIX + universe median ATR%, bounded) while preserving Net R:R >= 1.00.
- Uses NaN-safe split-adjusted OHLC for indicators, raw close for GTT pricing, and NSE monthly-locked ticks.
- Computes honest net R:R from snapped target_55_limit minus ICICI Direct plan charges (default: MSAVER) and gates >= MIN_NET_RR_RATIO.
- Lazily checks .calendar on EVERY candidate reaching final selection (sector cap checked first, zero spill-over).
- Writes strict CRLF JSON output and feed/execution trace files.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path
from statistics import median
from typing import Any

from gtt_core import (
    BASE_DIR,
    BROKERAGE_PLAN_RATES_PCT,
    DEFAULT_BROKERAGE_PLAN,
    EST_DP_DEBIT_INR,
    calc_delivery_roundtrip_pct,
    compute_prev_month_close,
    is_post_settlement,
    monthly_nse_tick_size,
    normalize_sector,
    now_ist,
    snap_buy_gtt,
    snap_sell_gtt,
    snap_to_tick,
    split_adjust_ohlc,
    write_json_crlf,
)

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
MAX_INITIAL_STOP_PCT = 4.00
MIN_NET_RR_RATIO = 1.00
MIN_RSI14 = 45.0
MAX_RSI14 = 68.0
MIN_TURNOVER_CR = 25.0
MAX_UNIT_PRICE_RATIO = 0.45  # Max 45% of slot budget per share (~Rs.11,250 on Rs.25k slot)
EVENT_LOCKOUT_DAYS = 12
MAX_NEW_PER_SECTOR = 1
MAX_COMBINED_PER_SECTOR = 2
MAX_CALENDAR_CHECKS = 40


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _num_or_default(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        parsed = float(val)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _extract_universe_items(cache_data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = (
        cache_data.get("constituents")
        if cache_data.get("constituents") is not None
        else (cache_data.get("stocks") if cache_data.get("stocks") is not None else cache_data.get("items"))
    )
    if not isinstance(raw, list):
        return []
    items: list[dict[str, Any]] = []
    for entry in raw:
        if isinstance(entry, dict):
            merged: dict[str, Any] = dict(entry)
            for nested_key in ("metrics", "quant", "indicators", "bar"):
                nested = entry.get(nested_key)
                if isinstance(nested, dict):
                    for k, v in nested.items():
                        merged.setdefault(k, v)
            items.append(merged)
        elif isinstance(entry, str) and entry.strip():
            sym = entry.strip().upper()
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
        if not isinstance(it, dict):
            continue
        v = _num_or_default(it.get("atr_pct"), 0.0)
        if v > 0:
            valid_atrs.append(v)

    med_atr = float(median(valid_atrs)) if valid_atrs else 2.00
    atr_ratio = med_atr / 2.00
    vix_clean = float(india_vix) if (india_vix is not None and math.isfinite(float(india_vix)) and float(india_vix) > 0) else None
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
    if qty < 1:
        return 0, 0.0, "price_exceeds_slot_budget"
    return qty, round(qty * limit_price, 2), None


def _compute_rsi14_series(close_s: Any) -> float:
    try:
        import numpy as np
        import pandas as pd
        delta = close_s.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        val = rsi.iloc[-1]
        return float(val) if pd.notna(val) else 50.0
    except Exception:
        return 50.0


def _compute_wilder_atr14(df: Any) -> float:
    """Wilder's RMA (14-period) ATR matching NSE/TradingView standard."""
    try:
        import pandas as pd
        prev_close = df["Close"].shift(1)
        tr = pd.concat(
            [
                df["High"] - df["Low"],
                (df["High"] - prev_close).abs(),
                (df["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
        return float(atr) if pd.notna(atr) else float((df["High"] - df["Low"]).tail(14).mean())
    except Exception:
        return 0.0


def _coerce_to_date(val: Any) -> datetime.date | None:
    """Parses datetime, date, pandas.Timestamp, numpy.datetime64, or ISO date strings safely."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, datetime.datetime):
        return val.date()
    if isinstance(val, datetime.date):
        return val
    if hasattr(val, "date") and callable(val.date):
        try:
            d = val.date()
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


def _extract_days_to_event_from_ticker(tkr_obj: Any, ref_date: datetime.date) -> int | None:
    """Best-effort upcoming event calendar hook (earnings/ex-dividend) returning non-negative days or None."""
    candidate_dates: list[datetime.date] = []
    try:
        cal = getattr(tkr_obj, "calendar", None)
        if isinstance(cal, dict):
            for k in ("Earnings Date", "Ex-Dividend Date", "Dividend Date"):
                vals = cal.get(k)
                if isinstance(vals, (list, tuple)):
                    for v in vals:
                        dt = _coerce_to_date(v)
                        if dt is not None:
                            candidate_dates.append(dt)
                else:
                    dt = _coerce_to_date(vals)
                    if dt is not None:
                        candidate_dates.append(dt)
        elif cal is not None and getattr(cal, "empty", True) is False:
            for _, row in cal.iterrows():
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
    stop_pts = max(0.0, min(6.0, (4.0 - stop_pct) * 3.0))
    atr_pts = max(0.0, min(4.0, 4.0 - abs(atr_pct - 2.25) * 3.5))

    return round(max(0.0, min(100.0, rs_pts + trend_pts + rsi_pts + vol_pts + stop_pts + atr_pts)), 1)


def compute_market_regime(
    nifty_df: Any,
    vix_close: float | None,
    breadth_above_50dma_pct: float | None,
    base_max_slots: int = MAX_SLOTS,
) -> dict[str, Any]:
    """Deterministic broad-market regime gate throttling slot exposure in choppy/risk-off tapes."""
    regime = {
        "label": "NEUTRAL",
        "effective_max_slots": base_max_slots,
        "nifty_close": None,
        "nifty_ema20": None,
        "nifty_sma50": None,
        "india_vix": round(vix_close, 2) if (vix_close is not None and math.isfinite(vix_close)) else None,
        "breadth_above_50dma_pct": round(breadth_above_50dma_pct, 1) if breadth_above_50dma_pct is not None else None,
        "notes": [],
    }
    if nifty_df is None or getattr(nifty_df, "empty", True) or len(nifty_df) < 20:
        regime["notes"].append("NIFTY 50 benchmark unavailable; using base slot cap.")
        return regime

    c = nifty_df["Close"].astype(float)
    n_close = float(c.iloc[-1])
    n_ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    n_sma50 = float(c.rolling(min(50, len(c))).mean().iloc[-1])
    regime["nifty_close"] = round(n_close, 2)
    regime["nifty_ema20"] = round(n_ema20, 2)
    regime["nifty_sma50"] = round(n_sma50, 2)

    vix = regime["india_vix"]
    breadth = regime["breadth_above_50dma_pct"]

    if (vix is not None and vix > 20.0) or (n_close < n_sma50 and breadth is not None and breadth < 35.0):
        regime["label"] = "RISK_OFF"
        regime["effective_max_slots"] = 0
        regime["notes"].append("Risk-off tape (VIX > 20 or NIFTY < 50-SMA with weak breadth <35%): sit out.")
    elif n_close >= n_ema20 and (breadth is None or breadth >= 50.0) and (vix is None or vix <= 18.0):
        regime["label"] = "RISK_ON"
        regime["effective_max_slots"] = base_max_slots
        regime["notes"].append("Healthy trend & breadth: full slot allocation enabled.")
    else:
        regime["label"] = "CAUTION"
        regime["effective_max_slots"] = min(base_max_slots, max(1, base_max_slots // 2))
        regime["notes"].append("Mixed trend/breadth or elevated VIX (18-20): throttled to half slots.")
    return regime


def enrich_with_yfinance(
    items: list[dict[str, Any]],
    drop_today_bar: bool = False,
    today_date: Any = None,
    base_max_slots: int = MAX_SLOTS,
) -> tuple[list[dict[str, Any]], str | None, str, dict[str, str], dict[str, Any]]:
    """Bulk EOD bar & split-adjusted indicator enrichment from yfinance (<SYMBOL>.NS + ^NSEI + ^INDIAVIX)."""
    failures: dict[str, str] = {}
    default_regime = compute_market_regime(None, None, None, base_max_slots=base_max_slots)

    try:
        import pandas as pd
        import yfinance as yf
    except Exception as exc:
        msg = f"yfinance_unavailable({exc})"
        for it in items:
            sym = str(it.get("symbol") or "").strip().upper()
            if sym:
                failures[sym] = msg
        return items, None, msg, failures, default_regime

    symbols = [str(it.get("symbol") or "").strip().upper() for it in items if it.get("symbol")]
    if not symbols:
        return items, None, "no_symbols", failures, default_regime

    tickers = [f"{s}.NS" for s in symbols] + ["^NSEI", "^INDIAVIX"]
    try:
        raw = yf.download(
            tickers=tickers,
            period="6mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        msg = f"yfinance_error({exc})"
        for sym in symbols:
            failures[sym] = msg
        return items, None, msg, failures, default_regime

    if raw is None or getattr(raw, "empty", True):
        msg = "yfinance_empty"
        for sym in symbols:
            failures[sym] = msg
        return items, None, msg, failures, default_regime

    is_multi = isinstance(raw.columns, pd.MultiIndex)
    top_level = set(raw.columns.get_level_values(0)) if is_multi else set()
    ref_dt = today_date if isinstance(today_date, datetime.date) else now_ist().date()

    def _clean_frame(tkr_key: str) -> Any:
        df_t = raw[tkr_key] if is_multi and tkr_key in top_level else None
        if df_t is None or getattr(df_t, "empty", True):
            return None
        df_t = df_t.dropna(subset=["Close"]).copy()
        if drop_today_bar and today_date is not None:
            bar_dates = pd.Index([ts.date() for ts in df_t.index])
            df_t = df_t.loc[bar_dates < today_date]
        return df_t if not df_t.empty else None

    nifty_df = _clean_frame("^NSEI")
    vix_df = _clean_frame("^INDIAVIX")
    vix_close = float(vix_df["Close"].iloc[-1]) if (vix_df is not None and len(vix_df) > 0) else None

    nifty_ret_20 = 0.0
    nifty_ret_60 = 0.0
    if nifty_df is not None and len(nifty_df) >= 21:
        nc = nifty_df["Close"].astype(float)
        nifty_ret_20 = (float(nc.iloc[-1]) / float(nc.iloc[-21]) - 1.0) * 100.0
        if len(nc) >= 61:
            nifty_ret_60 = (float(nc.iloc[-1]) / float(nc.iloc[-61]) - 1.0) * 100.0

    enriched_map: dict[str, dict[str, Any]] = {}
    latest_bar_dt = None
    above_50_cnt = 0
    valid_breadth_cnt = 0

    for sym in symbols:
        tkr = f"{sym}.NS"
        try:
            df_raw = _clean_frame(tkr)
            if df_raw is None:
                failures[sym] = "no_bar_data"
                continue
            df_raw = df_raw.dropna(subset=["Close", "High", "Low"]).copy()
            if len(df_raw) < 25:
                failures[sym] = f"insufficient_bars({len(df_raw)}<25)"
                continue
            raw_close_s = df_raw["Close"].astype(float)
            close_px = float(raw_close_s.iloc[-1])
            if close_px <= 0 or not math.isfinite(close_px):
                failures[sym] = "invalid_close_bar"
                continue
            bar_dt = df_raw.index[-1].date()
            if latest_bar_dt is None or bar_dt > latest_bar_dt:
                latest_bar_dt = bar_dt

            df_adj = split_adjust_ohlc(df_raw)
            adj_close_s = df_adj["Close"].astype(float)
            adj_close_px = float(adj_close_s.iloc[-1])
            scale_to_raw = (close_px / adj_close_px) if adj_close_px > 0 else 1.0

            atr_adj = _compute_wilder_atr14(df_adj)
            atr_pct = round((atr_adj / adj_close_px) * 100.0, 2) if adj_close_px > 0 else 0.0
            atr_raw = round(close_px * (atr_pct / 100.0), 2)

            ema10_adj = float(adj_close_s.ewm(span=10, adjust=False).mean().iloc[-1])
            ema20_adj = float(adj_close_s.ewm(span=20, adjust=False).mean().iloc[-1])
            sma50_s = adj_close_s.rolling(min(50, len(adj_close_s))).mean()
            sma50_adj = float(sma50_s.iloc[-1])
            if len(sma50_s) >= 11 and float(sma50_s.iloc[-11]) > 0:
                sma50_slope = ((sma50_adj / float(sma50_s.iloc[-11])) - 1.0) * 100.0
            else:
                sma50_slope = 0.0

            ema10_raw = round(ema10_adj * scale_to_raw, 2)
            ema20_raw = round(ema20_adj * scale_to_raw, 2)
            sma50_raw = round(sma50_adj * scale_to_raw, 2)

            valid_breadth_cnt += 1
            if close_px > sma50_raw:
                above_50_cnt += 1

            ret_20 = (adj_close_px / float(adj_close_s.iloc[-21]) - 1.0) * 100.0 if len(adj_close_s) >= 21 else 0.0
            ret_60 = (adj_close_px / float(adj_close_s.iloc[-61]) - 1.0) * 100.0 if len(adj_close_s) >= 61 else ret_20
            rs_20 = round(ret_20 - nifty_ret_20, 2)
            rs_60 = round(ret_60 - nifty_ret_60, 2)

            avg_turnover_cr = None
            vol_accum_ratio = 1.0
            if "Volume" in df_raw.columns:
                vol_s = df_raw["Volume"].astype(float).fillna(0.0)
                tv_20 = (raw_close_s * vol_s).tail(20).mean()
                avg_turnover_cr = round(float(tv_20) / 1e7, 2) if math.isfinite(float(tv_20)) else None
                full_diff = adj_close_s.diff()
                tail_idx = df_raw.index[-10:]
                tail_diff = full_diff.loc[tail_idx]
                tail_vol = vol_s.loc[tail_idx]
                up_mask = tail_diff >= 0
                dn_mask = tail_diff < 0
                up_vol = float(tail_vol.loc[up_mask].mean()) if up_mask.any() else 0.0
                dn_vol = float(tail_vol.loc[dn_mask].mean()) if dn_mask.any() else 0.0
                if dn_vol > 0:
                    vol_accum_ratio = round(up_vol / dn_vol, 2)

            swing_low_adj = float(df_adj["Low"].astype(float).tail(10).min())
            swing_low_10d = round(swing_low_adj * scale_to_raw, 2)
            prev_month_close = compute_prev_month_close(raw_close_s, ref_dt)

            enriched_map[sym] = {
                "close": round(close_px, 2),
                "ref_close": round(close_px, 2),
                "prev_month_close": prev_month_close,
                "atr14": atr_raw,
                "atr_pct": atr_pct,
                "ema10": ema10_raw,
                "ema20": ema20_raw,
                "sma50": sma50_raw,
                "sma50_slope_10d_pct": round(sma50_slope, 2),
                "rsi14": round(_compute_rsi14_series(adj_close_s), 1),
                "rs_20d_pct": rs_20,
                "rs_60d_pct": rs_60,
                "avg_traded_value_cr": avg_turnover_cr,
                "vol_accum_ratio": vol_accum_ratio,
                "swing_low_10d": swing_low_10d,
                "eod_bar_date": bar_dt.isoformat(),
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
        copy_it = dict(it)
        if sym in enriched_map:
            copy_it.update(enriched_map[sym])
        merged_items.append(copy_it)

    return (
        merged_items,
        (latest_bar_dt.isoformat() if latest_bar_dt else None),
        f"yfinance_ok({len(enriched_map)}/{len(symbols)})",
        failures,
        regime,
    )


def evaluate_candidate(
    item: dict[str, Any],
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
    held_symbols: set[str] | None = None,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
    recompute_from_bars: bool = True,
    min_net_rr: float = MIN_NET_RR_RATIO,
    max_atr_pct: float = MAX_ATR_PCT,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    reasons: list[str] = []
    symbol = str(item.get("symbol") or "").strip().upper()
    company_name = str(item.get("company_name") or item.get("companyName") or symbol).strip()
    if not symbol:
        return None, "missing_symbol", ["missing_symbol"]
    if held_symbols and symbol in held_symbols:
        return None, "already_held_in_portfolio", ["already_held_in_portfolio"]

    raw_close = item.get("close") if item.get("close") is not None else item.get("ref_close")
    close_px = _num_or_default(raw_close, 0.0)
    if close_px <= 0:
        return None, "invalid_close", ["invalid_close"]

    turnover_cr = item.get("avg_traded_value_cr")
    if turnover_cr is not None and _num_or_default(turnover_cr, 0.0) < MIN_TURNOVER_CR:
        reasons.append(f"low_liquidity({float(turnover_cr):.1f}Cr)")

    atr_pct = _num_or_default(item.get("atr_pct"), 0.0)
    eff_max_atr = _num_or_default(max_atr_pct, MAX_ATR_PCT)
    if atr_pct < MIN_ATR_PCT:
        reasons.append(f"slow_atr({atr_pct:.2f}%)")
    elif atr_pct > eff_max_atr:
        reasons.append(f"high_atr_whipsaw({atr_pct:.2f}%>{eff_max_atr:.2f}%)")

    sma50 = _num_or_default(item.get("sma50"), 0.0)
    if sma50 > 0 and close_px < sma50:
        reasons.append("below_50dma")

    ema20 = _num_or_default(item.get("ema20"), 0.0) or None
    if ema20 is not None and sma50 > 0 and ema20 < sma50 * 0.995:
        reasons.append("ema20_below_50dma")

    sma50_slope = _num_or_default(item.get("sma50_slope_10d_pct"), 0.0)
    if item.get("sma50_slope_10d_pct") is not None and sma50_slope < -0.25:
        reasons.append(f"falling_50dma({sma50_slope:.2f}%)")

    rsi14 = _num_or_default(item.get("rsi14"), 55.0)
    if item.get("rsi14") is not None:
        if rsi14 < MIN_RSI14:
            reasons.append(f"weak_rsi({rsi14:.1f})")
        elif rsi14 > MAX_RSI14:
            reasons.append(f"overbought_rsi({rsi14:.1f})")

    days_to_event = item.get("days_to_event")
    if days_to_event is not None:
        d_val = _num_or_default(days_to_event, -1.0)
        if 0 <= d_val <= EVENT_LOCKOUT_DAYS:
            reasons.append(f"event_lockout({int(d_val)}d)")

    tick, tick_source = monthly_nse_tick_size(item.get("prev_month_close"), fallback_price=close_px)

    atr_abs = _num_or_default(item.get("atr14"), close_px * (atr_pct / 100.0))
    atr_pullback = close_px - 0.45 * atr_abs
    ema10 = _num_or_default(item.get("ema10"), 0.0)
    raw_entry = max(atr_pullback, ema10) if (0 < ema10 < close_px) else atr_pullback
    raw_entry = max(close_px * 0.984, min(close_px * 0.996, raw_entry))
    explicit_trig = None if recompute_from_bars else item.get("trigger")
    raw_buy_trig = _num_or_default(explicit_trig, raw_entry) if explicit_trig is not None else raw_entry

    trig, lim, note = snap_buy_gtt(raw_buy_trig, ltp=close_px, tick=tick)
    if trig is None or lim is None:
        reasons.append("invalid_buy_gtt")
        return None, reasons[0], reasons

    atr_stop = lim - 1.50 * atr_abs
    swing_low = _num_or_default(item.get("swing_low_10d"), 0.0)
    if swing_low > 0 and swing_low < lim:
        structural_stop = min(atr_stop, swing_low - tick) if (lim - swing_low) <= 1.75 * atr_abs else atr_stop
    else:
        structural_stop = atr_stop

    explicit_stop = None if recompute_from_bars else item.get("initial_stop_trigger")
    raw_stop_trig = _num_or_default(explicit_stop, structural_stop) if explicit_stop is not None else structural_stop
    snapped_stop_trig = snap_to_tick(raw_stop_trig, tick, "down")
    if snapped_stop_trig is None or snapped_stop_trig <= 0 or snapped_stop_trig >= lim:
        reasons.append("invalid_stop_trigger")
        return None, reasons[0], reasons

    stop_pct = round(max(0.0, (lim - snapped_stop_trig) / lim * 100.0), 2)
    if stop_pct >= MAX_INITIAL_STOP_PCT:
        reasons.append(f"stop_risk_too_high({stop_pct:.2f}%)")

    qty, slot_val, size_err = _compute_slot_size(lim, total_capital_inr=total_capital_inr, max_slots=max_slots)
    if size_err is not None or qty < 1:
        reasons.append(size_err or "price_exceeds_slot_budget")
        return None, reasons[0], reasons

    t55_trig, t55_lim, _ = snap_sell_gtt(lim * 1.055, ltp=close_px, side="TARGET_SELL", tick=tick)
    rs_20 = _num_or_default(item.get("rs_20d_pct"), 0.0)
    rs_60 = _num_or_default(item.get("rs_60d_pct"), 0.0)
    vol_accum = _num_or_default(item.get("vol_accum_ratio"), 1.0)

    has_alpha_inputs = any(item.get(k) is not None for k in ("rs_20d_pct", "rs_60d_pct", "sma50_slope_10d_pct", "vol_accum_ratio", "rsi14"))
    if recompute_from_bars or has_alpha_inputs or item.get("quant_score") is None:
        quant_score = _compute_composite_quant_score(
            close_px=close_px,
            atr_pct=atr_pct,
            sma50=sma50 or close_px * 0.97,
            ema20=ema20,
            sma50_slope_pct=sma50_slope,
            rsi14=rsi14,
            rs_20d_pct=rs_20,
            rs_60d_pct=rs_60,
            vol_accum_ratio=vol_accum,
            stop_pct=stop_pct,
        )
    else:
        quant_score = _num_or_default(item.get("quant_score"), 50.0)

    rt_pct = calc_delivery_roundtrip_pct(brokerage_plan)
    dp_pct = (EST_DP_DEBIT_INR / max(1.0, slot_val)) * 100.0
    total_cost_pct = round(rt_pct + dp_pct, 2)

    est_days = round(max(1.5, 5.5 / max(0.5, atr_pct)), 1)
    gross_target_pct = ((t55_lim - lim) / lim * 100.0) if (t55_lim is not None and lim > 0) else 5.5
    net_reward_pct = max(0.1, gross_target_pct - total_cost_pct)
    net_risk_pct = stop_pct + total_cost_pct
    net_rr = round(net_reward_pct / net_risk_pct, 2)
    if min_net_rr > 0 and net_rr < min_net_rr:
        reasons.append(f"low_net_rr({net_rr:.2f}<{min_net_rr:.2f})")

    if reasons:
        return None, reasons[0], reasons

    sector = normalize_sector(symbol, item.get("sector"))

    remarks = (
        f"Score {quant_score:.1f} | RS20 {rs_20:+.1f}% | RSI {rsi14:.1f} | "
        f"ATR {atr_pct:.2f}% (cap {eff_max_atr:.2f}%) | Stop {stop_pct:.2f}% ({snapped_stop_trig:.2f}) | "
        f"Net R:R {net_rr:.2f} ({brokerage_plan}:{total_cost_pct:.2f}%)"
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
        "est_days_to_target": est_days,
        "est_roundtrip_cost_pct": total_cost_pct,
        "net_rr_ratio": net_rr,
        "trigger": trig,
        "limit_price": lim,
        "quantity": qty,
        "slot_value_inr": slot_val,
        "initial_stop_trigger": snapped_stop_trig,
        "initial_stop_pct": stop_pct,
        "target_55_trigger": t55_trig,
        "target_55_limit": t55_lim,
        "remarks": remarks,
    }, None, []


def _extract_portfolio_context(state_data: dict[str, Any]) -> tuple[set[str], dict[str, int], float | None]:
    held_syms: set[str] = set()
    sector_counts: dict[str, int] = {}
    holdings = [h for h in (state_data.get("holdings") or []) if isinstance(h, dict)]
    if not holdings and not state_data:
        return held_syms, sector_counts, None

    total_cap = float(state_data.get("total_capital_inr") or TOTAL_CAPITAL_INR)
    committed = 0.0
    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        if sym:
            held_syms.add(sym)
            sec = normalize_sector(sym, h.get("sector"))
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
        explicit_cb = h.get("cost_basis_inr")
        committed += float(explicit_cb) if explicit_cb is not None else float(h.get("qty") or 0) * float(h.get("fill_price") or 0)

    for o in state_data.get("open_buy_gtts") or []:
        if isinstance(o, dict):
            committed += float(o.get("qty") or 0) * float(o.get("limit_price") or o.get("limit") or 0)

    return held_syms, sector_counts, round(total_cap - committed, 2)


def discover_opportunities(
    cache_data: dict[str, Any],
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
    effective_max_slots: int | None = None,
    held_symbols: set[str] | None = None,
    existing_sector_counts: dict[str, int] | None = None,
    available_cash_inr: float | None = None,
    lazy_calendar_ref_date: datetime.date | None = None,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
    recompute_from_bars: bool = True,
    min_net_rr: float = MIN_NET_RR_RATIO,
    india_vix: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int, dict[str, Any]]:
    raw_items = _extract_universe_items(cache_data)
    eff_max_atr, rel_atr_meta = compute_relative_atr_max(raw_items, india_vix=india_vix)

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in raw_items:
        rec, primary_reason, all_reasons = evaluate_candidate(
            item,
            total_capital_inr=total_capital_inr,
            max_slots=max_slots,
            held_symbols=held_symbols,
            brokerage_plan=brokerage_plan,
            recompute_from_bars=recompute_from_bars,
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

    candidates.sort(key=lambda x: (-x["quant_score"], -x["rs_20d_pct"], x["initial_stop_pct"], x["symbol"]))

    yf_mod = None
    if lazy_calendar_ref_date is not None and candidates:
        try:
            import yfinance as yf
            yf_mod = yf
        except Exception:
            yf_mod = None

    target_slots = effective_max_slots if effective_max_slots is not None else max_slots
    selected: list[dict[str, Any]] = []
    unselected_survivors: list[dict[str, Any]] = []
    new_sector_counts: dict[str, int] = {}
    base_sec = dict(existing_sector_counts or {})
    calendar_checked = 0

    for idx, rec in enumerate(candidates):
        if len(selected) >= target_slots:
            unselected_survivors = candidates[idx:]
            break
        sec = rec["sector"]
        if new_sector_counts.get(sec, 0) >= MAX_NEW_PER_SECTOR:
            r_str = f"sector_cap_new({sec})"
            rejected.append({"symbol": rec["symbol"], "reason": r_str, "all_reasons": [r_str]})
            continue
        if base_sec.get(sec, 0) + new_sector_counts.get(sec, 0) >= MAX_COMBINED_PER_SECTOR:
            r_str = f"sector_cap_combined({sec})"
            rejected.append({"symbol": rec["symbol"], "reason": r_str, "all_reasons": [r_str]})
            continue

        if yf_mod is not None and lazy_calendar_ref_date is not None:
            if calendar_checked >= MAX_CALENDAR_CHECKS:
                r_str = "calendar_check_budget_reached"
                rejected.append({"symbol": rec["symbol"], "reason": r_str, "all_reasons": [r_str]})
                continue
            calendar_checked += 1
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

        rec["can_fund_with_current_cash"] = (
            (available_cash_inr >= rec["slot_value_inr"]) if available_cash_inr is not None else None
        )
        selected.append(rec)
        new_sector_counts[sec] = new_sector_counts.get(sec, 0) + 1

    return selected, rejected, unselected_survivors, calendar_checked, rel_atr_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="NIFTY 100 Alpha-Ranked Swing Buy GTT Discovery (v3.0.2)")
    parser.add_argument("--cache", type=str, default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--state", type=str, default=str(DEFAULT_STATE_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_TRACE_DIR))
    parser.add_argument("--capital", type=float, default=TOTAL_CAPITAL_INR)
    parser.add_argument("--max-slots", type=int, default=MAX_SLOTS)
    parser.add_argument("--min-net-rr", type=float, default=MIN_NET_RR_RATIO, help="Minimum net R:R ratio after plan charges (default: 1.00)")
    parser.add_argument(
        "--brokerage-plan",
        type=str,
        default=DEFAULT_BROKERAGE_PLAN,
        choices=sorted(BROKERAGE_PLAN_RATES_PCT.keys()),
        help="ICICI Direct brokerage plan for net R:R calculation (default: MSAVER)",
    )
    parser.add_argument("--enrich-yfinance", action="store_true", help="Fetch daily NSE bars/indicators via yfinance")
    parser.add_argument("--ignore-regime", action="store_true", help="Ignore NIFTY 50 / VIX / breadth regime slot throttle")
    parser.add_argument("--allow-held", action="store_true", help="Allow currently held symbols in Buy GTT output")
    args = parser.parse_args()

    cur = now_ist()
    cache_data = load_json(Path(args.cache))
    state_data = load_json(Path(args.state)) if args.state else {}
    held_syms, existing_sectors, avail_cash = _extract_portfolio_context(state_data)
    if args.allow_held:
        held_syms = set()

    raw_items = _extract_universe_items(cache_data)
    yf_bar_date: str | None = None
    yf_status = "cache_only"
    yf_failures: dict[str, str] = {}
    regime = compute_market_regime(None, None, None, base_max_slots=args.max_slots)

    if getattr(args, "enrich_yfinance", False):
        raw_items, yf_bar_date, yf_status, yf_failures, regime = enrich_with_yfinance(
            raw_items,
            drop_today_bar=not is_post_settlement(cur),
            today_date=cur.date(),
            base_max_slots=args.max_slots,
        )

    eff_slots = args.max_slots if args.ignore_regime else int(regime["effective_max_slots"])
    enriched_cache = dict(cache_data)
    enriched_cache["constituents"] = raw_items

    vix_for_rel_atr = regime.get("india_vix") if regime.get("india_vix") is not None else cache_data.get("india_vix")

    selected, rejected, unselected_survivors, cal_checked, rel_atr_meta = discover_opportunities(
        enriched_cache,
        total_capital_inr=args.capital,
        max_slots=args.max_slots,
        effective_max_slots=eff_slots,
        held_symbols=held_syms,
        existing_sector_counts=existing_sectors,
        available_cash_inr=avail_cash,
        lazy_calendar_ref_date=(cur.date() if getattr(args, "enrich_yfinance", False) else None),
        brokerage_plan=args.brokerage_plan,
        recompute_from_bars=True,
        min_net_rr=args.min_net_rr,
        india_vix=vix_for_rel_atr,
    )

    stamp = cur.strftime("%Y%m%d_%H%M")
    eod_date = str(yf_bar_date or cache_data.get("latest_eod_bar_date") or cur.date().isoformat())

    feed_freshness = {
        "executed_at_ist": cur.isoformat(),
        "pre_4pm_previous_day_mode": not is_post_settlement(cur),
        "latest_eod_bar_date": eod_date,
        "universe_source": f"cache({Path(args.cache).name})",
        "enrichment_status": yf_status,
        "enrichment_failures_count": len(yf_failures),
        "calendar_checked_survivors": cal_checked,
    }

    summary_actions = [
        {
            "symbol": c["symbol"],
            "company_name": c["company_name"],
            "sector": c["sector"],
            "trigger": c["trigger"],
            "limit_price": c["limit_price"],
            "quantity": c["quantity"],
            "initial_stop_trigger": c["initial_stop_trigger"],
            "target_55_trigger": c["target_55_trigger"],
            "remarks": c["remarks"],
        }
        for c in selected
    ]

    runner_ups = [
        {
            "symbol": r["symbol"],
            "sector": r["sector"],
            "quant_score": r["quant_score"],
            "atr_pct": r["atr_pct"],
            "effective_max_atr_pct": r["effective_max_atr_pct"],
            "initial_stop_pct": r["initial_stop_pct"],
            "net_rr_ratio": r["net_rr_ratio"],
        }
        for r in unselected_survivors[:10]
    ]

    output_payload = {
        "script": "opportunity_discovery.py",
        "version": "v3.0.2",
        "generated_at_ist": cur.isoformat(),
        "brokerage_plan": args.brokerage_plan,
        "min_net_rr_ratio": args.min_net_rr,
        "est_roundtrip_ex_dp_pct": calc_delivery_roundtrip_pct(args.brokerage_plan),
        "total_capital_inr": args.capital,
        "base_max_slots": args.max_slots,
        "effective_max_slots": eff_slots,
        "relative_atr_config": rel_atr_meta,
        "market_regime": regime,
        "portfolio_available_cash_inr": avail_cash,
        "sit_out": len(selected) == 0,
        "feed_freshness": feed_freshness,
        "top_buy_gtt_candidates": selected,
        "summary_actions": summary_actions,
    }

    trace_payload = {
        "script": "opportunity_discovery.py",
        "version": "v3.0.2",
        "generated_at_ist": cur.isoformat(),
        "brokerage_plan": args.brokerage_plan,
        "min_net_rr_ratio": args.min_net_rr,
        "relative_atr_config": rel_atr_meta,
        "market_regime": regime,
        "feed_freshness": feed_freshness,
        "universe_count": len(_extract_universe_items(cache_data)),
        "selected_count": len(selected),
        "rejected_count": len(rejected),
        "unselected_survivors_count": len(unselected_survivors),
        "top_runner_ups": runner_ups,
        "enrichment_failures": yf_failures,
        "rejected": rejected,
    }

    out_path = write_json_crlf(Path(args.out_dir) / f"opportunity_discovery_{stamp}.json", output_payload)
    trace_path = write_json_crlf(Path(args.trace_dir) / f"opportunity_trace_{stamp}.json", trace_payload)
    print(
        f"OK: Plan={args.brokerage_plan} | Regime={regime['label']} (slots={eff_slots}) | "
        f"MaxATR={rel_atr_meta['effective_max_atr_pct']:.2f}% | "
        f"{len(selected)} buy GTT candidates (sit_out={len(selected) == 0}) -> {out_path}"
    )
    print(f"TRACE: {trace_path}")


if __name__ == "__main__":
    main()
